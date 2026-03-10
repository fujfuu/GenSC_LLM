'''
Domain-Adaptive Causal Language Modeling (領域自適應微調)
目標：讓 LLaMA 單純學習原始資料集的語言風格與文字接龍能力。
輸入：原始句子
輸出預測：下一個單字 (Next-token prediction)
評估指標：Validation Loss (越低越好)
'''

import os
import gc
import argparse
import random
from typing import List
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
from transformers import (
    Trainer, TrainingArguments, EarlyStoppingCallback, DataCollatorForSeq2Seq
)
from unsloth import FastLanguageModel, is_bfloat16_supported

# -------------------------------
# 1. 資料載入工具
# -------------------------------
def load_raw_texts(data_dir: str) -> List[str]:
    """
    讀取資料夾內的所有 .txt 檔案，將每一行視為一筆訓練語料
    """
    texts = []
    if not os.path.isdir(data_dir):
        print(f"[WARN] 找不到資料夾: {data_dir}")
        return texts

    print(f"[DATA] 正在從 {data_dir} 載入原始文本...")
    for fname in sorted(os.listdir(data_dir)):
        if not fname.endswith(".txt"):
            continue

        file_path = os.path.join(data_dir, fname)
        count = 0
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)
                    count += 1
        print(f"  -> {fname}: 載入 {count} 句")

    return texts

# -------------------------------
# 2. Causal LM Dataset
# -------------------------------
class CausalLMDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_length: int = 256):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        # ⭐ 關鍵：在句尾加上 EOS token，告訴模型這句話結束了
        full_text = text + self.tokenizer.eos_token

        # Tokenize
        enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        
        # 對於 Causal LM，Label 就是 input_ids 本身
        # 模型底層會自動做 shift-by-one (拿第 i 個預測第 i+1 個)
        labels = input_ids.clone()

        return {
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
            "labels": labels.tolist(),
        }

# -------------------------------
# 3. 繪製 Loss 曲線
# -------------------------------
def plot_loss_curve(log_history, output_dir):
    print("[PLOT] 正在繪製訓練與驗證曲線...")
    
    train_steps, train_loss = [], []
    eval_steps, eval_loss = [], []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_loss.append(entry["loss"])
        elif "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_loss.append(entry["eval_loss"])

    plt.figure(figsize=(8, 6))
    if train_steps:
        plt.plot(train_steps, train_loss, label="Training Loss", color="blue", alpha=0.6)
    if eval_steps:
        plt.plot(eval_steps, eval_loss, label="Validation Loss", color="red", linestyle="--", linewidth=2)

    plt.xlabel("Steps")
    plt.ylabel("Cross Entropy Loss")
    plt.title("Domain Adaptation Loss Curve")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(save_path)
    print(f"[PLOT] 曲線已儲存至: {save_path}")
    plt.close()

# -------------------------------
# 4. 主程式 main
# -------------------------------
def main():
    parser = argparse.ArgumentParser()
    # ⭐ 預設改用 Base 模型，而非 Instruct
    parser.add_argument("--model_name", type=str, default="unsloth/Meta-Llama-3.1-8B")
    parser.add_argument("--target_dir", type=str, default="./dataset/target_SNR", help="訓練集 Target 資料夾")
    parser.add_argument("--val_target_dir", type=str, default="./dataset/validation_target_SNR", help="驗證集 Target 資料夾")
    parser.add_argument("--output_dir", type=str, default="./dataset/llama3_8b_domain_adapt")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_epochs", type=float, default=10)
    parser.add_argument("--learning_rate", type=float, default=2e-4) # Base 模型的學習率可以稍微開高一點點
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=3407)

    args = parser.parse_args()

    # ==========================================
    # ⭐ 新增防護：強制關閉會引發錯誤的 cuDNN SDPA
    # ==========================================
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    except AttributeError:
        pass 
    # ==========================================

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[MODEL] 使用 Unsloth 載入 Base 模型: {args.model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = args.model_name,
        max_seq_length = args.max_length,
        dtype = None,
        load_in_4bit = True,
    )
    tokenizer.padding_side = "right"
    
    # 確保有設定 pad_token (LLaMA Base 預設可能沒有)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[MODEL] 套用 Unsloth LoRA...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth", 
        random_state = args.seed,
    )

    # 載入原始文本資料
    print("\n=== 載入訓練與驗證資料 ===")
    train_texts = load_raw_texts(args.target_dir)
    val_texts = load_raw_texts(args.val_target_dir)
    
    if len(train_texts) == 0:
        raise RuntimeError(f"訓練資料夾 {args.target_dir} 無有效資料！")
    if len(val_texts) == 0:
        print("[WARN] 驗證集為空，這會導致 EarlyStopping 失去作用。")
        
    train_dataset = CausalLMDataset(train_texts, tokenizer, max_length=args.max_length)
    eval_dataset = CausalLMDataset(val_texts, tokenizer, max_length=args.max_length) if val_texts else None

    # 使用官方專為 Language Modeling 設計的 Collator (自動處理 padding)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt"
    )

    # ⭐ 評估標準改回預設的 eval_loss
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        optim="adamw_8bit",
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps=50,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=300 if eval_dataset else None,
        save_strategy="steps" if eval_dataset else "no",
        save_steps=300 if eval_dataset else None,
        save_total_limit=1,
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss", # 監控 Loss
        greater_is_better=False,           # Loss 越低越好
        report_to=[],
        seed=args.seed,
    )

    # 直接使用標準的 Trainer 即可，不需要覆寫
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)] if eval_dataset else None,
    )

    print("\n[TRAIN] 開始領域自適應訓練 (Domain Adaptation)...")
    trainer.train()

    print(f"\n[SAVE] 儲存模型到: {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if hasattr(trainer.state, "log_history"):
        plot_loss_curve(trainer.state.log_history, args.output_dir)

    print("[DONE] 訓練流程結束！")

if __name__ == "__main__":
    main()