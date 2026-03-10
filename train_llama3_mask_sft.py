'''
使用Full Target Loss(全句 Loss)」 後，模型在訓練時如果不照抄原本的字，Loss 就會飆高。
這會強迫它學會：「我的任務包含兩部分：1. 準確填空，2. 完美複製剩下的字」。
將random mask改成不連續mask，並加入開關控制
用bleu score評估Validation data的還原效果
'''


import os
import gc
import argparse
import random
from typing import List, Tuple
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
    EarlyStoppingCallback, DataCollatorForSeq2Seq
)
from unsloth import FastLanguageModel, is_bfloat16_supported
import numpy as np
from nltk.translate.bleu_score import sentence_bleu
from w3lib.html import remove_tags  # 新增這行

# -------------------------------
# 1. 自動 Masking 工具函式
# -------------------------------

def random_mask_sentence(text: str, ratio: float = 0.5, use_discontinuous_masking: bool = True) -> str:
    """
    輸入完整句子，隨機將單字替換為 <mask。
    可透過 use_discontinuous_masking 決定是否啟用「不連續掩蔽」機制。
    """
    words = text.strip().split()
    if not words:
        return ""
    
    n = len(words)
    # 計算期望遮罩字數 (至少遮 1 個)
    target_mask_count = max(1, int(n * ratio))
    
    # 將所有位置的索引隨機打亂，作為候選名單
    candidate_indices = list(range(n))
    random.shuffle(candidate_indices)
    
    mask_indices = set()
    for idx in candidate_indices:
        if use_discontinuous_masking:
            # 啟用：【關鍵檢查】確認左邊和右邊的字是否已經被 mask 了
            if (idx - 1) not in mask_indices and (idx + 1) not in mask_indices:
                mask_indices.add(idx)
        else:
            # 關閉：一般隨機，直接 mask 不檢查鄰居
            mask_indices.add(idx)
            
        # 如果已經達到目標數量，就提早結束
        if len(mask_indices) >= target_mask_count:
            break
            
    # 組合新句子
    new_words = []
    for i in range(n):
        if i in mask_indices:
            new_words.append("<mask>")
        else:
            new_words.append(words[i])
            
    return " ".join(new_words)

def load_and_mask_data(target_dir: str, mask_ratio: float = 0.5, use_discontinuous_masking: bool = True) -> List[Tuple[str, str]]:
    """
    讀取 target_dir 內的所有 .txt 檔案，並自動產生 (masked, target) pair
    """
    pairs: List[Tuple[str, str]] = []

    if not os.path.isdir(target_dir):
        print(f"[WARN] 找不到資料夾: {target_dir}")
        return []

    print(f"[DATA] 正在從 {target_dir} 載入資料並自動 Masking (比例: {mask_ratio}, 不連續掩蔽: {use_discontinuous_masking})...")

    for fname in sorted(os.listdir(target_dir)):
        if not fname.endswith(".txt"):
            continue

        target_path = os.path.join(target_dir, fname)
        
        with open(target_path, "r", encoding="utf-8") as ft:
            lines = [l.strip() for l in ft.readlines()]
            
        count = 0
        for target_line in lines:
            if not target_line: continue
            
            # ⭐ 往下傳遞設定
            masked_line = random_mask_sentence(
                target_line, 
                ratio=mask_ratio, 
                use_discontinuous_masking=use_discontinuous_masking
            )
            
            pairs.append((masked_line, target_line))
            count += 1
            
        print(f"  -> {fname}: 載入 {count} 句")

    return pairs


# -------------------------------
# 2. Dataset (保持不變)
# -------------------------------

class LlamaMaskSFTDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], tokenizer, max_length: int = 256):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.system_prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Task: Restore the missing words in the sentence.\n"
            "Rules:\n"
            "1. Replace each <mask> with exactly one word.\n"
            "2. Do NOT change any other words.\n"
            "3. Output ONLY the restored sentence with NO preamble.\n"
            "<|eot_id|>"
        )

        self.user_template = (
            "<|start_header_id|>user<|end_header_id|>\n\n"
            "Input: {masked}\n"
            "<|eot_id|>"
        )

        self.assistant_header = "<|start_header_id|>assistant<|end_header_id|>\n"

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        masked, target = self.pairs[idx]

        # 1. 構建完整的輸入文本
        # Format: [System] + [User Input] + [Assistant Header]
        user_block = self.user_template.format(masked=masked)
        prompt_text = self.system_prompt + "\n" + user_block + self.assistant_header
        
        # Full Text: Prompt + Target(Answer) + EOS
        full_text = prompt_text + target + self.tokenizer.eos_token

        # 2. Tokenize
        enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors="pt",
            return_offsets_mapping=True 
        )

        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        offsets = enc["offset_mapping"][0]

        # 3. 製作 Labels
        # 預設：所有位置都要算 Loss (labels = input_ids)
        labels = input_ids.clone()

        # 4. Masking (只遮蔽 Prompt 部分，保留整個 Target)
        # 我們要計算 Loss 的範圍是：從 Assistant Header 之後開始，直到最後。
        # 這樣模型就會被處罰「亂改原本的字」，因為亂改會導致與 Target 不符，產生 Loss。
        
        prompt_char_len = len(prompt_text)
        
        for i, (start, end) in enumerate(offsets):
            # 特殊 token (如 BOS) 或長度為 0 的通常不計算
            if start == end:
                if i == 0: labels[i] = -100
                continue
            
            # 判斷這個 token 是否位於 prompt_text 的範圍內
            # 使用 token 的中心點來判斷比較穩健
            token_center = (start + end) / 2
            
            if token_center < prompt_char_len:
                # 如果這個 token 屬於 Prompt，將 Label 設為 -100 (忽略 Loss)
                labels[i] = -100
            else:
                # 如果這個 token 屬於 Target (包含原字和填空的字)，保留 Label
                # 這樣模型就必須學會輸出完整的正確句子
                pass

        return {
            "input_ids": input_ids.tolist(),
            "attention_mask": attention_mask.tolist(),
            "labels": labels.tolist(),
        }
    
# -------------------------------
# BLEU 評估工具 (來自 GenSC)
# -------------------------------
class BleuScore():
    def __init__(self, w1, w2, w3, w4):
        self.w1 = w1 # 1-gram weights
        self.w2 = w2 # 2-grams weights
        self.w3 = w3 # 3-grams weights
        self.w4 = w4 # 4-grams weights
        self.weights = (w1, w2, w3, w4)
    
    def adjust_weights(self):
        weights = (self.w1, self.w2, self.w3, self.w4)
        return tuple(w for w in weights if w != 0.0)

    def compute_bleu_score(self, real, predicted):
        adjust_weights = self.adjust_weights()
        score = []
        for (sent1, sent2) in zip(real, predicted):
            sent1 = remove_tags(sent1).split()
            sent2 = remove_tags(sent2).split()
            score.append(sentence_bleu([sent1], sent2, weights=adjust_weights))

        return score
    
    def score(self, reference, hypothesis):
        """計算單一句子的 BLEU"""
        reference = reference.split()
        hypothesis = hypothesis.split()
        try:
            bleu = sentence_bleu([reference], hypothesis, weights=self.weights)
        except:
            bleu = 0.0
        return bleu

    def compute_bleu(self, references, hypotheses):
        """
        計算多句子的平均 BLEU。
        references: List[str]
        hypotheses: List[str]
        """
        assert len(references) == len(hypotheses), "句數不一致！"

        bleu_list = []
        for ref, hyp in zip(references, hypotheses):
            bleu_list.append(self.score(ref, hyp))

        if len(bleu_list) == 0:
            return 0.0

        return sum(bleu_list) / len(bleu_list)
# -------------------------------
# 3. DataCollator & OnDemandEvalTrainer
# -------------------------------

class SimpleDataCollator:
    def __call__(self, batch):
        input_ids = torch.stack([torch.tensor(item["input_ids"]) for item in batch])
        attention_mask = torch.stack([torch.tensor(item["attention_mask"]) for item in batch])
        labels = torch.stack([torch.tensor(item["labels"]) for item in batch])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

class OnDemandEvalTrainer(Trainer):
    def __init__(self, *args, val_target_dir=None, dataset_cls=None, max_seq_length=512, mask_ratio=0.5, use_discontinuous_masking=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.val_target_dir = val_target_dir
        self.dataset_cls = dataset_cls
        self.max_seq_length = max_seq_length
        self.mask_ratio = mask_ratio
        self.use_discontinuous_masking = use_discontinuous_masking
        self.bleu_scorer = BleuScore(1, 0, 0, 0)

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        print(f"\n[EVAL] 正在動態載入並 Mask 驗證資料: {self.val_target_dir} ...")
        
        val_pairs = load_and_mask_data(
            self.val_target_dir, 
            mask_ratio=self.mask_ratio, 
            use_discontinuous_masking=self.use_discontinuous_masking
        )
        
        if not val_pairs:
            print("[WARN] 驗證集為空或路徑錯誤，跳過評估。")
            return {}

        # 1. 呼叫原始的 evaluate 計算 Loss
        temp_eval_dataset = self.dataset_cls(
            val_pairs, 
            self.tokenizer, 
            max_length=self.max_seq_length
        )
        metrics = super().evaluate(
            eval_dataset=temp_eval_dataset, 
            ignore_keys=ignore_keys, 
            metric_key_prefix=metric_key_prefix
        )

        # 2. 隨機抽樣 100 筆生成文字並計算 BLEU
        sample_size = min(100, len(val_pairs))
        eval_subset = val_pairs[:sample_size]
        
        print(f"[EVAL] 開始生成文字以計算 1-gram BLEU Score (抽樣 {sample_size} 筆)...")
        
        system_prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Task: Restore the missing words in the sentence.\n"
            "Rules:\n"
            "1. Replace each <mask> with exactly one word.\n"
            "2. Do NOT change any other words.\n"
            "3. Output ONLY the restored sentence with NO preamble.\n"
            "<|eot_id|>"
        )
        user_template = "<|start_header_id|>user<|end_header_id|>\n\nInput: {masked}\n<|eot_id|>"
        assistant_header = "<|start_header_id|>assistant<|end_header_id|>\n"

        all_preds = []
        all_targets = []
        self.model.eval()

        batch_size = 16
        with torch.inference_mode():
            for i in range(0, len(eval_subset), batch_size):
                batch_pairs = eval_subset[i : i + batch_size]
                prompts = []
                
                for masked, target in batch_pairs:
                    user_block = user_template.format(masked=masked)
                    prompts.append(system_prompt + "\n" + user_block + assistant_header)
                    all_targets.append(target)

                inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.model.device)

                output_ids = self.model.generate(
                    **inputs, 
                    max_new_tokens=128,
                    use_cache=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )

                # 解碼生成的句子
                decoded_batch = self.tokenizer.batch_decode(output_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
                
                # 清理格式後加入預測列表
                for pred_text in decoded_batch:
                    all_preds.append(pred_text.strip())

        # ==========================================
        # 3. 使用您的 BleuScore 計算 1-gram BLEU
        # ==========================================
        avg_bleu = self.bleu_scorer.compute_bleu(all_targets, all_preds)
        print(f"[EVAL] => 平均 BLEU Score (1-gram): {avg_bleu:.4f}")

        # 4. 註冊 metric，讓 EarlyStopping 可以抓到這個分數
        metrics[f"{metric_key_prefix}_bleu"] = avg_bleu

        # ⭐ 新增：手動將 BLEU 補登進 log_history，讓畫圖函式能抓到！
        for entry in reversed(self.state.log_history):
            if "eval_loss" in entry:
                entry[f"{metric_key_prefix}_bleu"] = avg_bleu
                break
    
        # ==========================================
        # ⭐ 關鍵修復：手動喚醒 Early Stopping Callback
        # ==========================================
        for callback in self.callback_handler.callbacks:
            if isinstance(callback, EarlyStoppingCallback):
                # 把帶著 eval_bleu 的完整 metrics 重新餵給它做判定
                callback.on_evaluate(self.args, self.state, self.control, metrics)

        # 釋放記憶體
        del temp_eval_dataset
        del val_pairs
        del eval_subset
        gc.collect() 
        torch.cuda.empty_cache() 

        return metrics

# -------------------------------
# 5. 新增：繪製 Loss 曲線的函式
# -------------------------------
# -------------------------------
# 5. 新增：繪製 Loss 與 BLEU 曲線的函式
# -------------------------------
def plot_loss_curve(log_history, output_dir):
    """
    從 trainer.state.log_history 解析數據並繪製 Loss 與 BLEU 曲線
    """
    print("[PLOT] 正在繪製訓練與驗證曲線...")
    
    # 解析數據
    train_steps = []
    train_loss = []
    eval_steps = []
    eval_loss = []
    eval_bleu = [] # 新增：用來裝 BLEU score

    for entry in log_history:
        # 收集訓練 Loss
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_loss.append(entry["loss"])
            
        # 收集驗證 Loss 與 BLEU
        elif "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_loss.append(entry["eval_loss"])
            # 抓取您在 OnDemandEvalTrainer 註冊的 eval_bleu
            if "eval_bleu" in entry:
                eval_bleu.append(entry["eval_bleu"])

    # 開始繪圖 (建立 1 列 2 欄的圖表)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # ==========================
    # 左圖：Training & Validation Loss
    # ==========================
    if train_steps:
        ax1.plot(train_steps, train_loss, label="Training Loss", color="blue", alpha=0.6)

    ax1.set_xlabel("Steps")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss")  # 標題改為只有 Training Loss
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    # ==========================
    # 右圖：Validation BLEU Score
    # ==========================
    if eval_bleu:
        ax2.plot(eval_steps, eval_bleu, label="Validation BLEU (1-gram)", color="green", marker="o", linewidth=2)
        ax2.set_xlabel("Steps")
        ax2.set_ylabel("BLEU Score")
        ax2.set_title("Validation BLEU Score Curve")
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    
    # 儲存圖片
    save_path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(save_path)
    print(f"[PLOT] 曲線已儲存至: {save_path}")
    plt.close() # 關閉畫布釋放記憶體

# -------------------------------
# 4. main
# -------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="unsloth/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--target_dir", type=str, default="./dataset/target_SNR", help="訓練集 Target 資料夾 (會自動 mask 30%)")
    parser.add_argument("--val_target_dir", type=str, default="./dataset/validation_target_SNR", help="驗證集 Target 資料夾 (會自動 mask 30%)")
    parser.add_argument("--mask_ratio", type=float, default=0.5, help="隨機遮罩比例 (0.0 ~ 1.0)")
    parser.add_argument("--use_discontinuous_masking", type=lambda x: (str(x).lower() in ['true', '1', 'yes']), default=False, help="是否啟用不連續掩蔽機制 (True/False，預設 True)")
    parser.add_argument("--output_dir", type=str, default="./dataset/llama3_8b_mask_sft_with_bleu")
    parser.add_argument("--max_length", type=int, default=448)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_epochs", type=float, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=3407)

    args = parser.parse_args()

    try:
        torch.backends.cuda.enable_cudnn_sdp(False) 
    except AttributeError:
        pass 

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[MODEL] 使用 Unsloth 載入模型: {args.model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = args.model_name,
        max_seq_length = args.max_length,
        dtype = None,
        load_in_4bit = True,
    )
    tokenizer.padding_side = "right"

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

    # 修改：使用 load_and_mask_data 載入訓練集
    print("=== 載入訓練資料並自動遮罩 (Training Data) ===")
    train_pairs = load_and_mask_data(
        args.target_dir, 
        mask_ratio=args.mask_ratio, 
        use_discontinuous_masking=args.use_discontinuous_masking
    )
    
    if len(train_pairs) == 0:
        raise RuntimeError(f"訓練資料夾 {args.target_dir} 無有效資料！")
    
    train_dataset = LlamaMaskSFTDataset(train_pairs, tokenizer, max_length=args.max_length)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100
    )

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
        eval_strategy="steps",
        eval_steps=300,
        save_strategy="steps",
        save_steps=300,
        save_total_limit=1,
        load_best_model_at_end=True ,
        metric_for_best_model="eval_bleu",
        greater_is_better=True,
        report_to=[],
        seed=args.seed,
    )


    #====驗證它真的有在工作?=====
    dummy_eval_dataset = LlamaMaskSFTDataset(
        pairs=[("Dummy mask", "Dummy target")], 
        tokenizer=tokenizer, 
        max_length=16
    )


    trainer = OnDemandEvalTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dummy_eval_dataset, # 傳入 Dummy 騙過檢查
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)],
        val_target_dir=args.val_target_dir,
        dataset_cls=LlamaMaskSFTDataset,
        max_seq_length=args.max_length,
        mask_ratio=args.mask_ratio,
        use_discontinuous_masking=args.use_discontinuous_masking
    )

    print("[TRAIN] 開始 Unsloth 訓練...")
    trainer.train()
    # trainer.train(resume_from_checkpoint=True)

    print(f"[SAVE] 儲存模型到: {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # ⭐⭐⭐ 在這裡加入繪圖呼叫 ⭐⭐⭐
    # 確保有 log_history
    if hasattr(trainer.state, "log_history"):
        plot_loss_curve(trainer.state.log_history, args.output_dir)
    else:
        print("[WARN] 找不到 log_history，無法繪圖。")

    print("[DONE] 訓練流程結束！")

if __name__ == "__main__":
    main()

