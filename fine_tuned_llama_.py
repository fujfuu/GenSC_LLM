'''
fine_tuned_llama是將現有的mask_SNR.txt使用llama預測<mask>
'''

import os
import argparse
import torch
import numpy as np
import re
from typing import List
from tqdm import tqdm
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM
# from peft import PeftModel
from unsloth import FastLanguageModel

# ==========================================
# 1. 環境設定與參數讀取
# ==========================================
def get_args():
    parser = argparse.ArgumentParser(description="Llama Inference & Evaluation Standalone Script")
    parser.add_argument('--output', type=str, default='./output/', help="存放 masked_SNR/target_SNR 的資料夾路徑")
    parser.add_argument('--llama_path', type=str, default='./dataset/llama3_8b_mask_sft', help="Fine-tuned Llama 模型路徑")
    parser.add_argument('--batch_size', type=int, default=64, help="Llama 推論批次大小")
    parser.add_argument('--snr_list', type=int, nargs='+', default=[0, 3, 6, 9, 12, 15, 18], help="要執行的 SNR 列表")
    
    args = parser.parse_args()
    
    # 關閉 cuDNN SDPA 避免潛在錯誤
    try:
        torch.backends.cuda.enable_cudnn_sdp(False) 
    except AttributeError:
        pass
        
    return args

args = get_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ==========================================
# 2. 模型載入 (Llama 3.2 & SentenceBERT)
# ==========================================

# 2.1 載入 Sentence-BERT (用於計算 Similarity)
print("[Model] Loading Sentence-BERT...")
# sbert = SentenceTransformer("all-mpnet-base-v2").to(device)
sbert =SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').to(device)

# 2.2 載入 Fine-tuned Llama (Unsloth 加速版)
print(f"[Model] Using Unsloth to load Adapter from: {args.llama_path}")

# 使用 FastLanguageModel 直接載入
# Unsloth 會自動偵測這是 Adapter，並自動去下載/載入對應的 Base Model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = args.llama_path, # 直接指向您的微調輸出資料夾
    max_seq_length = 512,        # 設定最大長度 (建議與訓練時一致或更長)
    dtype = None,                 # 自動偵測 (Float16/Bfloat16)
    load_in_4bit = True,          # ⭐ 使用 4bit 量化進行推論 (省顯存且快)
)

# ⭐⭐⭐ 關鍵步驟：啟用推論加速 ⭐⭐⭐
FastLanguageModel.for_inference(model)

# 重新命名變數以符合後面的程式碼
llama_model = model 
llama_tokenizer = tokenizer

# ⭐⭐⭐ 關鍵修正：推論時必須使用 Left Padding ⭐⭐⭐
llama_tokenizer.padding_side = "left"

# 確保有 pad_token
if llama_tokenizer.pad_token is None:
    llama_tokenizer.pad_token = llama_tokenizer.eos_token
    llama_tokenizer.pad_token_id = llama_tokenizer.eos_token_id

print("[Model] Unsloth Inference Mode Enabled!")
# ==========================================
# 3. 工具類別：BleuScore
# ==========================================
def remove_tags(text):
    """移除 HTML 標籤 (簡單 Regex 版，替代 w3lib)"""
    return re.sub(r'<[^>]+>', '', text)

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

    def compute_bleu(self, references, hypotheses):
        """
        計算多句子的平均 BLEU。
        references: List[str] (Target)
        hypotheses: List[str] (Filled)
        """
        assert len(references) == len(hypotheses), "句數不一致！"

        bleu_list = []
        for ref, hyp in zip(references, hypotheses):
            # 簡單斷詞
            ref_tokens = remove_tags(ref).split()
            hyp_tokens = remove_tags(hyp).split()
            
            try:
                score = sentence_bleu([ref_tokens], hyp_tokens, weights=self.weights)
            except:
                score = 0.0
            bleu_list.append(score)

        if len(bleu_list) == 0:
            return 0.0

        return sum(bleu_list) / len(bleu_list)

# ==========================================
# 4. Llama 核心填空函數
# ==========================================
def fill_mask_with_llama_batch(masked_sentences: List[str], batch_size: int = 32, max_new_tokens: int = 80):
    """
    使用 Fine-tuned LLaMA，以 batch 方式修復 <mask> 句子。
    已更新為針對 Europarl 語料庫的專用 Prompt。
    """
    results = []

    # 使用 tqdm 顯示進度條
    iterator = range(0, len(masked_sentences), batch_size)
    
    for idx in tqdm(iterator, desc="Llama Filling", leave=False):
        batch = masked_sentences[idx : idx + batch_size]

        # 組成 prompt 列表
        prompts = []
        for sent in batch:
            # ⭐ 修改 1: 變數名稱改為 sent，並確保 f-string 格式正確
            # prompt = (
            #     f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            #     f"You are an expert parliamentary transcriber and text restoration specialist. "
            #     f"Your task is to precisely restore missing text in formal political documents from the European Parliament proceedings dataset.\n\n"
            #     f"CRITICAL RULES:\n"
            #     f"1. **STRICT PRESERVATION**: You must preserve all existing, unmasked text EXACTLY as it appears. DO NOT delete, reorder, or modify any unmasked words, punctuation, or characters (even if they seem like typos).\n"
            #     f"2. **FORMAL TONE**: The restored text must strictly adhere to the formal, diplomatic, and parliamentary register of the European Parliament.\n"
            #     f"3. **EXACT REPLACEMENT**: Replace each <mask> token with exactly ONE word - no more, no less.\n"
            #     f"4. **COUNT VERIFICATION**: The number of filled words must exactly match the number of <mask> tokens in the original sentence.\n"
            #     f"5. **CONTEXTUAL ACCURACY**: Fill the <mask> tokens with words that fit the political context (e.g., 'Council', 'Commission', 'Vote', 'Amendment', 'Rapporteur').\n"
            #     f"6. **GRAMMATICAL INTEGRITY**: Ensure the filled words create a grammatically correct English sentence.\n"
            #     f"7. **NO PREAMBLE**: Start your response IMMEDIATELY with the restored text. Do NOT say 'Here is the restored sentence' or 'I have filled the masks'. Just output the sentence.\n"
            #     f"Please restore the following sentence by filling in the <mask> tokens:\n\n"
            #     f"{sent}\n"  # <--- 這裡改用 sent
            #     f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            # )
        

            prompt = (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                "Task: Restore the missing words in the sentence.\n"
                "Rules:\n"
                "1. Replace each <mask> with exactly one word.\n"
                "2. Do NOT change any other words.\n"
                "3. Output ONLY the restored sentence with NO preamble.\n"
                "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                f"Input: {sent}\n"
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
            prompts.append(prompt)

        # Tokenize batch
        enc = llama_tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512, # ⭐ 建議：Prompt 變長了，max_length 最好稍微加大以免截斷
        ).to(device)

        # Inference
        with torch.inference_mode():
            gen_ids = llama_model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.2,   # 保持低溫
                top_p=0.95,
                pad_token_id=llama_tokenizer.eos_token_id,
            )

        # 取得 Prompt 的長度
        prompt_len = enc.input_ids.shape[1]

        for i in range(gen_ids.size(0)):
            # 1. 直接切片：只取 Prompt 之後的 Token
            generated_ids = gen_ids[i][prompt_len:] 
            
            # 2. 解碼這些新 Token (開啟 skip_special_tokens=True 讓它乾淨)
            ans = llama_tokenizer.decode(
                generated_ids,
                skip_special_tokens=True, 
            )

            # 3. 後續清洗邏輯 (Regex) 保持不變
            conversational_patterns = [
                r"^Here is the restored sentence.*?:",
                r"^Here is the restored sentence.*?\n",
                r"^I can only restore the sentence.*?:",
                r"^The restored sentence is.*?:",
                r"^Here is the text.*?:",
                r"^Sure, here is.*?:",
                r"^Here is the sentence with the <mask> tokens filled in.*?:",
                r"^The correct sentence is.*?:",
                r"^The <mask> is.*?:",
            ]
            
            for pattern in conversational_patterns:
                ans = re.sub(pattern, "", ans, flags=re.IGNORECASE | re.DOTALL).strip()

            ans = ans.strip()
            ans = " ".join(ans.split())

            results.append(ans)

    return results
# ==========================================
# 5. 評估函數群
# ==========================================

def evaluate_filled_accuracy(target_path, filled_path, snr):
    """統計 Token Level 正確率"""
    with open(target_path, "r", encoding="utf-8") as ft, \
         open(filled_path, "r", encoding="utf-8") as fp:
        
        total_tokens = 0
        correct_tokens = 0
        
        for tgt_line, pred_line in zip(ft, fp):
            tgt_tokens = tgt_line.strip().split()
            pred_tokens = pred_line.strip().split()
            
            L = min(len(tgt_tokens), len(pred_tokens))
            total_tokens += L
            for i in range(L):
                if tgt_tokens[i] == pred_tokens[i]:
                    correct_tokens += 1
                    
        acc = (correct_tokens / total_tokens) if total_tokens > 0 else 0
        print(f"[Eval] SNR {snr}: Token Accuracy = {acc:.4f} ({correct_tokens}/{total_tokens})")
        return acc


def evaluate_fill_on_mask_slots(masked_path, filled_path, target_path, snr):
    """統計原本 Mask 位置的填空正確率"""
    with open(masked_path, "r", encoding="utf-8") as fm, \
         open(filled_path, "r", encoding="utf-8") as ff, \
         open(target_path, "r", encoding="utf-8") as ft:
        masked_lines = [l.strip() for l in fm]
        filled_lines = [l.strip() for l in ff]
        target_lines = [l.strip() for l in ft]


        total_slots = 0
        correct_slots = 0

    for masked, filled, tgt in zip(masked_lines, filled_lines, target_lines):
        m_toks = masked.split()
        f_toks = filled.split()
        t_toks = tgt.split()
        
        # 1. 取得真實的 Mask 數量 (不管 filled 長度變成怎樣)
        masks_in_sentence = m_toks.count("<mask>")
        
        # 2. 如果這句完全沒 mask，就跳過
        if masks_in_sentence == 0:
            continue

        # 累積總數 (分母)
        total_slots += masks_in_sentence

        # 3. 進行比對 (分子)
        L = min(len(m_toks), len(f_toks), len(t_toks))
        
        for i in range(L):
            if m_toks[i] == "<mask>":
                # 只有在長度對齊的範圍內，且填對了，才算分
                if f_toks[i] == t_toks[i]:
                    correct_slots += 1
                else:
                    pass # 填錯
        
    acc = (correct_slots / total_slots * 100) if total_slots > 0 else 0
    print(f"[Eval] SNR {snr}: Mask Slot Accuracy = {acc:.2f}% ({correct_slots}/{total_slots})")

def evaluate_bleu_sim(target_path, filled_path, snr):
    """計算 BLEU 和 Semantic Similarity"""
    with open(filled_path, "r", encoding="utf-8") as f1:
        pred_lines = [x.strip() for x in f1]
    with open(target_path, "r", encoding="utf-8") as f2:
        tgt_lines = [x.strip() for x in f2]
        
    if not pred_lines:
        return 0.0, 0.0

    # 1. BLEU
    bleu_scorer = BleuScore(1, 0, 0, 0) # 1-gram
    bleu_val = bleu_scorer.compute_bleu(tgt_lines, pred_lines)
    
    # 2. Similarity
    # 批次計算 Embeddings 以加速
    emb1 = sbert.encode(pred_lines, convert_to_tensor=True, device=device, show_progress_bar=False)
    emb2 = sbert.encode(tgt_lines, convert_to_tensor=True, device=device, show_progress_bar=False)
    
    # 計算 pairwise cosine similarity
    cosine_scores = util.cos_sim(emb1, emb2)
    # 取對角線 (自己對自己)
    sim_val = torch.diag(cosine_scores).mean().item()
    
    print(f"[Eval] SNR {snr}: BLEU = {bleu_val:.4f}, Similarity = {sim_val:.4f}")
    return bleu_val, sim_val

# ==========================================
# 6. 主執行流程
# ==========================================
def main():
    print(f"===== Start Evaluation on SNR List: {args.snr_list} =====")
    print(f"Reading files from: {args.output}")
    
    # 確保輸出目錄存在
    if not os.path.exists(args.output):
        raise FileNotFoundError(f"Output folder {args.output} does not exist!")

    overall_bleu = []
    overall_sim = []

    for snr in args.snr_list:
        masked_path = os.path.join(args.output, f"masked_SNR{snr}.txt")
        target_path = os.path.join(args.output, f"target_SNR{snr}.txt")
        filled_path = os.path.join(args.output, f"filled_SNR{snr}.txt")

        # 1. 檢查檔案是否存在
        if not (os.path.exists(masked_path) and os.path.exists(target_path)):
            print(f"\n[Skip] SNR {snr}: 缺少 masked 或 target 檔案。")
            continue

        print(f"\n--- Processing SNR {snr} ---")

        # 2. 讀取 Masked 檔案
        with open(masked_path, "r", encoding="utf-8") as f:
            masked_sents = [l.strip() for l in f if l.strip()]

        if not masked_sents:
            print("[Warn] 檔案為空，跳過。")
            continue

        # 3. 執行 Llama 填空 (Inference)
        filled_sents = fill_mask_with_llama_batch(masked_sents, batch_size=args.batch_size)

        # 4. 存檔 filled_SNR.txt
        with open(filled_path, "w", encoding="utf-8") as f:
            for s in filled_sents:
                f.write(s + "\n")
        print(f"[Save] 已儲存至 {filled_path}")

        # 5. 執行各項評估
        # 5.1 Token Accuracy
        evaluate_filled_accuracy(target_path, filled_path, snr)
        
        # 5.2 Mask Slot Accuracy
        evaluate_fill_on_mask_slots(masked_path, filled_path, target_path, snr)
        
        # 5.3 BLEU & Similarity
        b, s = evaluate_bleu_sim(target_path, filled_path, snr)
        overall_bleu.append(b)
        overall_sim.append(s)

    # 最終平均
    print("\n==============================")
    print("      📌 Overall Average")
    print("==============================")
    if overall_bleu:
        print(f"Average BLEU       : {sum(overall_bleu)/len(overall_bleu):.4f}")
        print(f"Average Similarity : {sum(overall_sim)/len(overall_sim):.4f}")
    else:
        print("沒有執行任何評估。")

if __name__ == "__main__":
    main()