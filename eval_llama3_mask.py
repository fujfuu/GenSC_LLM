'''
eval_llama3_mask 是用來評估微調後的模型，對test data.txt做random mask後還原計算score
'''

import os
import argparse
import random
import torch
import numpy as np
from tqdm import tqdm
from unsloth import FastLanguageModel
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer, util
from w3lib.html import remove_tags  # 依照 GenSC.py 的需求

# -------------------------------
# 1. 工具函式與類別 (參考 GenSC.py 與 Train 腳本)
# -------------------------------

class BleuScore():
    """
    從 GenSC.py 移植的 BLEU 計算類別
    """
    def __init__(self, w1, w2, w3, w4):
        self.w1 = w1 # 1-gram weights
        self.w2 = w2 # 2-grams weights
        self.w3 = w3 # 3-grams weights
        self.w4 = w4 # 4-grams weights
    
    def adjust_weights(self):
        weights = (self.w1, self.w2, self.w3, self.w4)
        return tuple(w for w in weights if w != 0.0)

    def compute_bleu_score(self, real, predicted):
        # 針對單一句子的計算封裝 (對應 GenSC.py 的邏輯)
        adjust_weights = self.adjust_weights()
        
        # 移除 tag 並斷詞
        try:
            sent1 = remove_tags(real).split()
            sent2 = remove_tags(predicted).split()
        except:
            # Fallback 如果沒有 w3lib 或字串格式問題
            sent1 = real.split()
            sent2 = predicted.split()
            
        # NLTK 的 sentence_bleu 預設 list of references
        return sentence_bleu([sent1], sent2, weights=adjust_weights)

def random_mask_sentence(text: str, ratio: float = 0.4) -> str:
    """
    從訓練腳本移植：隨機 Masking
    """
    words = text.strip().split()
    if not words:
        return ""
    
    n = len(words)
    n_mask = max(1, int(n * ratio))
    mask_indices = set(random.sample(range(n), n_mask))
    
    new_words = []
    for i in range(n):
        if i in mask_indices:
            new_words.append("<mask>")
        else:
            new_words.append(words[i])
            
    return " ".join(new_words)

# -------------------------------
# 2. 主程式
# -------------------------------

def main():
    parser = argparse.ArgumentParser()
    # 模型路徑 (訓練腳本輸出的 output_dir)
    parser.add_argument("--model_path", type=str, default="./dataset/llama3_8b_mask_sft_with_bleu", help="微調後的 checkpoint 路徑")
    # 測試檔案路徑
    parser.add_argument("--test_file", type=str, default="./dataset/test.txt", help="原始測試文本檔案")
    # 遮罩比例
    parser.add_argument("--mask_ratio", type=float, default=0.4)
    # 其他設定
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 設定隨機種子
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1. 載入模型 (使用 Unsloth 加速推論)
    print(f"[MODEL] 載入微調模型: {args.model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = args.model_path,
        max_seq_length = args.max_seq_length,
        dtype = None,
        load_in_4bit = True,
    )
    FastLanguageModel.for_inference(model) # 啟用原生推論加速

    # 2. 準備 Prompt 格式 (必須與 Training 一致)
    system_prompt = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Task: Restore the missing words in the sentence.\n"
        "Rules:\n"
        "1. Replace each <mask> with exactly one word.\n"
        "2. Do NOT change any other words.\n"
        "3. Output ONLY the restored sentence with NO preamble.\n"
        "<|eot_id|>"
    )
    user_template = (
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Input: {masked}\n"
        "<|eot_id|>"
    )
    assistant_header = "<|start_header_id|>assistant<|end_header_id|>\n"

    # 3. 讀取並處理測試資料
    print(f"[DATA] 讀取測試檔: {args.test_file}")
    with open(args.test_file, "r", encoding="utf-8") as f:
        target_sentences = [line.strip() for line in f if line.strip()]

    # 產生 Masked Sentences
    masked_sentences = [random_mask_sentence(s, args.mask_ratio) for s in target_sentences]
    print(f"[DATA] 測試樣本數: {len(target_sentences)}")

    # 4. 載入評估模型 (SBERT & BLEU)
    print("[EVAL] 載入評估指標模型 (SBERT)...")
    sbert_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    # 使用 GenSC.py 的設定：只看 1-gram
    bleu_scorer = BleuScore(1, 0, 0, 0)

    # 5. 執行推論
    predicted_sentences = []
    print("[INFERENCE] 開始生成...")
    
    # 這裡使用單筆推論以確保 Prompt 格式最精準 (可視需要改為 Batch)
    for masked_text in tqdm(masked_sentences):
        # 組裝 Prompt
        prompt = system_prompt + "\n" + user_template.format(masked=masked_text) + assistant_header
        
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        
        output_ids = model.generate(
            **inputs, 
            max_new_tokens=256,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )
        
        # 解碼 (只取新生成的部分)
        generated_ids = output_ids[0][inputs.input_ids.shape[1]:]
        decoded_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        
        predicted_sentences.append(decoded_text)

    # 6. 計算分數
    print("[EVAL] 計算 BLEU 與 Semantic Similarity...")
    
    bleu_scores = []
    sim_scores = []

    # 批次計算 SBERT Embedding (加速)
    target_embeddings = sbert_model.encode(target_sentences, convert_to_tensor=True)
    pred_embeddings = sbert_model.encode(predicted_sentences, convert_to_tensor=True)
    
    # 計算 Cosine Similarity
    cosine_scores = util.cos_sim(target_embeddings, pred_embeddings)
    # 取對角線 (自己對自己)
    for i in range(len(target_sentences)):
        sim_scores.append(cosine_scores[i][i].item())

    # 計算 BLEU (逐句)
    for target, pred in zip(target_sentences, predicted_sentences):
        score = bleu_scorer.compute_bleu_score(target, pred)
        bleu_scores.append(score)

    avg_bleu = np.mean(bleu_scores)
    avg_sim = np.mean(sim_scores)

    print("\n" + "="*40)
    print(f" Mask Ratio: {args.mask_ratio * 100}%")
    print(f" Average BLEU (1-gram): {avg_bleu:.4f}")
    print(f" Average Similarity:    {avg_sim:.4f}")
    print("="*40)

    # 7. 儲存結果 (方便查看)
    output_log = "eval_results.txt"
    with open(output_log, "w", encoding="utf-8") as f:
        f.write(f"Average BLEU: {avg_bleu:.4f}\n")
        f.write(f"Average Similarity: {avg_sim:.4f}\n\n")
        f.write("Index | Masked Input | Prediction | Target | BLEU | Sim\n")
        f.write("-" * 100 + "\n")
        for i in range(len(target_sentences)):
            f.write(f"{i} | {masked_sentences[i]} | {predicted_sentences[i]} | {target_sentences[i]} | {bleu_scores[i]:.4f} | {sim_scores[i]:.4f}\n")
    
    print(f"[DONE] 詳細結果已儲存至 {output_log}")

if __name__ == "__main__":
    main()