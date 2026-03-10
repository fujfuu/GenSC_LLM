'''
用來測試單句的BLEU Score, Simi Score
'''

import torch
from sentence_transformers import SentenceTransformer, util
from nltk.translate.bleu_score import sentence_bleu
from w3lib.html import remove_tags # 這是您原本程式碼有使用的，若沒安裝可拿掉

# ==========================================
# 1. 定義 BLEU 計算類別 (參考您的 GenSC 架構)
# ==========================================
class BleuScoreCalculator:
    def __init__(self):
        # 預設使用 1-gram (只看單字有沒有對到)
        # 如果您想看連續詞組，可以改成 (0.25, 0.25, 0.25, 0.25)
        self.weights = (1, 0, 0, 0) 

    def compute_score(self, reference, hypothesis):
        """
        reference: 正確答案 (Target)
        hypothesis: 預測句子 (Predicted)
        """
        # 1. 移除標籤 (HTML tags 等)
        try:
            ref_clean = remove_tags(reference)
            hyp_clean = remove_tags(hypothesis)
        except:
            # 如果沒有 w3lib，就直接用原句
            ref_clean = reference
            hyp_clean = hypothesis

        # 2. 簡單斷詞 (依照您的程式碼邏輯，使用 split() 以空白切分)
        ref_tokens = ref_clean.strip().split()
        hyp_tokens = hyp_clean.strip().split()

        # 3. 計算 BLEU
        # 注意：sentence_bleu 的標準輸入是 [list_of_references], hypothesis
        try:
            score = sentence_bleu([ref_tokens], hyp_tokens, weights=self.weights)
        except Exception as e:
            print(f"BLEU計算錯誤: {e}")
            score = 0.0
            
        return score

# ==========================================
# 2. 定義 Similarity 計算函式 (SBERT)
# ==========================================
class SimilarityCalculator:
    def __init__(self, device):
        print("正在載入 Sentence-BERT 模型 (第一次執行會需要下載)...")
        # 使用與您程式碼相同的模型
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').to(device)
        self.device = device

    def compute_score(self, reference, hypothesis):
        # 移除標籤
        try:
            ref_clean = remove_tags(reference)
            hyp_clean = remove_tags(hypothesis)
        except:
            ref_clean = reference
            hyp_clean = hypothesis

        # 轉成 Embedding Tensor
        # convert_to_tensor=True 是關鍵
        emb1 = self.model.encode(ref_clean, convert_to_tensor=True, device=self.device)
        emb2 = self.model.encode(hyp_clean, convert_to_tensor=True, device=self.device)

        # 計算 Cosine Similarity
        # util.cos_sim 回傳的是 Tensor，需用 .item() 取出數值
        score = util.cos_sim(emb1, emb2).item()
        
        return score

# ==========================================
# 3. 主程式執行區
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- 初始化計算器 ---
    bleu_calc = BleuScoreCalculator()
    sim_calc = SimilarityCalculator(device)

    print("-" * 30)

    # ==========================================
    # 📝 在這裡修改您想測試的句子
    # ==========================================
    
    # 0dB / GenSC
    target_1 = 'I therefore support the Viola report'
    pred_1   = 'I therefore support the Mayor of Conduct'


    # 9dB / LLM
    target_2 = 'I therefore support the Viola report'
    pred_2   = 'I therefore support the text of Amendment'


    # 18dB
    target_3 =  "Demands that the Ecofin Council should accept the recommendation of the European Commission for the broad economic guidelines as supported by the present resolution of the European Parliament"
    pred_3   = "Firstly that the Ecofin Council should accept the recommendation of the European Commission for the broad economic guidelines as supported by the present resolution of the European Parliament"

    # --- 執行測試 ---
    test_pairs = [
        (target_1, pred_1),
        (target_2, pred_2),
        (target_3, pred_3)
    ]

    for idx, (tgt, pred) in enumerate(test_pairs):
        print(f"\n測試組 {idx+1}:")
        print(f"  Target (答案): {tgt}")
        print(f"  Pred   (預測): {pred}")
        
        # 計算 BLEU (0~1)
        b_score = bleu_calc.compute_score(tgt, pred)
        
        # 計算 Similarity (0~1)
        s_score = sim_calc.compute_score(tgt, pred)

        print(f"  Result -> BLEU: {b_score:.4f} | Similarity: {s_score:.4f}")

    print("-" * 30)