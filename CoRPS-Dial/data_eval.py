import random

import numpy as np
from scipy.stats import entropy
from collections import Counter
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm
import re
import json
import torch
from pathlib import Path

# ==================== 数据准备（请替换为您的实际数据） ====================
#real_folder = Path(r"Dialogue")   # 换成自己的路径
synthetic_folder = Path(r"eval_syn_dialog-test")
real_dialogues = []
ori_synthetic_dialogues = []

for file in synthetic_folder.glob("*.json"):
    try:
        data = json.loads(file.read_text(encoding='utf-8'))
        # 拼成 "医生: xxx" / "患者: xxx"
#        if 'third_dialog' in data:
#            new_dialog = data['third_dialog']
#        else:
#           new_dialog = data['second_dialog']
        turns = [f"{t['role']}：{t['content']}" for t in data['ori_dialog']]
        ori_synthetic_dialogues.append(turns)
    except Exception as e:
        print(f"跳过异常文件 {file} -> {e}")
    # break

#for file in real_folder.glob("*.txt"):
#   try:
#        lines = [ln.strip() for ln in file.read_text(encoding='utf-8').splitlines() if ln.strip()]
#        real_dialogues.append(lines)
#    except Exception as e:
#        print(f"跳过异常文件 {file} -> {e}")
    # break
print("原始：",len(ori_synthetic_dialogues))
epoch=1
k_li=[30]
for k in k_li:
    for i in range(epoch):
        synthetic_dialogues=random.sample(ori_synthetic_dialogues,k)
        print(len(synthetic_dialogues))
        # ==================== 1. 统计分布分析（KL & JS Divergence） ====================

        # 1.1 对话轮次长度分布
        print("进入对话轮次长度分布！！")
        # real_turns = np.array([len(dlg) for dlg in real_dialogues])
        syn_turns = np.array([len(dlg) for dlg in synthetic_dialogues])

        # print(f"真实：均值 {real_turns.mean():.2f}, 标准差 {real_turns.std():.2f}, 中位数 {np.median(real_turns):.1f}")
        print(f"合成：均值 {syn_turns.mean():.2f}, 标准差 {syn_turns.std():.2f}, 中位数 {np.median(syn_turns):.1f}")

        # 使用相同 bins 进行直方图归一化（推荐方式）
        # max_turn = max(real_turns.max(), syn_turns.max()) + 1
        # bins = np.arange(0, max_turn + 1)  # 每个轮次一个 bin

        # real_hist, _ = np.histogram(real_turns, bins=bins, density=True)
        # syn_hist, _ = np.histogram(syn_turns, bins=bins, density=True)

        # real_hist += 1e-10
        # syn_hist += 1e-10
        # real_hist /= real_hist.sum()
        # syn_hist /= syn_hist.sum()

        # kl_turn = entropy(real_hist, syn_hist)
        # js_turn = jensenshannon(real_hist, syn_hist) ** 2

        # print(f"KL Divergence (real → syn): {kl_turn:.4f}")
        # print(f"JS Divergence: {js_turn:.4f}  ← 越小越相似（理想 <0.05）\n")

        # 1.2 句子长度分布（字符数）
        print("进入句子长度分布！！")
        # real_lens = np.array([len(s) for dlg in real_dialogues for s in dlg])
        syn_lens = np.array([len(s) for dlg in synthetic_dialogues for s in dlg])

        # print(f"真实：均值 {real_lens.mean():.2f}, 标准差 {real_lens.std():.2f}")
        print(f"合成：均值 {syn_lens.mean():.2f}, 标准差 {syn_lens.std():.2f}")

        # 统一 bins（建议 50 以内，避免稀疏）
        # bins = 50
        # range_max = max(real_lens.max(), syn_lens.max()) + 1
        # hist_range = (0, range_max)

        # real_hist_len, bin_edges = np.histogram(real_lens, bins=bins, range=hist_range, density=True)
        # syn_hist_len, _ = np.histogram(syn_lens, bins=bins, range=hist_range, density=True)

        # real_hist_len += 1e-10
        # syn_hist_len += 1e-10
        # real_hist_len /= real_hist_len.sum()
        # syn_hist_len /= syn_hist_len.sum()

        # kl_len = entropy(real_hist_len, syn_hist_len)
        # js_len = jensenshannon(real_hist_len, syn_hist_len) ** 2

        # print(f"KL Divergence: {kl_len:.4f}")
        # print(f"JS Divergence: {js_len:.4f}  ← 越小越相似（理想 <0.03）\n")

        # 1.3 词汇量分布（字符频次，适合中文）-分布一致性-JS 散度 - 字符频率分布
        print("进入字符分布！！")
        def get_char_distribution(dialogues):
            cnt = Counter()
            for dlg in dialogues:
                for s in dlg:
                    # 统一清洗：去除常见标点和空格，保留汉字、数字、字母
                    clean = re.sub(r"[：，。？！、\s]", "", s)
                    cnt.update(clean)
            total = sum(cnt.values())
            return cnt, total

        # real_cnt, real_total = get_char_distribution(real_dialogues)
        syn_cnt, syn_total = get_char_distribution(synthetic_dialogues)

        # all_chars = sorted(set(real_cnt.keys()) | set(syn_cnt.keys()))

        # real_p = np.array([real_cnt.get(c, 0) + 1e-10 for c in all_chars])
        # syn_p = np.array([syn_cnt.get(c, 0) + 1e-10 for c in all_chars])

        # real_p /= real_p.sum()
        # syn_p /= syn_p.sum()

        # kl_char = entropy(real_p, syn_p)
        # js_char = jensenshannon(real_p, syn_p) ** 2
        print(f"合成: {len(syn_cnt)}")
        # print(f"真实独特字符数: {len(real_cnt)}, 合成: {len(syn_cnt)}")
        # print(f"KL Divergence: {kl_char:.4f}")
        # print(f"JS Divergence: {js_char:.4f}  ← 越小越相似（理想 <0.02）")

        # Tokens/Turn
        print("进入Tokens/Turn！！")
        from transformers import AutoTokenizer
        import statistics

        # 强烈推荐使用生成数据时所用的 Qwen 版本
        # 常见选项：
        # "Qwen/Qwen2-7B-Instruct"     # 最常用
        # "Qwen/Qwen2.5-7B-Instruct"    # 最新，tokenizer 略有优化
        # "Qwen/Qwen2-72B-Instruct"     # 大模型，tokenizer 基本一致
        tokenizer = AutoTokenizer.from_pretrained("Qwen2-7B-Instruct", trust_remote_code=True)

        def count_tokens(text: str) -> int:
            # 不添加特殊 token（如 <bos>），只算纯文本内容
            return len(tokenizer.encode(text, add_special_tokens=False))

        def calculate_tokens_per_turn(dialogues: list[list[str]]) -> dict:
            all_turn_tokens = []
            user_turn_tokens = []      # 患者
            assistant_turn_tokens = [] # 医生

            for dialogue in dialogues:
                for i, turn in enumerate(dialogue):
                    tokens = count_tokens(turn)
                    all_turn_tokens.append(tokens)
                    if i % 2 == 0:
                        assistant_turn_tokens.append(tokens)  # 医生先说
                    else:
                        user_turn_tokens.append(tokens)

            total_turns = len(all_turn_tokens)
            if total_turns == 0:
                return {"error": "no turns"}

            return {
                "total_turns": total_turns,
                "total_tokens": sum(all_turn_tokens),
                "avg_tokens_per_turn": round(sum(all_turn_tokens) / total_turns, 2),
                "median_tokens_per_turn": statistics.median(all_turn_tokens),
                "avg_user_turn": round(statistics.mean(user_turn_tokens), 2) if user_turn_tokens else 0,
                "avg_assistant_turn": round(statistics.mean(assistant_turn_tokens), 2) if assistant_turn_tokens else 0,
            }

        # 使用示例
        # # real_dialogues = [...]      # 真实数据
        # synthetic_dialogues = [...]   # Qwen 合成的医疗对话
        # real_stats = calculate_tokens_per_turn(real_dialogues)
        syn_stats = calculate_tokens_per_turn(synthetic_dialogues)
        # print("真实数据",real_stats)
        print("合成数据",syn_stats)

        # ==================== 2. 语义一致性评估 ====================
        print("进入语义一致性评估")
        # 需要安装：pip install sentence-transformers torch
        from sentence_transformers import SentenceTransformer, util

        model = SentenceTransformer('./bge-large-zh-v1.5')  # large 比 small 更准，推荐

        def get_dialogue_embedding(dialogue):
            embs = model.encode(dialogue, convert_to_tensor=True, normalize_embeddings=True)
            return torch.mean(embs, dim=0)

        # 1. 整体对话语义相似度
        # real_embs = torch.stack([get_dialogue_embedding(dlg) for dlg in real_dialogues])
        # syn_embs = torch.stack([get_dialogue_embedding(dlg) for dlg in synthetic_dialogues])

        # sim_matrix = util.cos_sim(real_embs, syn_embs)
        # avg_semantic_sim = sim_matrix.mean().item()
        # diag_sim = sim_matrix.diag().mean().item() if len(real_dialogues) == len(synthetic_dialogues) else None

        # print(f"整体对话语义相似度（平均）: {avg_semantic_sim:.4f}")
        # if diag_sim:
        #     print(f"逐对话配对相似度（对角线）: {diag_sim:.4f}  ← 更精确参考这个")

        # 2. 对话内部连贯性
        def compute_coherence(dialogues):
            scores = []
            for dlg in dialogues:
                if len(dlg) < 2: continue
                embs = model.encode(dlg, convert_to_tensor=True, normalize_embeddings=True)
                sims = [util.cos_sim(embs[i], embs[i+1]).item() for i in range(len(dlg)-1)]
                scores.append(np.mean(sims))
            return np.array(scores) if scores else np.array([0])

        # real_coh = compute_coherence(real_dialogues)
        syn_coh = compute_coherence(synthetic_dialogues)
        # print(f"真实对话连贯性: {real_coh.mean():.4f} ± {real_coh.std():.4f}")
        print(f"合成对话连贯性: {syn_coh.mean():.4f} ± {syn_coh.std():.4f}")

        # 3. 可选：医学术语覆盖（简单正则示例）
        # def extract_medical_terms(texts):
        #     # 简单示例：可替换为专业 NER 模型
        #     pattern = r"(头痛|腹痛|发热|咳嗽|呕吐|右下腹|持续多久|伴随症状|[一-十]+天)"
        #     terms = []
        #     for t in texts:
        #         terms.extend(re.findall(pattern, t))
        #     return Counter(terms)

        # real_terms = extract_medical_terms([s for d in real_dialogues for s in d])
        # syn_terms = extract_medical_terms([s for d in synthetic_dialogues for s in d])
        # overlap = set(real_terms.keys()) & set(syn_terms.keys())
        # jaccard = len(overlap) / len(set(real_terms.keys()) | set(syn_terms.keys())) if overlap else 0
        # print(f"医学术语 Jaccard 相似度: {jaccard:.4f}")

        print("进入语义多样性评估")
        import jieba
        from collections import Counter
        import math

        def compute_word_diversity_efficient(dialogues, desc="Processing"):
            """
            高效计算词级 Dist-1, Dist-2, Entropy
            适用于数百万词规模，不构建巨型字符串
            """
            unigram_counter = Counter()
            bigram_counter = Counter()
            total_words = 0

            # 逐对话处理
            for dialogue in tqdm(dialogues, desc=desc, total=len(dialogues)):
                # 连接本对话所有 turn（每条对话独立分词，避免跨对话 bigram 污染）
                full_text = ''.join(dialogue)
                words = jieba.lcut(full_text)

                if len(words) == 0:
                    continue

                # 更新 unigram
                unigram_counter.update(words)
                total_words += len(words)

                # 更新 bigram
                for i in range(len(words) - 1):
                    bigram = (words[i], words[i + 1])
                    bigram_counter[bigram] += 1

            # 计算指标
            unique_unigrams = len(unigram_counter)
            unique_bigrams = len(bigram_counter)
            total_bigrams = sum(bigram_counter.values())  # 等于 total_words - 对话数（近似）

            dist1 = unique_unigrams / total_words if total_words > 0 else 0
            dist2 = unique_bigrams / total_bigrams if total_bigrams > 0 else 0

            # Entropy
            entropy = 0
            if total_words > 0:
                for count in unigram_counter.values():
                    p = count / total_words
                    entropy -= p * math.log2(p)

            return {
                'total_dialogues': len(dialogues),
                'total_words': total_words,
                'unique_words': unique_unigrams,
                'unique_bigrams': unique_bigrams,
                'dist-1': round(dist1, 5),
                'dist-2': round(dist2, 5),
                'entropy': round(entropy, 4)
            }


        # 使用示例
        # print("=== 真实对话多样性 ===")
        # real_div = compute_word_diversity_efficient(real_dialogues, desc="Real Dialogues")

        print("=== 合成对话多样性 ===")
        syn_div = compute_word_diversity_efficient(synthetic_dialogues, desc="Synthetic Dialogues")

        print("\n=== 多样性指标对比 ===")
        print(f"{'指标':<12} {'合成对话':<15} {'解读'}")
        print(f"{'Dist-1':<12} {syn_div['dist-1']:<15.5f} {'← 越高越多样'}")
        print(f"{'Dist-2':<12} {syn_div['dist-2']:<15.5f} {'← 越高越多样'}")
        print(f"{'Entropy':<12} {syn_div['entropy']:<15.4f} {'← 越高分布越均匀'}")
        print(f"{'总词数':<12}  {syn_div['total_words']:<15,}")

        # 打印对比表
        # print("\n=== 多样性指标对比 ===")
        # print(f"{'指标':<12} {'真实对话':<15} {'合成对话':<15} {'解读'}")
        # print(f"{'Dist-1':<12} {real_div['dist-1']:<15.5f} {syn_div['dist-1']:<15.5f} {'← 越高越多样'}")
        # print(f"{'Dist-2':<12} {real_div['dist-2']:<15.5f} {syn_div['dist-2']:<15.5f} {'← 越高越多样'}")
        # print(f"{'Entropy':<12} {real_div['entropy']:<15.4f} {syn_div['entropy']:<15.4f} {'← 越高分布越均匀'}")
        # print(f"{'总词数':<12} {real_div['total_words']:<15,} {syn_div['total_words']:<15,}")
