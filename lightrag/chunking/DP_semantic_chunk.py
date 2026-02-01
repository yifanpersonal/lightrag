from typing import List, Dict, Any, Optional
import numpy as np
from lightrag.utils import Tokenizer
from sentence_transformers import SentenceTransformer

from .utils import split_into_sentences


# ============================
# 全局加载语义编码模型（避免重复加载）
# ============================
_SENTENCE_ENCODER = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def semantic_chunking_dp(
    tokenizer: Tokenizer,
    content: str,
    split_by_character: Optional[str],
    split_by_character_only: bool,
    chunk_overlap_token_size: int,
    chunk_token_size: int = 1200,   # 最大 chunk token 数（硬约束）
    min_chunk_tokens: int = 200,    # 最小 chunk token 数（避免过碎）
    lambda_penalty: float = 0.3,    # 分块惩罚项（控制 chunk 数）
) -> List[Dict[str, Any]]:
    """
    基于动态规划（Dynamic Programming）的全局最优语义分块方法。

    核心思想：
    - 将文本视为句子序列
    - 在保持句子顺序（chunk 连续性）的前提下
    - 寻找一组最优分割点，使得：
        1) 每个文本块内部语义一致性最大
        2) 文本块长度满足 token 上下限
        3) 分块数量不过多（通过惩罚项控制）

    该方法可视为“顺序受约束的全局语义聚类”。
    """

    # ======================================================
    # 1. 句子级预处理
    # ======================================================
    sentences = split_into_sentences(content)
    if not sentences:
        return []

    num_sents = len(sentences)

    # 每个句子的 token 数（用于长度约束）
    sent_tokens = [len(tokenizer.encode(s)) for s in sentences]

    # token 前缀和：用于 O(1) 计算任意区间 token 数
    token_prefix = [0] * (num_sents + 1)
    for i in range(num_sents):
        token_prefix[i + 1] = token_prefix[i] + sent_tokens[i]

    def tokens_between(i: int, j: int) -> int:
        """
        计算句子区间 [i, j] 的 token 数（闭区间）
        """
        return token_prefix[j + 1] - token_prefix[i]

    # ======================================================
    # 2. 句子语义向量 & 相似度矩阵
    # ======================================================
    embeddings = _SENTENCE_ENCODER.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,  # 归一化后点积=余弦相似度
    )

    # 相似度矩阵 S[i, j] = cosine_similarity(si, sj)
    # 因 embeddings 已归一化，可直接点积
    S = embeddings @ embeddings.T  # shape: (N, N)

    # ======================================================
    # 3. 段内相似度的二维前缀和（加速 score 计算）
    # ======================================================
    # P[a][b] = sum_{i < a, j < b} S[i, j]
    P = np.zeros((num_sents + 1, num_sents + 1))
    for i in range(num_sents):
        for j in range(num_sents):
            P[i + 1, j + 1] = (
                S[i, j]
                + P[i, j + 1]
                + P[i + 1, j]
                - P[i, j]
            )

    def segment_similarity(i: int, j: int) -> float:
        """
        计算句子区间 [i, j] 内部的平均语义相似度
        用于作为 DP 中的 segment score
        """
        length = j - i + 1
        if length <= 1:
            return 0.0

        # 区间 (i..j, i..j) 的相似度总和
        total_sim = (
            P[j + 1, j + 1]
            - P[i, j + 1]
            - P[j + 1, i]
            + P[i, i]
        )

        # 归一化（避免偏向更长的段）
        return total_sim / (length * length)

    # ======================================================
    # 4. 动态规划：寻找全局最优分割
    # ======================================================
    NEG_INF = -1e9

    # dp[k]：前 k 个句子（0..k-1）的最优得分
    dp = [NEG_INF] * (num_sents + 1)
    dp[0] = 0.0

    # prev[k]：到达 dp[k] 时，上一个切分点的位置
    prev = [-1] * (num_sents + 1)

    for k in range(1, num_sents + 1):
        # 枚举上一个切分点 t
        for t in range(k):
            # 当前段是 [t, k-1]
            seg_tokens = tokens_between(t, k - 1)

            # 长度约束（不满足直接跳过）
            if seg_tokens < min_chunk_tokens or seg_tokens > chunk_token_size:
                continue

            seg_score = segment_similarity(t, k - 1)

            # DP 状态转移
            value = dp[t] + seg_score - lambda_penalty

            if value > dp[k]:
                dp[k] = value
                prev[k] = t

    # ======================================================
    # 5. 回溯得到最优分段
    # ======================================================
    boundaries = []
    idx = num_sents
    while idx > 0:
        t = prev[idx]
        if t < 0:
            break
        boundaries.append((t, idx - 1))
        idx = t

    boundaries.reverse()  # 从前往后

    # ======================================================
    # 6. 构建 LightRAG 所需的 chunk 格式
    # ======================================================
    chunk_dicts: List[Dict[str, Any]] = []

    for chunk_idx, (i, j) in enumerate(boundaries):
        chunk_text = "。".join(sentences[i : j + 1])
        token_count = tokens_between(i, j)

        chunk_dicts.append(
            {
                "content": chunk_text,
                "tokens": token_count,
                "chunk_order_index": chunk_idx,
                "metadata": {
                    "chunking_strategy": "semantic_dp",
                    "sentence_range": [i, j],
                    "segment_score": segment_similarity(i, j),
                    "lambda_penalty": lambda_penalty,
                },
            }
        )

    return chunk_dicts
