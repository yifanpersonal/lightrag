from typing import List, Dict, Any, Optional
import numpy as np
from lightrag.utils import Tokenizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from .utils import split_into_sentences


# ⚠️ 模型只加载一次
_SENTENCE_ENCODER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def semantic_chunking(
    tokenizer: Tokenizer,
    content: str,
    split_by_character: Optional[str],  # 预留的字符级拆分参数
    split_by_character_only: bool,  # 预留的纯字符拆分标记
    chunk_overlap_token_size: int,  # 块重叠标记数
    chunk_token_size: int = 300,  # 单个块的最大标记数限制
    min_chunk_tokens: int = 100,  # 块的最小标记数（避免语义拆分出过短的块）
    similarity_threshold: float = 0.75,  # 语义相似度阈值（低于此值则考虑拆分）
) -> List[Dict[str, any]]:
    """
    顺序语义感知动态分块算法核心实现。
    核心逻辑：在保持句子原始顺序的前提下，通过语义相似度判断合并句子，同时保证块长度不超限。
    解决的问题：避免传统固定长度分块导致的语义割裂，同时通过长度限制保证块大小可控。
    """

    # 1. 句子拆分：将原始文本拆分为独立句子
    sentences = split_into_sentences(content)
    if not sentences:
        return []

    # 2. 句子嵌入：将每个句子转换为语义向量
    embeddings = _SENTENCE_ENCODER.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    chunks: List[str] = []  # 存储最终分好的块
    current_chunk: List[str] = []  # 临时存储当前正在构建的块的句子
    current_embeddings: List[np.ndarray] = []  # 存储当前块中句子的嵌入向量（用于计算整体语义）
    current_tokens = 0  # 记录当前块已累计的标记数（用于长度控制）
    chunk_index = 0  # 块索引（仅用于计数，无实际功能）

    # 遍历每个句子及其对应的语义向量
    for sent, sent_emb in zip(sentences, embeddings):
        sent_tokens = len(tokenizer.encode(sent))

        # 计算与当前 chunk 的语义相似度
        if current_embeddings:
            # 计算当前块所有句子嵌入的"质心向量"（通过平均所有句子向量，代表当前块的整体语义）
            centroid = np.mean(current_embeddings, axis=0, keepdims=True)
            # 计算当前句子向量与块质心向量的余弦相似度（值越高，语义越匹配当前块）
            sim = cosine_similarity(
                sent_emb.reshape(1, -1),
                centroid.reshape(1, -1)
            )[0][0]
        else:
            sim = 1.0

        tentative_tokens = current_tokens + sent_tokens

        # 是否需要强制分割：当前块已经达到最大token限制
        force_split = tentative_tokens > chunk_token_size

        # 是否允许语义切分
        # 当前块已达到最小标记数（避免拆出太短的块），且当前句子与块的语义相似度低于阈值
        allow_semantic_split = (
            current_tokens >= min_chunk_tokens
            and sim < similarity_threshold
        )

        # 若满足拆分条件且当前块非空，则完成当前块并重置构建状态
        if (allow_semantic_split or force_split) and current_chunk:
            # 将当前块的句子用中文句号连接（保持自然语言连贯性）
            chunks.append("。".join(current_chunk))
            chunk_index += 1

            # 重置当前块变量，准备构建新块
            current_chunk = []
            current_embeddings = []
            current_tokens = 0

        # 加入当前句子到块中
        current_chunk.append(sent)
        current_embeddings.append(sent_emb)
        current_tokens += sent_tokens

    # 3. 处理剩余句子：遍历结束后，若当前块仍有未保存的句子，补充到结果中
    if current_chunk:
        chunks.append("。".join(current_chunk))

    # 4. 转成 LightRAG chunk 格式
    chunk_dicts: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        token_count = len(tokenizer.encode(chunk))
        chunk_dicts.append(
            {
                "content": chunk,
                "tokens": token_count,
                "chunk_order_index": idx,
                "metadata": {
                    "chunking_strategy": "semantic",
                    "min_chunk_tokens": min_chunk_tokens,
                    "similarity_threshold": similarity_threshold,
                },
            }
        )

    return chunk_dicts
