"""
文本分块独立验证脚本（DP Semantic Chunking）
用于毕业设计：面向检索增强生成的文本块主题识别

验证目标：
1. 动态规划语义分块的 chunk 数量与长度分布
2. Topic Coherence 统计特性
3. 与 fixed-size 分块公平对比
4. lambda_penalty 参数的影响分析
"""

import sys
import os
import json
import random
import numpy as np
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightrag.utils import TiktokenTokenizer
from chunking.DP_semantic_chunk import semantic_chunking_dp

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Handle both module and direct script execution
try:
    from .utils import save_chunks_to_json
except ImportError:
    from chunking.utils import save_chunks_to_json


# =========================
# 基础工具（与 fixed 脚本完全一致）
# =========================

_ENCODER = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def split_sentences(text: str) -> List[str]:
    import re
    sents = re.split(r"[。！？.!?]\s*", text)
    return [s.strip() for s in sents if s.strip()]


def topic_coherence(chunk_text: str) -> float:
    sentences = split_sentences(chunk_text)
    if len(sentences) <= 1:
        return 1.0

    embeddings = _ENCODER.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    centroid = embeddings.mean(axis=0, keepdims=True)
    sims = cosine_similarity(embeddings, centroid)
    return float(sims.mean())


# =========================
# 数据加载（与 fixed 脚本一致）
# =========================

from typing import List, Dict
import os

def load_test_documents() -> List[Dict[str, str]]:
    path = os.path.join(os.path.dirname(__file__), "test_documents.txt")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()  # 直接读取文本内容
    
    # 从内容中提取标题（第一行）
    lines = content.split('\n')
    title = lines[0].strip() if lines else "未知标题"
    
    return [
        {
            "id": "doc_1",  # 给一个唯一ID
            "title": title,
            "content": content,
        }
    ]


# =========================
# 核心验证逻辑
# =========================

def validate_dp_semantic_chunking():
    tokenizer = TiktokenTokenizer()
    docs = load_test_documents()

    # DP 语义分块的"关键实验变量"
    # lambda_penalty 控制分块数量：值越大，分块数越少
    dp_configs = [
        {
            "name": "dp_lambda=0.1",
            "lambda_penalty": 0.1,
            "chunk_token_size": 1200,
            "min_chunk_tokens": 200,
        },
        {
            "name": "dp_lambda=0.3",
            "lambda_penalty": 0.3,
            "chunk_token_size": 1200,
            "min_chunk_tokens": 200,
        },
        {
            "name": "dp_lambda=0.5",
            "lambda_penalty": 0.5,
            "chunk_token_size": 1200,
            "min_chunk_tokens": 200,
        },
    ]

    results = []

    for cfg in dp_configs:
        print("\n" + "=" * 80)
        print(f"配置: {cfg['name']}")
        print("=" * 80)

        for doc in docs:
            chunks = semantic_chunking_dp(
                tokenizer=tokenizer,
                content=doc["content"],
                split_by_character=None,
                split_by_character_only=False,
                chunk_overlap_token_size=0,
                chunk_token_size=cfg["chunk_token_size"],
                min_chunk_tokens=cfg["min_chunk_tokens"],
                lambda_penalty=cfg["lambda_penalty"],
            )

            save_chunks_to_json(
                doc_id=doc["id"],
                config_name=cfg["name"],
                chunks=chunks
            )

            token_sizes = [c["tokens"] for c in chunks]
            coherences = [topic_coherence(c["content"]) for c in chunks]

            stat = {
                "config": cfg["name"],
                "doc_id": doc["id"],
                "num_chunks": len(chunks),
                "token_mean": float(np.mean(token_sizes)) if token_sizes else 0,
                "token_std": float(np.std(token_sizes)) if token_sizes else 0,
                "token_min": int(min(token_sizes)) if token_sizes else 0,
                "token_max": int(max(token_sizes)) if token_sizes else 0,
                "coherence_mean": float(np.mean(coherences)) if coherences else 0,
                "coherence_std": float(np.std(coherences)) if coherences else 0,
            }
            results.append(stat)

            print(f"\n文档: {doc['title']}")
            print(f"  分块数: {stat['num_chunks']}")
            print(
                f"  Token 分布: mean={stat['token_mean']:.1f}, "
                f"std={stat['token_std']:.1f}, "
                f"min={stat['token_min']}, max={stat['token_max']}"
            )
            print(
                f"  Topic Coherence: mean={stat['coherence_mean']:.3f}, "
                f"std={stat['coherence_std']:.3f}"
            )

            # 人工 sanity check
            print("  示例 Chunk（随机抽样）:")
            for c in random.sample(chunks, k=min(2, len(chunks))):
                preview = c["content"][:120].replace("\n", " ")
                print(f"    - {preview}...")

    # 保存结果（与 fixed 输出结构一致）
    out_path = "chunking/output/dp_semantic_chunking_validation.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✓ DP Semantic Chunking 验证结果已保存至: {out_path}")


if __name__ == "__main__":
    validate_dp_semantic_chunking()
