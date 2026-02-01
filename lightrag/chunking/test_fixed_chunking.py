"""
文本分块独立验证脚本（简化版）
用于毕业设计：面向检索增强生成的文本块主题识别

验证目标：
1. 固定大小分块的 chunk 数量与长度分布
2. Topic Coherence 统计特性
3. 人工 sanity check（内容抽样）
"""

import sys
import os
import json
import random
import numpy as np
from typing import List, Dict, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightrag.utils import TiktokenTokenizer
from chunking_research.chunking_core import chunking_by_token_size

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# =========================
# 基础工具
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
# 数据加载
# =========================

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

def validate_fixed_chunking():
    tokenizer = TiktokenTokenizer()
    docs = load_test_documents()

    configs = [
        ("1200 tokens", 1200, 100),
    ]

    results = []

    for name, chunk_size, overlap in configs:
        print("\n" + "=" * 80)
        print(f"配置: {name}")
        print("=" * 80)

        for doc in docs:
            chunks = chunking_by_token_size(
                tokenizer=tokenizer,
                content=doc["content"],
                chunk_token_size=chunk_size,
                chunk_overlap_token_size=overlap,
            )

            token_sizes = [c["tokens"] for c in chunks]
            coherences = [topic_coherence(c["content"]) for c in chunks]

            stat = {
                "config": name,
                "doc_id": doc["id"],
                "num_chunks": len(chunks),
                "token_mean": np.mean(token_sizes),
                "token_std": np.std(token_sizes),
                "token_min": min(token_sizes),
                "token_max": max(token_sizes),
                "coherence_mean": np.mean(coherences),
                "coherence_std": np.std(coherences),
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

            # 人工 sanity check（随机抽 2 个 chunk）
            print("  示例 Chunk（随机抽样）:")
            for c in random.sample(chunks, k=min(2, len(chunks))):
                preview = c["content"][:120].replace("\n", " ")
                print(f"    - {preview}...")

    # 保存结果（论文用）
    out_path = "chunking/output/fixed_chunking_validation.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✓ 验证结果已保存至: {out_path}")


if __name__ == "__main__":
    validate_fixed_chunking()
