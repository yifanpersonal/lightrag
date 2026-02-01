# chunking/chunking_wrapper.py
import json
from typing import List, Dict, Any, Optional
from lightrag.operate import chunking_by_token_size
from lightrag.utils import Tokenizer

# =========================
# 1. 载入预计算的 chunks
# =========================

_PRECOMPUTED_CHUNKS = {}

def load_precomputed_chunks(path: str):
    """
    读取 hotpot_chunks_xxx.jsonl
    构建: doc_id -> List[chunk]
    """
    global _PRECOMPUTED_CHUNKS
    _PRECOMPUTED_CHUNKS.clear()

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            doc_id = chunk["doc_id"]
            _PRECOMPUTED_CHUNKS.setdefault(doc_id, []).append(chunk)

    print(f"[ChunkingWrapper] Loaded chunks for {len(_PRECOMPUTED_CHUNKS)} documents")


# =========================
# 2. wrapper chunking_func
# =========================

def wrapper_chunking_func(
    tokenizer: Tokenizer,
    content: str,
    split_by_character: Optional[str],
    split_by_character_only: bool,
    chunk_overlap_token_size: int,
    chunk_token_size: int,
) -> List[Dict[str, Any]]:
    """
    如果 content 以 ###DOC_ID:xxx 开头：
        → 返回预计算 chunk
    否则：
        → fallback 到 LightRAG 原始 fixed chunking
    """

    # ---------- 解析 doc_id ----------
    if content.startswith("###DOC_ID:"):
        try:
            header, _ = content.split("\n", 1)
            doc_id = header.replace("###DOC_ID:", "").strip()

            if doc_id in _PRECOMPUTED_CHUNKS:
                chunks = []
                for c in _PRECOMPUTED_CHUNKS[doc_id]:
                    chunks.append({
                        "content": c["content"],
                        "tokens": c["tokens"],
                        "chunk_order_index": c["chunk_order_index"],
                        "metadata": {
                            "chunk_id": c["chunk_id"],
                            "doc_id": c["doc_id"],
                            "title": c.get("title"),
                            "sentence_range": c.get("sentence_range"),
                            "chunking_strategy": c.get("chunking_strategy"),
                        },
                    })
                return chunks
        except Exception as e:
            print(f"[ChunkingWrapper] failed to use precomputed chunks: {e}")

    # ---------- fallback ----------
    return chunking_by_token_size(
        tokenizer,
        content,
        split_by_character,
        split_by_character_only,
        chunk_overlap_token_size,
        chunk_token_size,
    )
