import os
import asyncio
import nest_asyncio
from functools import partial

from lightrag import LightRAG, QueryParam
from lightrag.llm.hf import hf_model_complete, hf_embed
from lightrag.utils import EmbeddingFunc

from lightrag.operate import chunking_by_token_size
# from lightrag.chunking.semantic_chunker import semantic_chunking

from transformers import AutoModel, AutoTokenizer

# =========================
# 1. 强制离线（非常关键）
# =========================
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

nest_asyncio.apply()

# =========================
# 2. 路径配置（按你机器实际情况）
# =========================
WORKING_DIR = "./dickens"

# 分块方法选择: 'semantic' 或 'token'（默认为 'token'）
CHUNKING_METHOD = "token"

LLM_MODEL_PATH = "/home/asy/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct"

# LLM_MODEL_PATH = (
#     "/home/asy/.cache/huggingface/hub/"
#     "models--Qwen--Qwen2.5-7B-Instruct/"
#     "snapshots/ba1cf1846d7df0a0591d6c00649f57e798519da8"
# )

EMBED_MODEL_PATH = (
    "/home/asy/.cache/huggingface/hub/"
    "models--sentence-transformers--all-MiniLM-L6-v2/"
    "snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"   # 如果有多个 snapshot，建议直接写具体那个
)

os.makedirs(WORKING_DIR, exist_ok=True)

# =========================
# 3. 初始化 RAG
# =========================
async def initialize_rag():
    # ---- Embedding 模型（本地）----
    embed_tokenizer = AutoTokenizer.from_pretrained(
        EMBED_MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )

    embed_model = AutoModel.from_pretrained(
        EMBED_MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )

    # 根据 CHUNKING_METHOD 选择分块函数
    if CHUNKING_METHOD == "semantic":
        chunking_func = partial(
            semantic_chunking,
            # chunk_token_size=1200,
            min_chunk_tokens=200,
            similarity_threshold=0.75,
        )
    else:
        chunking_func = chunking_by_token_size

    rag = LightRAG(
        working_dir=WORKING_DIR,

        # ===== LLM（本地 Qwen）=====
        llm_model_func=hf_model_complete,
        llm_model_name=LLM_MODEL_PATH,

        # ===== Embedding =====
        embedding_func=EmbeddingFunc(
            embedding_dim=384,
            max_token_size=5000,
            func=lambda texts: hf_embed.func(
                texts,
                tokenizer=embed_tokenizer,
                embed_model=embed_model,
            ),
        ),
    )

    await rag.initialize_storages()
    return rag


# =========================
# 4. 主流程
# =========================
def main():
    rag = asyncio.run(initialize_rag())

    with open("./hotpot-master/hotpot-master/hotpot_corpus.txt", "r", encoding="utf-8") as f:
        rag.insert(f.read())

    # print(
    #     rag.query(
    #         "What are the top themes in this story?",
    #         param=QueryParam(mode="local"),
    #     )
    # )

    # print(
    #     rag.query(
    #         "What are the top themes in this story?",
    #         param=QueryParam(mode="global"),
    #     )
    # )


if __name__ == "__main__":
    main()
