import asyncio
import os
import logging
import logging.config

from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import torch
from chunking_wrapper import (
    load_precomputed_chunks,
    wrapper_chunking_func,
)
import json


# =====================
# 基础配置
# =====================

load_dotenv(dotenv_path=".env", override=False)
WORKING_DIR = "./dickens10"

# =====================
# 日志配置
# =====================

def configure_logging():
    for logger_name in ["uvicorn", "uvicorn.access", "uvicorn.error", "lightrag"]:
        logger_instance = logging.getLogger(logger_name)
        logger_instance.handlers = []
        logger_instance.filters = []

    log_file_path = os.path.abspath("lightrag_ollama_gpu.log")
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {"format": "%(levelname)s: %(message)s"},
                "detailed": {
                    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                },
            },
            "handlers": {
                "console": {
                    "formatter": "default",
                    "class": "logging.StreamHandler",
                },
                "file": {
                    "formatter": "detailed",
                    "class": "logging.handlers.RotatingFileHandler",
                    "filename": log_file_path,
                    "maxBytes": 10 * 1024 * 1024,
                    "backupCount": 5,
                    "encoding": "utf-8",
                },
            },

            "loggers": {
                "lightrag": {
                    "handlers": ["console", "file"],
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )

    logger.setLevel(logging.INFO)
    set_verbose_debug(False)


# =====================
# 本地 embedding 封装（GPU 异步安全）
# =====================

class LocalSentenceEmbedding:
    def __init__(self, model_path: str):
        device = "cpu"
        self.model = SentenceTransformer(model_path, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"Using device for embedding: {device}, dim={self.dim}")


    async def __call__(self, texts):
        import asyncio
        return await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,

        )

# =====================
# 初始化 LightRAG
# =====================
async def initialize_rag():
    embedder = LocalSentenceEmbedding(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    rag = LightRAG(
        working_dir=WORKING_DIR,
        chunk_token_size = 400,

        # Ollama + Qwen LLM
        llm_model_func=ollama_model_complete,
        llm_model_max_async=1,
        entity_extract_max_gleaning=0,
        llm_model_name="qwen2-7b",  # ⚠️ 确认 Ollama 服务端模型名
        llm_model_kwargs={
            "host": "http://localhost:11434",
            "options": {
                "num_gpu": 28,       # 强制将 Qwen2 的 28 层全部打入 GPU
                "num_ctx": 32768,    # 增加上下文，减少分片提取压力
            },
            "timeout": 600,
        },

        # 本地 embedding
        embedding_func=EmbeddingFunc(
            embedding_dim=embedder.dim,
            max_token_size=3000,
            func=embedder,
        ),

        # summary_max_tokens=8192,
    )
    rag.chunking_func = wrapper_chunking_func

    await rag.initialize_storages()
    return rag


load_precomputed_chunks("./hotpot/hotpot_chunks_fixed.jsonl")

# =====================
# 主流程：只构建 KG，不查询
# =====================

async def main():
    os.makedirs(WORKING_DIR, exist_ok=True)
    for fname in [
        "graph_chunk_entity_relation.graphml",
        "kv_store_doc_status.json",
        "kv_store_full_docs.json",
        "kv_store_text_chunks.json",
        "vdb_chunks.json",
        "vdb_entities.json",
        "vdb_relationships.json",
    ]:

        fpath = os.path.join(WORKING_DIR, fname)
        if os.path.exists(fpath):
            os.remove(fpath)
            print(f"Deleted: {fpath}")

    rag = await initialize_rag()

    # ========= 插入文档 =========
    with open("./hotpot/hotpot_corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            content = f"###DOC_ID:{doc['doc_id']}\n{doc['content']}"
            await rag.ainsert(content)

    print("Document inserted.")

    # ========= 只做收尾，不做 query =========
    await rag.llm_response_cache.index_done_callback()
    await rag.finalize_storages()

    print("\n✅ LightRAG GPU pipeline finished.")
    print("Generated files in:", WORKING_DIR)


if __name__ == "__main__":
    configure_logging()
    asyncio.run(main())