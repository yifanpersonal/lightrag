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
import argparse
from lightrag.chunking.global_clustering import get_semantic_chunking_func

# =====================
# 基础配置
# =====================

load_dotenv(dotenv_path=".env", override=False)
WORKING_DIR = "./dickens1000_dev"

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
        local_model_path = "/home/asy/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
        device = "cuda:0"
        self.model = SentenceTransformer(local_model_path, device=device)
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
async def initialize_rag(use_semantic_chunking=False):
    # ========== 新增打印：子步骤1（嵌入模型初始化） ==========
    print(f"  [SubStep 2.1] Loading LocalSentenceEmbedding (CUDA)...")
    embedder = LocalSentenceEmbedding(
        model_path="local_cache"
    )
    print(f"  [SubStep 2.1] Done (Embedding model loaded)")

    # 1. 决定分块策略
    if use_semantic_chunking:
        print("\n🚀 [Config] Enabling Global Semantic Dynamic Chunking...")
        # ========== 新增打印：子步骤2（语义分块器初始化） ==========
        print(f"  [SubStep 2.2] Initializing semantic chunking func (CUDA:0)...")
        custom_chunk_func = get_semantic_chunking_func(device="cpu")
        print(f"  [SubStep 2.2] Done (Semantic chunk func ready)")
        
        chunk_params = {
            "chunking_func": custom_chunk_func
        }
    else:
        print("\n📦 [Config] Using Default Fixed-Size Chunking (400 tokens)...")
        chunk_params = {
            "chunk_token_size": 300,
            "chunk_overlap_token_size": 50
        }

    # ========== 新增打印：子步骤3（LightRAG实例化） ==========
    print(f"  [SubStep 2.3] Creating LightRAG instance...")
    rag = LightRAG(
        working_dir=WORKING_DIR,
        **chunk_params,
        llm_model_func=ollama_model_complete,
        llm_model_max_async=2,
        entity_extract_max_gleaning=0,
        llm_model_name="qwen2.5:14b",
        llm_model_kwargs={
            "host": "http://localhost:11434",
            "options": {
                "num_gpu": 99,
                "num_ctx": 32768,
                "temperature": 2,
                "seed": 42,
            },
            "timeout": 600,
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=embedder.dim,
            max_token_size=3000,
            func=embedder,
        ),
    )
    print(f"  [SubStep 2.3] Done (LightRAG instance created)")

    # ========== 新增打印：子步骤4（存储初始化） ==========
    print(f"  [SubStep 2.4] Initializing RAG storages...")
    await rag.initialize_storages()
    print(f"  [SubStep 2.4] Done (Storages initialized)")
    
    return rag

# =====================
# 主流程：只构建 KG，不查询
# =====================

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic", action="store_true", help="Enable semantic dynamic chunking")
    args = parser.parse_args()

    # 根据参数设置不同的工作目录，防止覆盖
    global WORKING_DIR
    if args.semantic:
        WORKING_DIR = "./dickens100_semantic"
    else:
        WORKING_DIR = "./dickens1000_dev"
    
    print(f"📂 Working Directory: {WORKING_DIR}")
    # ========== 新增打印：标记步骤开始 ==========
    print(f"[Step 1] Start creating dir and deleting old files...")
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
    print(f"[Step 1] Done (dir/delete)")

    # ========== 新增打印：标记初始化rag开始 ==========
    print(f"[Step 2] Start initializing RAG (semantic={args.semantic})...")
    rag = await initialize_rag(use_semantic_chunking=args.semantic)
    print(f"[Step 2] Done (RAG init)")

    # ========= 插入文档 =========
    print(f"[Step 3] Start reading document...")
    with open("./hotpot/hotpot_corpus1000_dev.txt", "r", encoding="utf-8") as f:
        text = f.read()
    print(f"[Step 3] Done (read doc, length={len(text)})")

    print("Start inserting document...")
    await rag.ainsert(text)
    print("Document inserted.")

    # ========= 只做收尾，不做 query =========
    await rag.llm_response_cache.index_done_callback()
    await rag.finalize_storages()

    print("\n✅ LightRAG GPU pipeline finished.")
    print("Generated files in:", WORKING_DIR)


if __name__ == "__main__":
    configure_logging()
    import sys
    asyncio.run(main())