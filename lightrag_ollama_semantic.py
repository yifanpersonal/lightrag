import asyncio
import os
import shutil
import logging
import argparse
import json
from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# 引入你的 rechunk 优化器
from rechunk_semantic import run_rechunk_optimization

# =====================
# 配置
# =====================
WORKING_DIR = "./dickens50_semantic"      # 工作目录根路径
EMBEDDING_MODEL_PATH = "/home/asy/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
LLM_MODEL = "qwen2.5:14b"
EMBEDDING_DEVICE = "cuda:3"

# =====================
# 工具类
# =====================
class LocalSentenceEmbedding:
    def __init__(self, model_path: str):
        self.model = SentenceTransformer(model_path, device=EMBEDDING_DEVICE)
        self.dim = self.model.get_sentence_embedding_dimension()

    async def __call__(self, texts):
        return await asyncio.to_thread(
            self.model.encode, texts, convert_to_numpy=True, normalize_embeddings=True
        )

# =====================
# 自定义分块函数 (关键)
# =====================
# 用于第二阶段：直接使用 rechunk 的结果，不再进行切分
async def passthrough_chunking_func(
    tokenizer, content: str, split_by_character=None, split_by_character_only=False, chunk_overlap_token_size=0, chunk_token_size=0
):
    """
    透传分块器：假设输入的 content 已经是完美的 rechunk，不做任何切分。
    注意：LightRAG 的 insert 接口接收的是一大段文本。
    但在我们的重建阶段，我们将逐个 Rechunk 插入，所以这里的 content 就是一个 Rechunk。
    """
    tokens = len(tokenizer.encode(content))
    return [{
        "content": content,
        "tokens": tokens,
        "chunk_order_index": 0
    }]

# =====================
# LightRAG 工厂
# =====================
async def get_lightrag_instance(working_dir, is_refined=True):
    embedder = LocalSentenceEmbedding(EMBEDDING_MODEL_PATH)
    
    # 重建阶段：使用透传分块器 (Rechunk Pass-through)
    chunk_params = {
        "chunking_func": passthrough_chunking_func
    }

    rag = LightRAG(
        working_dir=working_dir,
        **chunk_params,
        llm_model_func=ollama_model_complete,
        llm_model_name=LLM_MODEL,
        llm_model_kwargs={
            "host": "http://localhost:11435",
            "options": {"num_gpu": 99, "num_ctx": 32768, "temperature": 2, "seed": 42},
            "timeout": 600,
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=embedder.dim,
            max_token_size=3000,
            func=embedder,
        ),
    )
    await rag.initialize_storages()
    return rag

# =====================
# 主迭代流程
# =====================
async def main():
    # 1. 检查当前目录下是否有旧的图谱数据
    graph_path = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
    if not os.path.exists(graph_path):
        print(f"❌ 错误: 在 {WORKING_DIR} 未找到初始图谱。请确保该目录下已有构建好的数据。")
        return

    print(f"🚀 [Step 1] 开始在当前目录进行语义重组优化...")
    
    # 2. 运行优化器生成 optimized_rechunks.json
    rechunk_output_file = os.path.join(WORKING_DIR, "optimized_rechunks.json")
    
    run_rechunk_optimization(
        working_dir=WORKING_DIR,
        output_file=rechunk_output_file
    )
    
    if not os.path.exists(rechunk_output_file):
        print("   ❌ 优化失败，rechunk 文件未生成。")
        return
        
    # 3. 加载重组后的分块数据
    with open(rechunk_output_file, "r", encoding="utf-8") as f:
        rechunk_data = json.load(f)
    
    # rechunk_data 现在是 List，直接提取 content
    rechunk_texts = [item["content"] for item in rechunk_data]
    print(f"   [Step 2] 成功提取 {len(rechunk_texts)} 个语义分块。")

    # 4. 清理旧索引，准备基于语义块重建
    # 注意：我们保留 optimized_rechunks.json，但删除旧的 KV 存储和向量库，以便重新构建高质量图谱
    print(f"   [Step 3] 正在清理旧索引，准备基于语义块重构知识图谱...")
    files_to_clean = [
        "graph_chunk_entity_relation.graphml",
        "kv_store_doc_status.json",
        "kv_store_full_docs.json",
        "kv_store_text_chunks.json",
        "vdb_chunks.json",
        "vdb_entities.json",
        "vdb_relationships.json",
    ]
    for f in files_to_clean:
        fpath = os.path.join(WORKING_DIR, f)
        if os.path.exists(fpath):
            os.remove(fpath)

    # 5. 基于重组后的分块重新构建
    rag_refined = await get_lightrag_instance(WORKING_DIR, is_refined=True)
    
    print(f"   [Step 4] 正在注入语义块并重新提取实体/关系...")
    # 使用 ainsert 重新构图
    for idx, text in enumerate(rechunk_texts):
        if idx % 1 == 0:
            print(f"      进度: {idx}/{len(rechunk_texts)}...")
        await rag_refined.ainsert(text)
        
    await rag_refined.finalize_storages()
    print(f"\n🎉 语义重组构图完成！优化后的知识库已覆盖在: {WORKING_DIR}")

if __name__ == "__main__":
    asyncio.run(main())