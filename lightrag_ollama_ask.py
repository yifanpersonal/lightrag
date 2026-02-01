import asyncio
import os
import json
import logging
import logging.config
import time

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# =====================
# 基础配置
# =====================
load_dotenv(dotenv_path=".env", override=False)
WORKING_DIR = "./dickens1000"  # 指向你之前构建好的图谱目录
INPUT_QA_FILE = "./hotpot/hotpot_qa_pairs1000.json"  # 你的输入文件路径
OUTPUT_DIR = "./results"

# =====================
# 日志配置
# =====================
def configure_logging():
    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)
    set_verbose_debug(False)

# =====================
# 本地 embedding 封装
# =====================
class LocalSentenceEmbedding:
    def __init__(self, model_path: str):
        device = "cuda:0"
        self.model = SentenceTransformer(model_path, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"Using device for embedding: {device}, dim={self.dim}")

    async def __call__(self, texts):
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
        llm_model_func=ollama_model_complete,
        llm_model_name="qwen2-7b", 
        llm_model_kwargs={
            "host": "http://localhost:11434",
            "options": {
                "num_gpu": 28,      
                "num_ctx": 32768,    
                "temperature": 0.0, 
            },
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
# 主流程：执行测试
# =====================
async def main():
    # 1. 环境检查
    if not os.path.exists(WORKING_DIR):
        print(f"Error: 目录 {WORKING_DIR} 不存在！")
        return
    
    if not os.path.exists(INPUT_QA_FILE):
        print(f"Error: 找不到测试文件 {INPUT_QA_FILE}，请确认路径正确。")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 2. 载入外部数据
    print(f"Loading QA pairs from {INPUT_QA_FILE}...")
    with open(INPUT_QA_FILE, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)
    
    # 如果你的 JSON 是个列表，且包含 question/answer 键：
    print(f"Successfully loaded {len(qa_pairs)} questions.")

    # 3. 初始化 RAG
    print("Loading RAG from existing storage...")
    rag = await initialize_rag()
    
    results = []
    
    # 4. 循环测试
    print(f"\n开始测试...\n")
    
    for i, item in enumerate(qa_pairs):
        start_time = time.time()
        
        # 兼容性处理：防止键名不完全匹配（比如有的叫 'answer' 有的叫 'ground_truth'）
        question = item.get('question') or item.get('query')
        ground_truth = item.get('answer') or item.get('ground_truth')
        
        if not question:
            print(f"⚠️ Skip index {i}: No question found.")
            continue

        print(f"🔹 [{i+1}/{len(qa_pairs)}] Question: {question}")
        
        try:
            # 使用 hybrid 模式
            response = await rag.aquery(
                question, 
                param=QueryParam(mode="hybrid") 
            )
        except Exception as e:
            print(f"❌ Error asking question: {e}")
            response = f"ERROR: {str(e)}"

        elapsed = time.time() - start_time
        
        print(f"✅ Model Answer: {response}")
        print(f"🎯 Ground Truth: {ground_truth}")
        print(f"⏱️ Time: {elapsed:.2f}s\n" + "-"*30)
        
        # 保存结果时保留原始数据中的额外信息（如 level, type）
        record = item.copy()
        record.update({
            "model_prediction": response,
            "time_taken": elapsed,
            "status": "success" if "ERROR" not in str(response) else "failed"
        })
        results.append(record)

    # 5. 保存结果
    output_file = os.path.join(OUTPUT_DIR, "qa_evaluation_results1000.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n测试完成！结果已保存至 {output_file}")

if __name__ == "__main__":
    configure_logging()
    asyncio.run(main())