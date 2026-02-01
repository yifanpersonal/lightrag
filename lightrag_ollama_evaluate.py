import asyncio
import os
import json
import logging
import re
import string
import torch
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# =====================
# 1. 基础配置
# =====================
load_dotenv(dotenv_path=".env", override=False)

WORKING_DIR = "./dickens50_fixed"
INPUT_QA_FILE = "./hotpot/hotpot_qa_pairs50.json"
OUTPUT_DIR = "./results"
# 仅保留需要测试的模式
MODES_TO_TEST = ["naive"]

# 检索参数：决定检索上下文的丰富程度
TOP_K = 30  
CHUNK_TOP_K = 10

# =====================
# 2. 核心评估工具类 (仅保留 Recall 相关)
# =====================
class RecallEvaluator:
    @staticmethod
    def normalize_text(text):
        """标准化文本以提高匹配准确度"""
        if not text: return ""
        text = text.lower()
        # 移除标点符号
        text = text.translate(str.maketrans('', '', string.punctuation))
        return " ".join(text.split())

    @classmethod
    def calculate_sentence_recall(cls, retrieved_context, gold_sentences):
        """
        计算句子级召回率：(检索到的金标准句子数) / (总金标准句子数)
        """
        if not gold_sentences:
            return 0.0, []

        norm_retrieved = cls.normalize_text(retrieved_context)
        hits = []
        
        for sent in gold_sentences:
            norm_sent = cls.normalize_text(sent)
            # 1. 完全包含匹配
            if norm_sent in norm_retrieved:
                hits.append(sent)
            # 2. 长句子模糊匹配 (处理切分导致的微小差异)
            elif len(norm_sent) > 50 and norm_sent[:int(len(norm_sent)*0.8)] in norm_retrieved:
                hits.append(sent)

        recall = len(hits) / len(gold_sentences) if len(gold_sentences) > 0 else 0.0
        return recall, hits

# =====================
# 3. 初始化部分
# =====================
class LocalSentenceEmbedding:
    def __init__(self, model_path: str):
        local_model_path = "/home/asy/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
        device = "cuda:3"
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

async def initialize_rag():
    embedder = LocalSentenceEmbedding(
        model_path="local_cache"
    )
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="qwen2-7b", 
        llm_model_kwargs={
            "host": "http://localhost:11435",
            "options": {"num_ctx": 8192, "temperature": 1.0}, 
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=embedder.dim,
            max_token_size=3000, 
            func=embedder 
        )
    )
    # 只需要加载存储，不需要重新 insert
    await rag.initialize_storages()
    return rag

# =====================
# 4. 主执行流程
# =====================
async def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"🔄 加载 LightRAG (Working Dir: {WORKING_DIR})...")
    rag = await initialize_rag()
    
    with open(INPUT_QA_FILE, "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)
    
    final_results = []
    # 统计累加器
    stats = {m: {"sum_recall": 0.0, "total_hits": 0, "total_gold": 0, "count": 0} for m in MODES_TO_TEST}

    print(f"\n🚀 启动检索召回率专项评估 | 样本数: {len(qa_pairs)}")
    print("-" * 60)

    for i, item in enumerate(qa_pairs):
        # 定期清理缓存
        if i % 5 == 0: torch.cuda.empty_cache()

        question = item.get('question')
        gold_sents = item.get('gold_sentences', [])
        
        if not gold_sents: continue

        record = {
            "id": i,
            "question": question,
            "gold_sentences_count": len(gold_sents),
            "results": {}
        }

        for mode in MODES_TO_TEST:
            try:
                # 核心步骤：仅获取上下文，不调用 LLM 生成答案
                context_str = await rag.aquery(
                    question, 
                    param=QueryParam(
                        mode=mode, 
                        top_k=TOP_K, 
                        chunk_top_k=CHUNK_TOP_K, 
                        only_need_context=True, # 必须开启
                        enable_rerank=False
                    )
                )
                
                # 计算召回率
                recall, hits = RecallEvaluator.calculate_sentence_recall(context_str, gold_sents)

                # 更新统计
                stats[mode]["sum_recall"] += recall
                stats[mode]["total_hits"] += len(hits)
                stats[mode]["total_gold"] += len(gold_sents)
                stats[mode]["count"] += 1

                record["results"][mode] = {
                    "recall": round(recall, 4),
                    "hits_count": len(hits),
                    "hit_sentences": hits
                }

                print(f"Q[{i+1}] Mode: {mode:7} | Recall: {recall:.2%}")

            except Exception as e:
                print(f"  ❌ {mode} 失败: {e}")
                record["results"][mode] = {"error": str(e)}

        final_results.append(record)

    # =====================
    # 5. 最终汇总报告
    # =====================
    print("\n" + "="*60)
    print(f"📊 LightRAG 检索阶段召回率评估报告")
    print(f"数据集: {os.path.basename(INPUT_QA_FILE)} | CHUNK_TOP_K: {CHUNK_TOP_K}")
    print("="*60)
    print(f"{'Mode':<10} | {'Avg Recall':<15} | {'Micro-Recall (Total)':<20}")
    print("-" * 60)
    
    for mode in MODES_TO_TEST:
        s = stats[mode]
        if s["count"] > 0:
            avg_recall = s["sum_recall"] / s["count"]
            # 微观召回率：所有样本命中总数 / 所有样本金标准总数
            micro_recall = s["total_hits"] / s["total_gold"] if s["total_gold"] > 0 else 0
            print(f"{mode:<10} | {avg_recall:<15.2%} | {micro_recall:<20.2%}")
    print("="*60)

    # 保存结果
    out_path = os.path.join(OUTPUT_DIR, "recall@10_results5_semantic.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ 评估完成！详细召回数据已保存至: {out_path}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR)
    asyncio.run(main())