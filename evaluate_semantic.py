# evaluate.py
# 集成 Rechunk Traceback (回溯) 增强到原有几种评估模式中
# 核心逻辑：Query -> Retrieve Small Chunks -> Traceback to Rechunk (Community) -> Augment Generation

import asyncio
import os
import json
import re
import string
import logging
from collections import Counter
from typing import List, Dict, Optional, Tuple

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc
import numpy as np
from sentence_transformers import SentenceTransformer

# =====================
# 配置区（按需修改）
# =====================
WORKING_DIR = "./dickens50_dev"  # LightRAG 工作目录
QA_FILE_PATH = "./hotpot/hotpot_qa_pairs50.json"  # 待评估的 QA 文件
OUTPUT_FILE = "./results/evaluation_results50_semantic.json"

# --- 检索回溯参数 ---
# 1. 检索阶段：先找出最相关的 10 个原始碎片
TRACE_CHUNK_TOPK = 15 
# 2. 回溯阶段：根据碎片投票，选出支持度最高的 2 个宏观 Rechunk
TRACE_RECHUNK_TOPK = 10
# 3. 增强限制：最大字符数
# MAX_AUG_CHAR_LENGTH = 12000 

TOP_K = 30
CHUNK_TOP_K = 15

# --- 开关 ---
# True: 开启回溯增强（验证你的创新点）
# False: 关闭增强（作为 Baseline 对比）
AUGMENT_WITH_RECHUNKS = False

# 评估模式
MODES = ["naive", "local", "global", "hybrid"]
# 

# 本地 embedding 模型
LOCAL_EMB_MODEL = "/home/asy/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
EMB_DEVICE = "cuda:3"  # 显存充足建议 cuda:0
EMB_BATCH = 64

# =====================
# 评估工具（标准化 + F1/P/R/EM）
# =====================
class Evaluator:
    @staticmethod
    def normalize_answer(s):
        """简单标准化：小写、去标点、去冠词、去多余空格"""
        def remove_articles(text):
            return re.sub(r'\b(a|an|the)\b', ' ', text)

        def white_space_fix(text):
            return ' '.join(text.split())

        def remove_punc(text):
            exclude = set(string.punctuation)
            return ''.join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    @staticmethod
    def compute_f1_precision_recall(prediction, ground_truth):
        pred_tokens = Evaluator.normalize_answer(prediction).split()
        truth_tokens = Evaluator.normalize_answer(ground_truth).split()

        if len(pred_tokens) == 0 or len(truth_tokens) == 0:
            return 0.0, 0.0, 0.0

        common_tokens = Counter(pred_tokens) & Counter(truth_tokens)
        num_same = sum(common_tokens.values())

        precision = 1.0 * num_same / len(pred_tokens)
        recall = 1.0 * num_same / len(truth_tokens)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = (2 * precision * recall) / (precision + recall)

        return f1, precision, recall

    @staticmethod
    def compute_exact_match(prediction, ground_truth):
        return int(Evaluator.normalize_answer(prediction) == Evaluator.normalize_answer(ground_truth))


# =====================
# 本地句向量封装
# =====================
class LocalSentenceEmbedding:
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        if model_path:
            local_model_path = model_path
        else:
            local_model_path = LOCAL_EMB_MODEL
        self.device = device
        self.model = SentenceTransformer(local_model_path, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Init model: {local_model_path} on {device}")

    async def __call__(self, texts: List[str]):
        return await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

    def encode_sync(self, texts: List[str], batch_size: int = EMB_BATCH):
        embs = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            # 必须 normalize 才能直接用 dot product 近似 cosine similarity
            be = self.model.encode(batch_texts, convert_to_numpy=True, normalize_embeddings=True)
            embs.append(be)
        if embs:
            return np.vstack(embs)
        return np.zeros((0, self.dim), dtype=np.float32)


# =====================
# LightRAG 初始化
# =====================
async def initialize_rag_for_query():
    embedder_for_rag = LocalSentenceEmbedding(model_path=LOCAL_EMB_MODEL, device=EMB_DEVICE)
    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="qwen2.5:14b",
        llm_model_kwargs={
            "host": "http://localhost:11435",
            "options": {"num_gpu": 40, "num_ctx": 32768, "num_predict": 512, "temperature": 0, "seed": 42},
            "timeout": 300,
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=embedder_for_rag.dim,
            max_token_size=8192,
            func=embedder_for_rag,
        ),
    )
    # 只需要加载 Storage 用于查询
    await rag.initialize_storages()
    return rag


# =====================
# 数据加载与映射构建
# =====================
def load_chunks_map(chunks_json_path: str) -> Dict[str, Dict]:
    """加载原始 chunks, 返回 dict: {chunk_id: chunk_data}"""
    if not os.path.exists(chunks_json_path):
        print(f"[WARN] chunks json not found: {chunks_json_path}")
        return {}
    with open(chunks_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    mapping = {}
    # 处理 data 可能是 list 或 dict 的情况
    iterable = data if isinstance(data, list) else data.values()
    
    for obj in iterable:
        # 兼容不同的 id 字段名
        cid = obj.get("chunk_id") or obj.get("_id")
        if cid:
            mapping[str(cid)] = obj
    return mapping

def load_rechunks_and_build_index(rechunks_path: str):
    """
    加载 Rechunks 并构建 'Chunk -> Rechunk' 的倒排索引
    Returns:
        rechunks_map: {rechunk_id: rechunk_data}
        chunk_to_rechunk_index: {source_chunk_id: rechunk_id}
    """
    if not os.path.exists(rechunks_path):
        return {}, {}
    
    rechunks_map = {}
    chunk_to_rechunk_index = {}
    
    with open(rechunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                obj = json.loads(line)
                rid = obj.get("rechunk_id")
                rechunks_map[rid] = obj
                
                # 核心：建立倒排索引
                source_ids = obj.get("source_chunk_ids", [])
                for sid in source_ids:
                    chunk_to_rechunk_index[sid] = rid
            except:
                pass
                
    return rechunks_map, chunk_to_rechunk_index


# =====================
# 向量检索工具
# =====================
def topk_similarities(query_emb: np.ndarray, corpus_embs: np.ndarray, topk: int = 5):
    if corpus_embs is None or corpus_embs.size == 0:
        return [], []
    # 确保维度匹配
    if query_emb.ndim == 1:
        q = query_emb.reshape(1, -1)
    else:
        q = query_emb
        
    # Dot product (normalized) = Cosine Similarity
    sims = np.dot(corpus_embs, q.T).flatten()
    # 降序排列
    idx = np.argsort(-sims)[:topk]
    return idx.tolist(), sims[idx].tolist()


# =====================
# 主逻辑
# =====================
async def main():
    if not os.path.exists(QA_FILE_PATH):
        print(f"Error: QA file not found at {QA_FILE_PATH}")
        return

    # 1. 准备数据
    print(">>> Loading Data...")
    # chunks_json_path = os.path.join(WORKING_DIR, "kv_store_text_chunks.json")
    rechunks_jsonl_path = os.path.join(WORKING_DIR, "rechunks_optimized.jsonl") # 确保文件名对

    # 加载原始 Chunks (用于向量检索)
    # chunks_map = load_chunks_map(chunks_json_path)
    # chunk_ids_list = list(chunks_map.keys())
    # chunk_texts_list = [chunks_map[cid].get("content", "") for cid in chunk_ids_list]
    
    # 加载 Rechunks 并建立映射 (用于回溯)
    rechunks_map, chunk_to_rechunk_index = load_rechunks_and_build_index(rechunks_jsonl_path)
    print(f"Loaded {len(rechunks_map)} rechunks and built traceback index.")
    # print(f"Loaded {len(chunks_map)} chunks and {len(rechunks_map)} rechunks.")
    # print(f"Mapped {len(chunk_to_rechunk_index)} chunks to their parent rechunks.")

    # 2. 准备 Embedding (针对原始 Chunks)
    # embedder = LocalSentenceEmbedding(model_path=LOCAL_EMB_MODEL, device=EMB_DEVICE)
    
    # chunk_embs = np.zeros((0, embedder.dim), dtype=np.float32)
    
    # if AUGMENT_WITH_RECHUNKS and chunk_texts_list:
    #     print(">>> Encoding chunks for traceback retrieval (this may take a moment)...")
    #     # 这里对所有原始 Chunk 进行编码，建立向量库
    #     chunk_embs = embedder.encode_sync(chunk_texts_list, batch_size=EMB_BATCH)
    #     # 归一化以直接使用点积
    #     norms = np.linalg.norm(chunk_embs, axis=1, keepdims=True) + 1e-12
    #     chunk_embs = chunk_embs / norms
    #     print(">>> Chunk encoding complete.")

    # 3. 初始化 RAG
    print(">>> Initializing LightRAG...")
    rag = await initialize_rag_for_query()

    # 4. 加载 QA
    with open(QA_FILE_PATH, "r", encoding="utf-8") as f:
        qa_dataset = json.load(f)

    # 结果容器
    results = {mode: {"f1": [], "precision": [], "recall": [], "em": [], "details": []} for mode in MODES}

    # =====================
    # 评估循环
    # =====================
    for mode in MODES:
        print(f"\n================ Evaluating Mode: {mode} ================")
        
        for i, item in enumerate(qa_dataset):
            question = item["question"]
            ground_truth = item["answer"]
            
            print(f"[{i+1}/{len(qa_dataset)}] Q: {question}")

            try:
                final_prompt = question
                traceback_info = {}

                # ---------------------------------------------------------
                # 🚀 核心步骤：回溯增强 (Traceback Enhancement)
                # ---------------------------------------------------------
                # if AUGMENT_WITH_RECHUNKS and chunk_embs.size > 0:
                #     # A. 编码 Query
                #     q_emb = embedder.encode_sync([question], batch_size=1)[0]
                #     q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-12)

                #     # B. 检索原始 Chunks (Fine-grained Retrieval)
                #     # 找到最相似的 N 个碎片
                #     idxs, scores = topk_similarities(q_emb, chunk_embs, topk=TRACE_CHUNK_TOPK)
                    
                #     retrieved_chunk_ids = [chunk_ids_list[idx] for idx in idxs]
                    
                #     # C. 回溯 (Traceback) -> 找到 Rechunk
                #     # 统计这些碎片分别属于哪个 Rechunk (Voting 机制)
                #     rechunk_votes = Counter()
                #     for cid in retrieved_chunk_ids:
                #         if cid in chunk_to_rechunk_index:
                #             parent_rechunk_id = chunk_to_rechunk_index[cid]
                #             rechunk_votes[parent_rechunk_id] += 1
                if AUGMENT_WITH_RECHUNKS:
                    # A. 检索原始 Chunks (直接复用 LightRAG 的向量库查询)
                    # 此处内部会自动处理 embedding，无需手动操作
                    retrieved_results = await rag.chunks_vdb.query(
                        question, 
                        top_k=TRACE_CHUNK_TOPK
                    )
                    
                    # B. 提取 ID 并回溯
                    # 向量库返回的 result['id'] 是我们在插入时分配给 chunk 的标识
                    rechunk_votes = Counter()
                    retrieved_chunk_ids = []
                    
                    for res in retrieved_results:
                        cid = str(res["id"]) # 确保 ID 为字符串格式
                        retrieved_chunk_ids.append(cid)
                        if cid in chunk_to_rechunk_index:
                            parent_rechunk_id = chunk_to_rechunk_index[cid]
                            rechunk_votes[parent_rechunk_id] += 1
                    
                    # 选出票数最高的 Rechunks
                    top_rechunk_ids = [rid for rid, _ in rechunk_votes.most_common(TRACE_RECHUNK_TOPK)]
                    
                    # D. 构建增强上下文
                    context_blocks = []
                    for rid in top_rechunk_ids:
                        if rid in rechunks_map:
                            r_content = rechunks_map[rid].get("content", "")
                            comm_id = rechunks_map[rid].get("community", "N/A")
                            context_blocks.append(f"--- Context (Community {comm_id}) ---\n{r_content}")
                    
                    enhanced_context = "\n\n".join(context_blocks)
                    
                    # 截断防止爆显存/Context Window
                    # if len(enhanced_context) > MAX_AUG_CHAR_LENGTH:
                    #     enhanced_context = enhanced_context[:MAX_AUG_CHAR_LENGTH] + "...(truncated)"

                    if enhanced_context:
                        # E. 注入 Prompt
                        # 我们告诉 LLM：这些是根据线索回溯到的完整背景信息，请结合它们回答
                        lightrag_context = await rag.aquery(
                            question, 
                            param=QueryParam(
                                mode=mode, 
                                top_k=TOP_K, 
                                chunk_top_k=CHUNK_TOP_K,
                                only_need_context=True,  # 核心：只让它去拿它那部分的 Context
                                enable_rerank=False
                            )
                        )
                        final_prompt = (
                            f"Question: {question}\n\n"
                            f"### Context from LightRAG ({mode} mode):\n{lightrag_context}\n\n"
                            f"### Reinforced Context (from Rechunk Traceback):\n{enhanced_context}\n\n"
                            "### Instruction:\n"
                            "Answer the question based on the provided context.Follow these strict rules: \n"
                            "1. Output ONLY the answer string (Entity, Date, Location, or Name)."
                            "2. For comparison questions asking if two things are the same, output strictly yes or no."
                            "3. Do NOT output full sentences."
                            "4. Do NOT repeat the question."
                        )
                        # final_prompt = (
                        #     f"{question}\n\n"
                        #     "### Reinforced Context (from Rechunk Traceback):\n"
                        #     f"{enhanced_context}\n\n"
                        #     "### Instruction:\n"
                        #     "Answer the question . Follow these strict rules:"
                        #     "1. Output ONLY the answer string (Entity, Date, Location, or Name)."
                        #     "2. For comparison questions asking if two things are the same, output strictly yes or no."
                        #     "3. Do NOT output full sentences."
                        #     "4. Do NOT repeat the question."
                        # )
                        traceback_info = {
                            "retrieved_chunks": retrieved_chunk_ids,
                            "traced_rechunks": top_rechunk_ids,
                            # "final_prompt": "",  # 先初始化
                            # "prompt_full_length": 0
                        }
                        print(f"   -> [Traceback] Mapped {len(retrieved_chunk_ids)} chunks to {len(top_rechunk_ids)} rechunks.")
                
                # 若未开启增强，使用标准 Prompt 格式
                if not AUGMENT_WITH_RECHUNKS:
                    lightrag_context = await rag.aquery(
                            question, 
                            param=QueryParam(
                                mode=mode, 
                                top_k=TOP_K, 
                                chunk_top_k=CHUNK_TOP_K,
                                only_need_context=True,  # 核心：只让它去拿它那部分的 Context
                                enable_rerank=False
                            )
                        )
                    final_prompt = (
                            f"Question: {question}\n\n"
                            f"### Context from LightRAG ({mode} mode):\n{lightrag_context}\n\n"
                            "### Instruction:\n"
                            "Answer the question based on the provided context.Follow these strict rules: \n"
                            "1. Output ONLY the answer string (Entity, Date, Location, or Name)."
                            "2. For comparison questions asking if two things are the same, output strictly yes or no."
                            "3. Do NOT output full sentences."
                            "4. Do NOT repeat the question."
                    )
                    # final_prompt = (
                    #     f"{question}\n\n"
                    #     "Answer the question based on the retrieved context. Follow these strict rules:"
                    #     "1. Output ONLY the answer string (Entity, Date, Location, or Name)."
                    #     "2. For comparison questions asking if two things are the same, output strictly yes or no."
                    #     "3. Do NOT output full sentences."
                    #     "4. Do NOT repeat the question."
                    # )

                # prompt_response = await rag.aquery(
                #     final_prompt,
                #     param=QueryParam(
                #         mode=mode,
                #         top_k=TOP_K,
                #         chunk_top_k=CHUNK_TOP_K,
                #         enable_rerank=False,
                #         # only_need_prompt=True  # 关键参数：仅返回Prompt
                #     )
                # )
                # print(prompt_response)  # Debug: 查看最终传给 LLM 的 Prompt
                # traceback_info["prompt_full_length"] = len(prompt_response)
                # print(f"   -> [Prompt] 完整Prompt长度：{len(prompt_response)}")

                # ---------------------------------------------------------
                # 调用 LightRAG 生成
                # ---------------------------------------------------------
                # 注意：这里 mode 依然生效。
                # 如果是 'naive'，LightRAG 会自己再去检索一次 chunks。
                # 如果是 'global'，LightRAG 会去查 communities。
                # 但无论哪种模式，它们现在都看到了我们注入的 Rechunk 增强信息（在 prompt 里）。
                response = await rag.llm_model_func(final_prompt)
                # response = await rag.aquery(final_prompt, param=QueryParam(mode=mode, top_k=TOP_K, chunk_top_k=CHUNK_TOP_K, enable_rerank=False))

                # ---------------------------------------------------------
                # 计算指标
                # ---------------------------------------------------------
                f1, p, r = Evaluator.compute_f1_precision_recall(response, ground_truth)
                em_score = Evaluator.compute_exact_match(response, ground_truth)
                
                results[mode]["f1"].append(f1)
                results[mode]["precision"].append(p)
                results[mode]["recall"].append(r)
                results[mode]["em"].append(em_score)

                # 记录详情
                detail_obj = {
                    "question": question,
                    "ground_truth": ground_truth,
                    "prediction": response,
                    "metrics": {"f1": f1, "p": p, "r": r, "em": em_score},
                    "mode": mode,
                    "traceback_debug": traceback_info
                }
                results[mode]["details"].append(detail_obj)

                print(f"   -> GT: {ground_truth}")
                print(f"   -> Pred: {response[:100]}...")
                print(f"   -> EM: {em_score} | F1: {f1:.4f}")

            except Exception as e:
                print(f"Error processing query {i}: {e}")
                # logging.exception(e) # Uncomment for deep debug

    # =====================
    # 汇总输出
    # =====================
    print("\n\n================ FINAL RESULTS ================")
    summary = {}
    print(f"{'Mode':<10} | {'F1':<8} | {'Precision':<10} | {'Recall':<8} | {'EM':<8}")
    print("-" * 65)

    for mode in MODES:
        avg_f1 = float(np.mean(results[mode]["f1"])) if results[mode]["f1"] else 0.0
        avg_p = float(np.mean(results[mode]["precision"])) if results[mode]["precision"] else 0.0
        avg_r = float(np.mean(results[mode]["recall"])) if results[mode]["recall"] else 0.0
        avg_em = float(np.mean(results[mode]["em"])) if results[mode]["em"] else 0.0
        
        summary[mode] = {
            "avg_f1": avg_f1,
            "avg_precision": avg_p,
            "avg_recall": avg_r,
            "avg_em": avg_em
        }
        print(f"{mode:<10} | {avg_f1:<8.4f} | {avg_p:<10.4f} | {avg_r:<8.4f} | {avg_em:<8.4f}")

    # 保存文件
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "config": {"augment": AUGMENT_WITH_RECHUNKS}, "details": results}, f, ensure_ascii=False, indent=2)

    print(f"\nDetailed results saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    asyncio.run(main())