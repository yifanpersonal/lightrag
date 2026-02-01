#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_rechunks_from_graph_optimized.py

优化版逻辑：
1. 图 -> Louvain 社区
2. 社区 -> 计算子图中心性 -> 提取 Top-K 高频/核心实体
3. 映射回原始文本 -> 句子级粒度扫描
4. 仅保留包含核心实体的句子片段 -> 生成高信噪比的 Rechunks
"""

import os
import json
import re
import math
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple

import networkx as nx
import community as community_louvain
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import difflib
import igraph as ig
import leidenalg

# ---------------------------
# 1. 基础配置与类定义 (保持不变)
# ---------------------------

class LocalSentenceEmbedding:
    def __init__(self, model_path: str):
        # 请根据你的实际路径修改
        local_model_path = "/home/asy/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
        device = "cuda:3" # 保持与你环境一致
        self.model = SentenceTransformer(local_model_path, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"Using device for embedding: {device}, dim={self.dim}")

    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        return self.model.encode(
            texts,
            convert_to_numpy=convert_to_numpy,
            normalize_embeddings=normalize_embeddings
        )

# 分词器
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    def tk_encode(s: str):
        return _ENC.encode(s)
except Exception:
    def tk_encode(s: str):
        return s.split()

# 路径配置
WORKING_DIR = "./dickens1000_rechunk_leiden"  # 请根据需要修改
GRAPH_PATH = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
CHUNKS_JSON = os.path.join(WORKING_DIR, "kv_store_text_chunks.json")
kv_path = os.path.join(WORKING_DIR, "kv_store_entity_chunks.json")
OUTPUT_RECHUNKS_JSONL = os.path.join(WORKING_DIR, "rechunks_optimized.jsonl") # 输出文件名变更以示区分
RECHUNK_EMB_NPY = os.path.join(WORKING_DIR, "rechunk_embeddings.npy")
RECHUNK_IDS_JSON = os.path.join(WORKING_DIR, "rechunk_ids.json")

# 优化参数
MAX_RECHUNK_TOKENS = 300
MIN_RECHUNK_TOKENS = 100
TOP_K_ENTITIES = 20  # 每个社区选出最重要的实体数量，用于从文本中捞句子

# ---------------------------
# 2. 辅助函数 (IO 与 句子分割)
# ---------------------------

def split_sentences(text: str) -> List[str]:
    """简单且高效的句子分割正则"""
    if not text:
        return []
    # 匹配 . ! ? 后跟空格或换行，作为切分点，保留标点
    return re.split(r'(?<=[.!?])\s+', text)

def load_chunks_map(chunks_json_path: str) -> Dict[str, Dict]:
    if not os.path.exists(chunks_json_path):
        return {}
    with open(chunks_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        mapping = {}
        for obj in data:
            cid = obj.get("chunk_id") or obj.get("id")
            if cid: mapping[cid] = obj
        return mapping
    return data if isinstance(data, dict) else {}

def load_kv_entity_chunks(path: str):
    if not os.path.exists(path): return {}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mapping = {}
    # 简单的兼容性处理
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, dict) and "chunk_ids" in v:
                mapping[str(k)] = set(str(x) for x in v["chunk_ids"])
    return mapping

def load_graph(graph_path: str) -> nx.Graph:
    return nx.read_graphml(graph_path)

# ---------------------------
# 3. 核心逻辑优化
# ---------------------------

def extract_entity_to_chunks_from_kv(G, kv_path, use_fuzzy=True):
    """(保持原有逻辑) 建立 实体节点 -> ChunkIDs 的映射"""
    kv_map = load_kv_entity_chunks(kv_path)
    kv_keys_lower = {k.lower(): k for k in kv_map.keys()}
    ent2chunks = {}
    
    print("[信息] 正在映射图节点到分块...")
    for n, d in tqdm(G.nodes(data=True)):
        # 尝试获取实体名
        cand_name = d.get("entity_id") or d.get("name") or str(n)
        cand_name = str(cand_name).strip()
        
        found_set = set()
        # 1. 精确匹配
        if cand_name.lower() in kv_keys_lower:
            real_key = kv_keys_lower[cand_name.lower()]
            found_set = kv_map.get(real_key, set())
        
        # 2. 属性回退
        if not found_set and "source_id" in d:
            raw = d["source_id"]
            if isinstance(raw, str):
                parts = raw.split("<SEP>")
                found_set.update(p.strip() for p in parts if p.strip())
        
        ent2chunks[str(n)] = found_set
    
    return ent2chunks

def compute_leiden_partition(G: nx.Graph) -> Dict[str, int]:
    """
    【修改】使用 Leiden 算法替代 Louvain
    Leiden 算法通常在 igraph 对象上运行速度最快且最稳定
    """
    print("[信息] 转换 NetworkX 图为 igraph 并执行 Leiden 社区发现...")
    
    # 1. 将 NetworkX 图转换为 igraph
    # 注意：确保图是无向的，Leiden 通常处理无向图的模块度
    Gu = G.to_undirected()
    
    # 创建节点映射表（NX 节点名 -> igraph 索引）
    nodes_list = list(Gu.nodes())
    node_index = {node: i for i, node in enumerate(nodes_list)}
    
    edges = [(node_index[u], node_index[v]) for u, v in Gu.edges()]
    g_ig = ig.Graph(len(nodes_list), edges)
    
    # 2. 执行 Leiden 算法
    # n_iterations=2 是一个平衡性能与质量的推荐值，可以增加到 10 以获取更好结果
    partition_ig = leidenalg.find_partition(
        g_ig, 
        leidenalg.ModularityVertexPartition,
        n_iterations=5,
        seed=42
    )
    
    # 3. 将结果映射回字典格式 {node_id: community_id}
    partition = {}
    for comm_id, nodes in enumerate(partition_ig):
        for n_idx in nodes:
            partition[str(nodes_list[n_idx])] = comm_id
            
    print(f"[完成] Leiden 算法发现 {len(partition_ig)} 个社区")
    return partition

def get_community_core_entities(G: nx.Graph, partition: Dict[str, int], top_k=10) -> Dict[int, List[str]]:
    """
    【优化】使用 PageRank 替代 Degree Centrality
    PageRank 考虑了连接的质量，能选出更具代表性的“话题中心”实体
    """
    comm_nodes = defaultdict(list)
    for node, comm_id in partition.items():
        comm_nodes[comm_id].append(node)
    
    comm_core_entities = {}
    print(f"[信息] 正在基于 PageRank 分析 {len(comm_nodes)} 个社区的核心实体...")
    
    for comm_id, nodes in comm_nodes.items():
        if not nodes: continue
        
        subgraph = G.subgraph(nodes)
        
        # 如果社区太小，PageRank 可能报错，此时回退到度中心性
        try:
            if len(nodes) > 1:
                centrality = nx.pagerank(subgraph, weight='weight' if 'weight' in G.edges[list(G.edges)[0]] else None)
            else:
                centrality = {nodes[0]: 1.0}
        except Exception:
            centrality = nx.degree_centrality(subgraph)
        
        sorted_nodes = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
        top_nodes = [n for n, score in sorted_nodes[:top_k]]
        
        clean_names = [G.nodes[n].get("name", str(n)) for n in top_nodes]
        comm_core_entities[comm_id] = clean_names
        
    return comm_core_entities

def sentence_contains_entity(sentence: str, entities: List[str]) -> bool:
    """检查句子是否包含任意一个核心实体"""
    # 简单优化：将句子转小写。
    # 为了速度，使用简单的字符串包含。如果要求高精度需用正则 r'\bword\b'
    s_lower = sentence.lower()
    for ent in entities:
        if ent.lower() in s_lower:
            return True
    return False

def build_refined_rechunks(partition: Dict[str, int], 
                          ent2chunks: Dict[str, Set[str]], 
                          chunks_map: Dict[str, Dict], 
                          G: nx.Graph,
                          max_tokens=MAX_RECHUNK_TOKENS, 
                          min_tokens=MIN_RECHUNK_TOKENS) -> List[Dict]:
    """
    【核心优化函数】
    基于核心实体，深入原始 Chunk 的句子层级进行抽取重组
    """
    
    # 1. 获取每个社区的核心实体
    comm_core_entities = get_community_core_entities(G, partition, top_k=TOP_K_ENTITIES)
    
    # 2. 建立 社区 -> 涉及的所有 Chunk ID 的映射
    comm2allchunks = defaultdict(set)
    for node, comm_id in partition.items():
        cids = ent2chunks.get(str(node), set())
        comm2allchunks[comm_id].update(cids)

    rechunks = []
    
    print("[信息] 开始句子级重组构建...")
    
    for comm_id, cids in tqdm(comm2allchunks.items(), desc="Processing Communities"):
        if not cids: continue
        
        # 获取当前社区的核心实体关键词
        core_entities = comm_core_entities.get(comm_id, [])
        if not core_entities: continue # 该社区没有有效实体，跳过
        
        # 准备数据：获取所有相关 Chunk 的内容
        # 按照文档和顺序排序，保证上下文流
        chunk_records = []
        for cid in cids:
            rec = chunks_map.get(cid)
            if rec: chunk_records.append(rec)
            
        # 排序 key: (doc_id, sentence_start_index)
        chunk_records.sort(key=lambda x: (x.get("doc_id", ""), x.get("chunk_order_index", 0)))
        
        # --- 句子级筛选与合并逻辑 ---
        valid_sentences_buffer = [] # 暂存选中的句子
        
        for rec in chunk_records:
            content = rec.get("content", "")
            sentences = split_sentences(content)
            
            for sentence in sentences:
                # 核心判断：句子是否包含社区的核心实体？
                if sentence_contains_entity(sentence, core_entities):
                    valid_sentences_buffer.append(sentence)
        
        # 如果 buffer 为空，说明没有句子命中了核心实体 (比较罕见，但可能发生)
        # 此时可以做一个 fallback：随机取 Top 1 实体的 Chunk，或者跳过
        if not valid_sentences_buffer:
            continue
            
        # --- 将选中的句子打包成 Rechunks ---
        # 简单的贪心打包：按顺序拼接，直到满 Max Tokens
        
        cur_tokens = 0
        cur_parts = []
        
        # 优化：为了避免碎片化，尽量将属于同一文档的句子拼在一起。
        # 这里简化处理：直接按 valid_sentences_buffer 顺序拼（因为前面已经按文档排过序了）
        
        for sent in valid_sentences_buffer:
            sent_len = len(tk_encode(sent))
            
            if cur_tokens + sent_len > max_tokens:
                # 当前包满了，保存
                if cur_tokens >= min_tokens:
                    rechunks.append({
                        "rechunk_id": f"rechunk_comm{comm_id}_{len(rechunks)}",
                        "content": " ".join(cur_parts), # 句子间用空格连接
                        "tokens": cur_tokens,
                        "community": int(comm_id),
                        "core_entities": core_entities, # 记录一下是由哪些实体触发的
                        "source_chunk_ids": list(cids)
                    })
                
                # 重置
                cur_tokens = sent_len
                cur_parts = [sent]
            else:
                cur_tokens += sent_len
                cur_parts.append(sent)
        
        # 处理最后一个包
        if cur_parts and cur_tokens >= min_tokens:
            rechunks.append({
                "rechunk_id": f"rechunk_comm{comm_id}_{len(rechunks)}",
                "content": " ".join(cur_parts),
                "tokens": cur_tokens,
                "community": int(comm_id),
                "core_entities": core_entities,
                "source_chunk_ids": list(cids)
            })

    print(f"[完成] 生成了 {len(rechunks)} 个精炼的 Rechunks")
    return rechunks

# ---------------------------
# 4. 计算向量 (保持不变)
# ---------------------------
def compute_and_save_embeddings(rechunks, save_npy, save_ids):
    encoder = LocalSentenceEmbedding(model_path="local")
    texts = [r["content"] for r in rechunks]
    
    if not texts:
        print("[警告] 没有内容需要编码")
        return
        
    print(f"[信息] 开始编码 {len(texts)} 个文本片段...")
    embs = encoder.encode(texts, convert_to_numpy=True)
    
    np.save(save_npy, embs)
    ids = [r["rechunk_id"] for r in rechunks]
    with open(save_ids, "w", encoding="utf-8") as f:
        json.dump(ids, f, indent=2)
    print(f"[信息] 向量已保存至 {save_npy}")

# ---------------------------
# 主流程
# ---------------------------
def main():
    # 1. 加载数据
    print(">>> 1. 加载图与元数据")
    G = load_graph(GRAPH_PATH)
    chunks_map = load_chunks_map(CHUNKS_JSON)
    ent2chunks = extract_entity_to_chunks_from_kv(G, kv_path)
    
    # 2. 社区发现
    print(">>> 2. 执行社区发现")
    partition = compute_leiden_partition(G)
    
    # 3. 核心优化步骤：基于实体频率/中心性的句子抽取
    print(">>> 3. 构建高信噪比 Rechunks")
    rechunks = build_refined_rechunks(partition, ent2chunks, chunks_map, G,
                                     max_tokens=MAX_RECHUNK_TOKENS,
                                     min_tokens=MIN_RECHUNK_TOKENS)
    
    # 4. 保存结果
    print(f">>> 4. 保存结果到 {OUTPUT_RECHUNKS_JSONL}")
    with open(OUTPUT_RECHUNKS_JSONL, "w", encoding="utf-8") as f:
        for r in rechunks:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            
    # 5. 计算向量
    if rechunks:
        print(">>> 5. 计算向量嵌入")
        compute_and_save_embeddings(rechunks, RECHUNK_EMB_NPY, RECHUNK_IDS_JSON)

if __name__ == "__main__":
    main()