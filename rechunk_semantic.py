import os
import json
import re
import logging
import networkx as nx
import community as community_louvain
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("RechunkOptimizer")

# ==========================================
# 辅助函数
# ==========================================

def split_sentences(text):
    """高效分句，保留标点"""
    if not text: return []
    # 匹配 . ! ? 后跟空格或换行
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip()) > 5]

def load_lightrag_storage(working_dir):
    """从 LightRAG 工作目录加载必要的数据"""
    graph_path = os.path.join(working_dir, "graph_chunk_entity_relation.graphml")
    docs_path = os.path.join(working_dir, "kv_store_full_docs.json")
    chunks_path = os.path.join(working_dir, "kv_store_text_chunks.json")

    if not all(os.path.exists(p) for p in [graph_path, docs_path, chunks_path]):
        raise FileNotFoundError(f"在 {working_dir} 中未找到完整的 LightRAG 存储文件，请确保已完成初始构建。")

    logger.info("正在加载图谱和分块数据...")
    G = nx.read_graphml(graph_path)
    
    with open(docs_path, "r", encoding="utf-8") as f:
        docs_data = json.load(f)
        
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks_data = json.load(f)
        
    return G, docs_data, chunks_data

# ==========================================
# 核心重组逻辑
# ==========================================

def run_rechunk_optimization(working_dir, output_file, top_k_entities=15, sim_threshold=0.3):
    """
    执行语义重组优化流程
    """
    G, docs_data, chunks_data = load_lightrag_storage(working_dir)

    # 1. 社区发现 (Louvain)
    logger.info("步骤 1: 执行 Louvain 社区发现...")
    G_undirected = G.to_undirected()
    partition = community_louvain.best_partition(G_undirected)
    
    comm_to_nodes = defaultdict(list)
    for node, comm_id in partition.items():
        # 仅处理实体节点，排除原始 chunk 节点（LightRAG 内部节点命名通常包含前缀）
        if "chunk" not in str(node):
            comm_to_nodes[comm_id].append(node)

    # 2. 建立 实体 -> 原始ChunkID 的映射 (从图属性提取)
    # LightRAG 在 graphml 中通过 source_id 存储关联
    ent2chunks = defaultdict(set)
    for n, d in G.nodes(data=True):
        if "source_id" in d:
            # source_id 可能是 "chunk_id1<SEP>chunk_id2"
            cids = d["source_id"].split("<SEP>")
            ent2chunks[str(n)].update([c.strip() for c in cids if c.strip()])

    # 3. 句子级提取准备
    doc_sentences = {} # doc_id -> list of sentences
    sentence_status = {} # sentence -> bool (是否已被重组使用)
    
    for doc_id, doc_info in docs_data.items():
        content = doc_info.get("content", "")
        sents = split_sentences(content)
        doc_sentences[doc_id] = sents
        for s in sents: sentence_status[s] = False

    optimized_rechunks = []
    
    # 4. 基于社区和中心性生成重组块
    logger.info(f"步骤 2: 正在根据 {len(comm_to_nodes)} 个社区构建语义分块...")
    for comm_id, nodes in tqdm(comm_to_nodes.items()):
        if not nodes: continue
        
        # 计算社区内 PageRank 找到核心实体
        subg = G_undirected.subgraph(nodes)
        if len(subg) > 1:
            centrality = nx.pagerank(subg)
            core_entities = sorted(centrality, key=centrality.get, reverse=True)[:top_k_entities]
        else:
            core_entities = nodes
            
        # 收集涉及的所有原始文档
        related_docs = set()
        for ent in nodes:
            for cid in ent2chunks.get(str(ent), []):
                if cid in chunks_data:
                    related_docs.add(chunks_data[cid].get("full_doc_id"))

        # 从相关文档中提取包含核心实体的句子
        cluster_sentences = []
        source_chunk_ids = set()
        
        for doc_id in related_docs:
            if doc_id not in doc_sentences: continue
            for sent in doc_sentences[doc_id]:
                # 如果句子包含任意一个核心实体
                if any(str(ent).lower() in sent.lower() for ent in core_entities):
                    cluster_sentences.append(sent)
                    sentence_status[sent] = True
                    # 尝试寻找该句子的来源 chunk_id (可选逻辑，为了 traceback)
                    # 这里简化为记录社区关联的所有 chunk
                    
        if cluster_sentences:
            content = " ".join(cluster_sentences)
            optimized_rechunks.append({
                "rechunk_id": f"optimized_comm_{comm_id}",
                "content": content,
                "community": comm_id,
                "core_entities": [str(e) for e in core_entities],
                "tokens": len(content.split()) # 估算
            })

    # 5. 孤儿句子归并 (TF-IDF 相似度)
    logger.info("步骤 3: 归并孤儿句子...")
    orphan_sents = [s for s, used in sentence_status.items() if not used]
    
    if orphan_sents and optimized_rechunks:
        rechunk_texts = [r["content"] for r in optimized_rechunks]
        vectorizer = TfidfVectorizer(stop_words='english')
        try:
            X_rechunks = vectorizer.fit_transform(rechunk_texts)
            
            for sent in tqdm(orphan_sents, desc="处理孤儿句子"):
                if len(sent) < 20: continue # 过滤太短的
                vec_sent = vectorizer.transform([sent])
                similarities = cosine_similarity(vec_sent, X_rechunks)
                best_match = similarities.argmax()
                
                if similarities[0, best_match] > sim_threshold:
                    optimized_rechunks[best_match]["content"] += " " + sent
        except Exception as e:
            logger.warning(f"TF-IDF 归并失败: {e}")

    # 6. 保存结果
    logger.info(f"保存 {len(optimized_rechunks)} 个语义重组块到 {output_file}")
    with open(output_file, "w", encoding="utf-8") as f:
        # 为了适配后续的 ainsert(list)，我们也可以直接保存为列表
        json.dump(optimized_rechunks, f, ensure_ascii=False, indent=2)
    
    return optimized_rechunks

if __name__ == "__main__":
    # 示例独立运行调试
    WORKING_DIR = "./dickens50_dev"
    OUTPUT = "./dickens50_dev/optimized_rechunks.json"
    run_rechunk_optimization(WORKING_DIR, OUTPUT)