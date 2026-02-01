import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import logging
import re
from lightrag.utils import Tokenizer

# 配置日志
logger = logging.getLogger("lightrag.clustering")

class GlobalSemanticChunker:
    def __init__(self, embedding_model_name="/home/asy/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf", 
                 similarity_threshold=0.6, 
                 min_chunk_size=100, 
                 device="cuda:0"):
        """
        Args:
            embedding_model_name: 用于计算语义相似度的模型
            similarity_threshold: 聚类的距离阈值 (1 - cosine_similarity)。越小越严格。
            min_chunk_size: 最小字符数 (在该版本中不再用于合并，仅做保留)
            device: 运行设备
        """
        self.device = device
        self.model = SentenceTransformer(embedding_model_name, device=device)
        self.threshold = 1 - similarity_threshold  # sklearn 使用的是距离，不是相似度
        self.min_chunk_size = min_chunk_size

    def _split_sentences(self, text):
        """简单的按句子分割"""
        if not text:
            return []
        try:
            sentences = re.split(r'(?<=[.!?])\s+', text)
            return [s.strip() for s in sentences if s.strip()]
        except TypeError:
            logger.error(f"Failed to split text of type {type(text)}")
            return []

    def dynamic_chunking(self, text_content: str, tokenizer=None):
        """
        简化版 dynamic_chunking：
        - 计算句子 embeddings
        - 仅执行 Agglomerative clustering
        - 直接按聚类结果输出 chunk，不进行合并
        """

        # 前置校验
        if text_content is None:
            return []
        if not isinstance(text_content, str):
            try:
                text_content = str(text_content)
            except Exception:
                logger.warning(f"Could not convert content of type {type(text_content)} to string.")
                return []
        if not text_content.strip():
            return []

        # 1) 拆句
        sentences = self._split_sentences(text_content)
        if not sentences or len(sentences) <= 1:
            return [{"content": text_content, "chunk_order_index": 0, "tokens": self._get_token_len(text_content, tokenizer)}]

        total_sentences = len(sentences)
        logger.info(f"Processing {total_sentences} sentences for GLOBAL clustering...")

        # 2) Embedding
        logger.info("Step 1/3: Encoding sentences to embeddings...")
        embeddings = self.model.encode(
            sentences,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # 3) 聚类
        logger.info("Step 2/3: Running global hierarchical clustering...")
        cluster_model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.threshold,
            metric='cosine',
            linkage='average'
        )
        labels = cluster_model.fit_predict(embeddings)

        # 4) 整理聚类结果
        label_to_indices = {}
        for idx, lab in enumerate(labels):
            label_to_indices.setdefault(lab, []).append(idx)

        # 5) 构造按原文顺序的 chunks
        clusters_in_order = sorted(label_to_indices.items(), key=lambda kv: min(kv[1]))
        chunks = []
        
        for chunk_idx, (lab, idxs) in enumerate(clusters_in_order):
            idxs_sorted = sorted(idxs)
            chunk_sentences = [sentences[i] for i in idxs_sorted]
            chunk_text = " ".join(chunk_sentences).strip()
            
            # 使用 tokenizer 计算准确的 token 数
            token_count = self._get_token_len(chunk_text, tokenizer)

            chunks.append({
                "content": chunk_text,
                "tokens": token_count,
                "chunk_order_index": chunk_idx
            })

        if not chunks:
            chunks = [{"content": text_content, "chunk_order_index": 0, "tokens": self._get_token_len(text_content, tokenizer)}]

        logger.info(f"✅ Generated {len(chunks)} GLOBAL semantic chunks (no merging).")
        return chunks

    def _get_token_len(self, text, tokenizer):
        """辅助函数：计算 token 数量"""
        if tokenizer:
            try:
                return len(tokenizer.encode(text))
            except Exception:
                return len(text) // 3
        return len(text) // 3

# 单例工厂函数
_chunker_instance = None

def get_semantic_chunking_func(device="cuda:3"):
    global _chunker_instance
    if _chunker_instance is None:
        _chunker_instance = GlobalSemanticChunker(device=device)
    
    # 适配 LightRAG 的 chunk_func 签名
    def chunking_func(tokenizer: Tokenizer, content: str, *args,**kwargs):
        return _chunker_instance.dynamic_chunking(content, tokenizer)
        
    return chunking_func