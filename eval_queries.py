import asyncio
import json
import os

from lightrag import LightRAG
from lightrag.llm.ollama import ollama_model_complete
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer

WORKDIR = "./dickens50"
QUESTIONS = "./hotpot/hotpot50_questions.json"
OUT = "./results/preds.json"
# 默认为global查询模式
class LocalSentenceEmbedding:
    def __init__(self, model_path):
        self.model = SentenceTransformer(model_path, device="cuda:0")
        self.dim = self.model.get_sentence_embedding_dimension()

    async def __call__(self, texts):
        import asyncio
        return await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

async def main():
    embedder = LocalSentenceEmbedding("sentence-transformers/all-MiniLM-L6-v2")

    rag = LightRAG(
        working_dir=WORKDIR,
        llm_model_func=ollama_model_complete,
        llm_model_name="qwen2-7b",
        llm_model_kwargs={
            "host": "http://localhost:11434",
            "options": {"num_ctx": 32768},
            "timeout": 600,
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=embedder.dim,
            max_token_size=3000,
            func=embedder,
        ),
    )

    await rag.initialize_storages()

    with open(QUESTIONS, "r", encoding="utf-8") as f:
        qs = json.load(f)

    preds = {}

    for item in qs:
        qid = item["id"]
        question = item["question"]
        print(f"Q[{qid}]: {question}")

        # ⚠️ 关键：真正调用 RAG
        answer = await rag.aquery(question)

        preds[qid] = answer
        print("A:", answer)
        print("-" * 60)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)

    print("Saved predictions to", OUT)

if __name__ == "__main__":
    asyncio.run(main())
