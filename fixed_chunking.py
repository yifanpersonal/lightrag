import json
from lightrag.utils import TiktokenTokenizer
from lightrag.operate import chunking_by_token_size

tokenizer = TiktokenTokenizer()

INPUT_DOCS = "./hotpot/hotpot_corpus.jsonl"   # 你已有的文档
OUTPUT_CHUNKS = "./hotpot/hotpot_chunks_fixed.jsonl"

with open(INPUT_DOCS, "r", encoding="utf-8") as fin, \
     open(OUTPUT_CHUNKS, "w", encoding="utf-8") as fout:

    for line in fin:
        doc = json.loads(line)
        doc_id = doc["doc_id"]
        content = doc["content"]

        chunks = chunking_by_token_size(
            tokenizer=tokenizer,
            content=content,
            split_by_character=None,
            split_by_character_only=False,
            chunk_overlap_token_size=100,
            chunk_token_size=400,
        )

        for i, c in enumerate(chunks):
            record = {
                "chunk_id": f"{doc_id}_chunk_{i}",
                "doc_id": doc_id,
                "content": c["content"],
                "tokens": c["tokens"],
                "chunk_order_index": i,
                # fixed-size 暂时没有 sentence_range，可以后续补
                "sentence_range": None,
                "chunking_strategy": "fixed",
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"✓ Fixed chunks saved to {OUTPUT_CHUNKS}")
