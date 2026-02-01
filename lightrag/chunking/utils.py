import re
from typing import List
import os
import json

def split_into_sentences(text: str) -> List[str]:
    """
    Simple sentence splitter for Chinese / English mixed text.
    """
    # 中文 + 英文句号
    sentences = re.split(r'[。！？.!?]\s*', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences

def save_chunks_to_json(
    doc_id: str,
    config_name: str,
    chunks: List[dict[str, any]],
    output_dir: str = "chunking/output"
):
    """
    将分割后的文本块保存为 JSON，便于人工查看
    """
    os.makedirs(output_dir, exist_ok=True)

    data = {
        "doc_id": doc_id,
        "config": config_name,
        "num_chunks": len(chunks),
        "chunks": []
    }

    for c in chunks:
        data["chunks"].append({
            "chunk_id": c["chunk_order_index"],
            "tokens": c["tokens"],
            "content": c["content"],
            "preview": c["content"][:150].replace("\n", " ")
        })

    file_path = os.path.join(
        output_dir,
        f"{doc_id}_{config_name}.json"
    )

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"✓ Chunk 内容已保存: {file_path}")

