import json
import re

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def process_hotpot(input_path, corpus_path, qa_path, num_samples=1000):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    subset = data[:num_samples]
    corpus = []
    qa_pairs = []

    for sample_idx, item in enumerate(subset):
        # QA
        qa_pairs.append({
            "id": sample_idx,
            "question": clean_text(item['question']),
            "answer": clean_text(item['answer']),
            "type": item['type'],
            "level": item['level']
        })

        # 每个 Wikipedia page 单独作为一个 document
        for title, sentences in item['context']:
            doc_text = " ".join([clean_text(s) for s in sentences])

            corpus.append({
                "doc_id": f"{sample_idx}_{title}",
                "sample_id": sample_idx,
                "title": title,
                "content": doc_text
            })

    # 保存 corpus（JSONL）
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for doc in corpus:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 保存 QA
    with open(qa_path, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"语料库文档数: {len(corpus)}")
    print(f"QA 数量: {len(qa_pairs)}")
    print("预处理完成")

process_hotpot(
    input_path="./hotpot_data/hotpot_train_v1.1.json",
    corpus_path="./hotpot/hotpot_corpus.jsonl",
    qa_path="./hotpot/hotpot_qa_pairs.json",
    num_samples=10
)
