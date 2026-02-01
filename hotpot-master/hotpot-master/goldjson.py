import json

SRC = "./hotpot_data/hotpot_train_v1.1.json"   # 原始 HotpotQA
DST = "./hotpot/hotpot50_questions.json"
N = 50

with open(SRC, "r", encoding="utf-8") as f:
    data = json.load(f)

out = []
for i, item in enumerate(data[:N]):
    out.append({
        "id": str(i),
        "question": item["question"],
        # HotpotQA 官方是单答案字符串，这里统一成 list
        "answers": [item["answer"]] if isinstance(item["answer"], str) else item["answer"],
        "supporting_facts": item.get("supporting_facts", [])
    })

with open(DST, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(f"Saved {len(out)} questions to {DST}")
