import json, os
p = "./dickens10_semantic/vdb_chunks.json"
if os.path.exists(p):
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    print("entries:", len(data))
    # inspect first item
    if len(data) > 0:
        k = list(data.keys())[0]
        print("sample key:", k)
        print("sample value keys:", data[k].keys())
else:
    print("no file:", p)
