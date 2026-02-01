import json
from pprint import pprint  # 用于格式化输出JSON，避免杂乱

# 配置参数
DATA_FILE_PATH = "hotpot_train_v1.1.json"  # 替换为你的数据集实际路径
SHOW_NUM = 3  # 要查看的前N项，可按需修改（比如改5、10）

# 读取并解析JSON数据集
try:
    with open(DATA_FILE_PATH, "r", encoding="utf-8") as f:
        # HotpotQA数据集是JSON数组格式，直接加载为列表
        data = json.load(f)
    
    # 输出数据集基本信息
    print(f"数据集总条数：{len(data)}")
    print(f"\n========== 前 {SHOW_NUM} 条数据结构 ==========\n")
    
    # 输出前N条数据（格式化）
    for i in range(SHOW_NUM):
        print(f"【第 {i+1} 条数据】")
        pprint(data[i])
        print("\n" + "-"*80 + "\n")  # 分隔线，方便区分不同条目

except FileNotFoundError:
    print(f"错误：未找到文件 {DATA_FILE_PATH}，请检查路径是否正确！")
except json.JSONDecodeError:
    print("错误：文件不是合法的JSON格式，请检查数据集文件是否完整！")
except Exception as e:
    print(f"其他错误：{e}")