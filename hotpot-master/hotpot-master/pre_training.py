# import json
# import re
# import os

# def clean_text(text):
#     # 去除多余空格和换行符
#     text = re.sub(r'\s+', ' ', text)
#     return text.strip()

# def process_hotpot(input_path, corpus_path, qa_path, context_meta_path, num_samples=50):
#     print(f"正在读取 {input_path}...")
#     if not os.path.exists(input_path):
#         print(f"错误：找不到输入文件 {input_path}")
#         return

#     with open(input_path, 'r', encoding='utf-8') as f:
#         data = json.load(f)
    
#     subset = data[:num_samples]
#     corpus_list = []
#     qa_pairs = []
#     context_metadata = {} # 新增：用于保存每个问题的完整上下文句子

#     for idx, item in enumerate(subset):
#         # 1. 提取并清洗上下文，用于构建 KG
#         item_context_dict = {} # 临时存：{title: [sent0, sent1, ...]}
#         full_text_for_rag = ""
        
#         for title, sentences in item['context']:
#             # 存储原始句子列表，供句子级评估使用
#             item_context_dict[title] = [clean_text(s) for s in sentences]
            
#             # 拼接成 RAG 插入用的文本
#             clean_sentences_str = "".join(sentences)
#             full_text_for_rag += f"Wikipedia Title: {title}\nContent: {clean_text(clean_sentences_str)}\n\n"
        
#         corpus_list.append(full_text_for_rag)
        
#         # 将该条目的完整上下文存入元数据文件
#         context_metadata[idx] = item_context_dict

#         # 2. 提取支撑事实的具体文本 (Gold Sentences)
#         supporting_facts = item.get('supporting_facts', [])
#         gold_sentences_text = []
#         standardized_sf = []

#         for sf in supporting_facts:
#             # 兼容不同版本的 HotpotQA 格式
#             if isinstance(sf, dict):
#                 title, sent_id = sf.get('title', ''), sf.get('sent_id', -1)
#             else:
#                 title, sent_id = sf[0], sf[1]
            
#             standardized_sf.append([title, sent_id])
            
#             # 关键步骤：根据索引提取具体的句子文本
#             if title in item_context_dict:
#                 try:
#                     actual_sent = item_context_dict[title][sent_id]
#                     gold_sentences_text.append(actual_sent)
#                 except IndexError:
#                     print(f"警告：ID {idx} 的索引 {sent_id} 超出范围")

#         # 3. 构造 QA 对，增加 gold_sentences 字段
#         qa_pairs.append({
#             "id": idx,
#             "question": item['question'],
#             "answer": item['answer'],
#             "type": item['type'],
#             "level": item['level'],
#             "supporting_facts": standardized_sf,
#             "gold_sentences": gold_sentences_text  # 直接把文本存进去，评估时最方便
#         })

#     # === 保存文件 ===
    
#     # 文件 1: 语料库
#     with open(corpus_path, 'w', encoding='utf-8') as f:
#         f.write("\n---DOC_BOUNDARY---\n".join(corpus_list))
    
#     # 文件 2: QA 测试集 (包含金标句子文本)
#     with open(qa_path, 'w', encoding='utf-8') as f:
#         json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
        
#     # 文件 3: 上下文元数据 (你要求的“另一个文件”)
#     with open(context_meta_path, 'w', encoding='utf-8') as f:
#         json.dump(context_metadata, f, ensure_ascii=False, indent=2)

#     print(f"预处理完成！")
#     print(f"1. 语料库 -> {corpus_path}")
#     print(f"2. QA测试集 (含Gold Sentences) -> {qa_path}")
#     print(f"3. 完整上下文元数据 -> {context_meta_path}")

# # 执行预处理
# process_hotpot(
#     input_path="./hotpot_data/hotpot_train_v1.1.json", 
#     corpus_path="./hotpot/hotpot_corpus100.txt", 
#     qa_path="./hotpot/hotpot_qa_pairs100.json",
#     context_meta_path="./hotpot/hotpot_context_metadata100.json", # 新增路径
#     num_samples=100
# )

import json
import re
import os

def clean_text(text):
    # 去除多余空格和换行符，确保文本整洁
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def process_hotpot_no_set(input_path, corpus_path, qa_path, context_meta_path, num_samples=100):
    print(f"正在读取 {input_path}...")
    if not os.path.exists(input_path):
        print(f"错误：找不到输入文件 {input_path}")
        return

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    subset = data[:num_samples]
    
    # 使用列表替代 set，以保持文档出现的原始先后顺序
    all_docs_list = [] 
    qa_pairs = []
    context_metadata = {}

    for idx, item in enumerate(subset):
        item_context_dict = {} 
        
        # 遍历该 QA 涉及的所有上下文文档
        for title, sentences in item['context']:
            clean_sentences = [clean_text(s) for s in sentences]
            item_context_dict[title] = clean_sentences
            
            # 纯文本模式：直接拼接所有句子
            # 不再添加 "Wikipedia Title:" 或 "Content:"
            full_doc_text = " ".join(clean_sentences)
            full_doc_text += "\n"  # 每个文档后添加换行符
            
            # 直接添加到列表中，不进行去重处理
            all_docs_list.append(full_doc_text)
        
        # 保存完整上下文元数据
        context_metadata[idx] = item_context_dict

        # 提取 Gold Sentences 逻辑
        supporting_facts = item.get('supporting_facts', [])
        gold_sentences_text = []
        standardized_sf = []

        for sf in supporting_facts:
            title, sent_id = sf[0], sf[1]
            standardized_sf.append([title, sent_id])
            
            if title in item_context_dict:
                try:
                    actual_sent = item_context_dict[title][sent_id]
                    gold_sentences_text.append(actual_sent)
                except IndexError:
                    pass

        # 构造 QA 对
        qa_pairs.append({
            "id": idx,
            "question": item['question'],
            "answer": item['answer'],
            "type": item['type'],
            "level": item['level'],
            "supporting_facts": standardized_sf,
            "gold_sentences": gold_sentences_text
        })

    # === 保存文件 ===
    
    # 1. 语料库：每行一个文档内容，纯净无标记
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for doc in all_docs_list:
            if doc.strip(): # 确保不写入空行
                f.write(doc + "\n")
    
    # 2. QA 测试集
    with open(qa_path, 'w', encoding='utf-8') as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
        
    # 3. 上下文元数据
    with open(context_meta_path, 'w', encoding='utf-8') as f:
        json.dump(context_metadata, f, ensure_ascii=False, indent=2)

    print(f"预处理完成！")
    print(f"总计处理问题数: {len(qa_pairs)}")
    print(f"写入语料库文档数: {len(all_docs_list)}")
    print(f"1. 语料库 -> {corpus_path}")
    print(f"2. QA测试集 -> {qa_path}")
    print(f"3. 上下文元数据 -> {context_meta_path}")

# 执行预处理
process_hotpot_no_set(
    input_path="./hotpot_data/hotpot_dev_distractor_v1.json", 
    corpus_path="./hotpot/hotpot_corpus1000_dev.txt", 
    qa_path="./hotpot/hotpot_qa_pairs1000_dev.json",
    context_meta_path="./hotpot/hotpot_context_metadata_dev.json",
    num_samples=1000
)