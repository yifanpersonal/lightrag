#!/bin/bash

# 设置数据存放目录
DATA_DIR="./hotpot_data"
mkdir -p $DATA_DIR
cd $DATA_DIR

echo "--- 开始下载 HotpotQA 数据集 ---"

# 下载核心数据文件 (使用 -c 支持断点续传)
wget -c http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
wget -c http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_fullwiki_v1.json
# wget -c http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json # 视需求下载

echo "--- 数据下载完成，目录: $DATA_DIR ---"
echo "--- 提示：对于 LightRAG 实验，无需下载 GloVe 和 Spacy 模型 ---"