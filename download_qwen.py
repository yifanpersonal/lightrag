import os
from huggingface_hub import snapshot_download

# 模型名称
model_id = "Qwen/Qwen2.5-7B-Instruct"
# 本地保存路径（和你原命令一致）
local_dir = "/home/asy/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct"
# 确保目录存在
os.makedirs(local_dir, exist_ok=True)

# 执行下载（断点续传、不使用符号链接）
print(f"开始下载模型 {model_id} 到 {local_dir}...")
snapshot_download(
    repo_id=model_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True,  # 断点续传
    ignore_patterns=["*.msgpack", "*.h5"]  # 可选：忽略无关文件，加速下载
)
print("下载完成！")