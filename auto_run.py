import subprocess
import time
import os
import signal

# 你的启动命令
cmd = ["python", "lightrag_ollama.py"]
MAX_RETRIES = 50  # 针对 1000 条数据，设置较大的重试次数
RETRY_DELAY = 15  # 崩溃后等待时间

def kill_gpu_processes():
    """可选：强制清理可能残留的显存占用（仅限 Linux）"""
    print("[Auto-Monitor] 正在尝试清理潜在的僵尸进程...")
    try:
        # 清理可能卡住的本地模型进程，视你的环境而定
        os.system("pkill -f 'ollama serve'") 
        time.sleep(2)
        os.system("ollama serve &") # 重新拉起 Ollama 服务
        time.sleep(5)
    except Exception as e:
        print(f"[Auto-Monitor] 清理进程失败: {e}")

def run_rag():
    retry_count = 0
    start_time = time.time()
    
    while retry_count < MAX_RETRIES:
        print(f"\n{'='*50}")
        print(f"[Auto-Monitor] 启动尝试: {retry_count + 1}/{MAX_RETRIES}")
        print(f"[Auto-Monitor] 运行时间: {int(time.time() - start_time)}s")
        print(f"{'='*50}\n")
        
        try:
            # 使用 subprocess.run
            # 建议增加 stdout/stderr 记录，方便你开会回来后查看中间哪里卡住了
            result = subprocess.run(cmd, check=True)
            
            if result.returncode == 0:
                print("\n[Auto-Monitor] 🎉 任务全部顺利完成！")
                break
        except subprocess.CalledProcessError as e:
            retry_count += 1
            print(f"\n[Auto-Monitor] ❌ 检测到程序退出 (退出码: {e.returncode})")
            
            # 如果是特定错误（如找不到文件），不需要重试
            if e.returncode == 1: 
                print("[Auto-Monitor] 检测到逻辑错误，停止重试，请检查代码。")
                break
                
            print(f"[Auto-Monitor] 休息 {RETRY_DELAY} 秒后自动重启... (断点续传)")
            # kill_gpu_processes() # 如果频繁显存报错，取消此行注释
            time.sleep(RETRY_DELAY)
    else:
        print(f"[Auto-Monitor] 达到最大重试次数 {MAX_RETRIES}，程序终止。")

if __name__ == "__main__":
    run_rag()