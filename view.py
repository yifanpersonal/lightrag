import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

# =====================
# 配置与路径
# =====================
INPUT_FILE = "./results/evaluation_results100_rechunk.json"
OUTPUT_DIR = "./results/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置学术风格
plt.style.use('seaborn-v0_8-paper') # 或者使用 'seaborn-whitegrid'
plt.rcParams.update({
    "font.family": "serif",        # 论文常用衬线体
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300              # 确保高分辨率
})

def plot_evaluation_results():
    # 1. 加载数据
    if not os.path.exists(INPUT_FILE):
        print(f"错误: 找不到文件 {INPUT_FILE}")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    summary = data["summary"]
    
    # 2. 转换数据格式为 DataFrame
    plot_data = []
    # 映射键名到美观的展示名称
    metric_map = {
        "avg_f1": "F1 Score",
        "avg_precision": "Precision",
        "avg_recall": "Recall",
        "avg_em": "Exact Match"
    }
    
    for mode, metrics in summary.items():
        for key, value in metrics.items():
            plot_data.append({
                "Mode": mode.capitalize(),
                "Metric": metric_map[key],
                "Score": value
            })
    
    df = pd.DataFrame(plot_data)

    # 3. 创建图表
    plt.figure(figsize=(10, 6))
    
    # 使用深色调配色，适合学术打印
    palette = sns.color_palette("muted") 
    
    ax = sns.barplot(
        data=df, 
        x="Metric", 
        y="Score", 
        hue="Mode", 
        palette="viridis", # 层次感强的色系
        edgecolor=".2"
    )

    # 4. 细节美化
    plt.title("Performance Comparison of LightRAG Search Modes", pad=20)
    plt.ylabel("Average Score (0.0 - 1.0)")
    plt.xlabel("") # 指标已经很清晰，隐藏横轴总标签
    plt.ylim(0, 1.1) # 留出顶部空间显示数值标签
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 在柱状图上方添加数值标签
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.2f}', 
                        (p.get_x() + p.get_width() / 2., height), 
                        ha='center', va='center', 
                        xytext=(0, 9), 
                        textcoords='offset points',
                        fontsize=9)

    # 调整图例位置
    plt.legend(title="RAG Mode", bbox_to_anchor=(1.02, 1), loc='upper left')
    
    # 5. 保存图表
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "evaluation_results100_rechunk.png"), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, "evaluation_results100_rechunk.pdf")) # PDF是矢量图，无损
    
    print(f"图表已成功保存至 {OUTPUT_DIR}")
    plt.show()

if __name__ == "__main__":
    plot_evaluation_results()