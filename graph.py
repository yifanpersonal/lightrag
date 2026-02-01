import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

# =====================
# 配置与路径
# =====================
# 输入文件路径
BASELINE_FILE = "./results/evaluation_results1000_fixed.json"
OPTIMIZED_FILE = "./results/evaluation_results1000_rechunk_louvain.json"
OUTPUT_DIR = "./results/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置学术论文绘图风格
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.bbox": "tight"
})

def load_and_preprocess(file_path, method_name):
    """读取数据并转换为长格式 DataFrame"""
    if not os.path.exists(file_path):
        print(f"警告: 找不到文件 {file_path}")
        return pd.DataFrame()

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)["summary"]
    
    rows = []
    metric_map = {
        "avg_f1": "F1-score",
        "avg_em": "Exact Match",
        "avg_precision": "Precision",
        "avg_recall": "Recall"
    }
    
    for mode, metrics in data.items():
        for key, val in metrics.items():
            if key in metric_map:
                rows.append({
                    "Method": method_name,
                    "RAG Mode": mode.capitalize(),
                    "Metric": metric_map[key],
                    "Score": val
                })
    return pd.DataFrame(rows)

def plot_academic_comparison():
    # 1. 加载并合并数据
    df_base = load_and_preprocess(BASELINE_FILE, "Baseline (Fixed)")
    df_opt = load_and_preprocess(OPTIMIZED_FILE, "Optimized (Rechunk+Louvain)")
    
    if df_base.empty or df_opt.empty:
        return
    
    df_all = pd.concat([df_base, df_opt])

    # 2. 筛选核心指标：F1 和 EM (论文中最关键的两个)
    # 如果你想显示所有四个指标，可以注释掉下面这行
    df_plot = df_all[df_all["Metric"].isin(["F1-score", "Exact Match"])]

    # 3. 创建多子图布局 (左边 F1, 右边 EM)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    metrics = ["F1-score", "Exact Match"]
    colors = ["#95a5a6", "#2c3e50"] # 学术常用的深灰与深蓝配色

    for i, metric in enumerate(metrics):
        ax = axes[i]
        subset = df_plot[df_plot["Metric"] == metric]
        
        sns.barplot(
            data=subset,
            x="RAG Mode",
            y="Score",
            hue="Method",
            ax=ax,
            palette=colors,
            edgecolor="black",
            linewidth=0.8
        )
        
        # 添加数值标签
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(f'{height:.3f}', 
                            (p.get_x() + p.get_width() / 2., height), 
                            ha='center', va='center', 
                            xytext=(0, 8), 
                            textcoords='offset points',
                            fontsize=8, fontweight='bold')

        ax.set_title(f"Performance: {metric}", pad=15)
        ax.set_ylim(0, 0.85) # 根据你的数据上限调整
        ax.set_xlabel("")
        ax.set_ylabel("Score" if i == 0 else "")
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        
        # 移除子图内部图例，稍后统一放置
        ax.get_legend().remove()

    # 4. 统一设置图例
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), 
               ncol=2, frameon=False, fontsize=11)

    # 5. 保存结果
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "method_comparison_1000.png"), dpi=300)
    plt.savefig(os.path.join(OUTPUT_DIR, "method_comparison_1000.pdf")) # 投稿首选矢量图
    
    print(f"学术对比图已保存至: {OUTPUT_DIR}")
    plt.show()

if __name__ == "__main__":
    plot_academic_comparison()