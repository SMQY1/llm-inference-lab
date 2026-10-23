"""画顺序偏差的柱状图"""
import os
import json
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(BASE, "..", "results")
PLOTS = os.path.join(RESULTS, "plots")
os.makedirs(PLOTS, exist_ok=True)


def load(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as f:
        return json.load(f)


def plot_order_bias():
    """顺序偏差：3 配置 × 3 轮"""
    configs = ["0.7", "0.8", "0.9"]
    data = {c: [] for c in configs}

    for c in configs:
        for r in [1, 2, 3]:
            d = load(f"e_order_{c}_round{r}.json")
            tps = d["results"][-1]["throughput"]
            data[c].append(tps)

    import statistics
    means = [statistics.mean(data[c]) for c in configs]
    stds = [statistics.stdev(data[c]) for c in configs]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = range(len(configs))
    ax.bar(x, means, yerr=stds, capsize=8,
           color=["tab:blue", "tab:orange", "tab:green"],
           edgecolor="black", linewidth=1.5)

    # 标注数值
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + 0.5, f"{m:.2f}±{s:.2f}", ha="center", fontsize=11)

    # 画三个点（每轮数据）
    for i, c in enumerate(configs):
        ax.scatter([i] * 3, data[c], color="red", s=60, zorder=5,
                   marker="D", alpha=0.7, label="每轮数据" if i == 0 else None)

    ax.set_xticks(list(x))
    ax.set_xticklabels(configs)
    ax.set_xlabel("gpu_memory_utilization")
    ax.set_ylabel("并发 16 吞吐 (req/s)")
    ax.set_title("顺序偏差：3 配置 × 3 轮（随机顺序）")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "order_bias.png"), dpi=150)
    plt.close()
    print("saved: order_bias.png")


def plot_quality():
    """质量评测：AWQ vs FP16 判定统计"""
    with open(os.path.join(RESULTS, "e_quality_summary.json"), encoding="utf-8") as f:
        summary = json.load(f)

    labels = ["完全一致", "语义相同", "有偏差"]
    values = [summary["identical"], summary["similar"], summary["different"]]
    colors = ["tab:green", "tab:blue", "tab:red"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="black")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
                f"{v}", ha="center", fontsize=12)

    ax.set_ylabel("Prompt 数量")
    ax.set_title(f"AWQ vs FP16 质量评测（一致率 {summary['consistency_rate']*100:.0f}%）")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "quality_eval.png"), dpi=150)
    plt.close()
    print("saved: quality_eval.png")


def plot_long_context():
    """长上下文：prompt 长度 vs 延迟"""
    with open(os.path.join(RESULTS, "e_long_context.json"), encoding="utf-8") as f:
        data = json.load(f)

    tokens = [r["actual_prompt_tokens"] for r in data["results"]]
    latencies = [r["latency"] for r in data["results"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tokens, latencies, marker="o", linewidth=2, markersize=10,
            color="tab:purple")
    for t, l in zip(tokens, latencies):
        ax.text(t, l + 0.01, f"{l:.2f}s", ha="center", fontsize=10)

    ax.set_xlabel("Prompt 长度 (tokens)")
    ax.set_ylabel("端到端延迟 (s)")
    ax.set_title("长上下文：Prompt 长度 vs 延迟")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "long_context.png"), dpi=150)
    plt.close()
    print("saved: long_context.png")


if __name__ == "__main__":
    print("=" * 60)
    print("  画补充实验图表")
    print("=" * 60)
    plot_order_bias()
    plot_quality()
    plot_long_context()
    print(f"\n所有图表已保存到: {os.path.abspath(PLOTS)}")