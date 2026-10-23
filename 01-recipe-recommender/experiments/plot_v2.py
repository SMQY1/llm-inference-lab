"""画新增实验的图表（E1-rerun, TTFT, E5-rerun, E7）"""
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


# ============================================================
# TTFT
# ============================================================
def plot_ttft():
    data = load("e_ttft.json")
    results = data["results"]

    cs = [r["concurrency"] for r in results]
    ttft_avg = [r["ttft_avg"] for r in results]
    ttft_p95 = [r["ttft_p95"] for r in results]
    total_avg = [r["total_avg"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(cs, ttft_avg, marker="o", label="TTFT 平均", linewidth=2)
    ax.plot(cs, ttft_p95, marker="s", label="TTFT P95", linewidth=2, linestyle="--")
    ax.plot(cs, total_avg, marker="^", label="总延迟平均", linewidth=2, linestyle=":")
    ax.set_xlabel("并发数")
    ax.set_ylabel("延迟 (s)")
    ax.set_title("TTFT vs 端到端延迟")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "ttft.png"), dpi=150)
    plt.close()
    print("saved: ttft.png")


# ============================================================
# E1-rerun
# ============================================================
def plot_e1_rerun():
    """E1-rerun：同硬件下 HF GPU vs vLLM"""
    hf = load("e1_hf_gpu.json")
    vllm = load("e1_vllm_only.json")   # 需单独跑 E1 只测 vLLM

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for data, label in [(hf, "HF GPU"), (vllm, "vLLM")]:
        cs = [r["concurrency"] for r in data["concurrent"]]
        tps = [r["throughput"] for r in data["concurrent"]]
        axes[0].plot(cs, tps, marker="o", label=label, linewidth=2)

    axes[0].set_xlabel("并发数")
    axes[0].set_ylabel("吞吐 (req/s)")
    axes[0].set_title("E1-rerun: HF GPU vs vLLM（同硬件同模型）")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for data, label in [(hf, "HF GPU"), (vllm, "vLLM")]:
        cs = [r["concurrency"] for r in data["concurrent"]]
        p95 = [r["p95"] for r in data["concurrent"]]
        axes[1].plot(cs, p95, marker="s", label=label, linewidth=2)

    axes[1].set_xlabel("并发数")
    axes[1].set_ylabel("P95 延迟 (s)")
    axes[1].set_title("E1-rerun: P95 延迟")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e1_rerun.png"), dpi=150)
    plt.close()
    print("saved: e1_rerun.png")


# ============================================================
# E5-rerun
# ============================================================
def plot_e5_v2():
    """E5-rerun 对比"""
    files = {
        "开+相同": "e5v2_cache_on_same.json",
        "开+不同领域": "e5v2_cache_on_diff.json",
        "关+相同": "e5v2_cache_off_same.json",
        "关+不同领域": "e5v2_cache_off_diff.json",
    }
    data = {k: load(v) for k, v in files.items()}

    labels = list(data.keys())
    tps_16 = [d["results"][-1]["throughput"] for d in data.values()]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, tps_16, color=["tab:green", "tab:olive", "tab:gray", "tab:cyan"])
    ax.set_ylabel("并发 16 吞吐 (req/s)")
    ax.set_title("E5-rerun: Prefix Caching（真不同前缀）")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e5_rerun.png"), dpi=150)
    plt.close()
    print("saved: e5_rerun.png")


# ============================================================
# E7 失败路径
# ============================================================
def plot_e7_failure():
    """E7 失败率"""
    data = load("e7_failure.json")
    results = [r for r in data["results"] if r["test"] == "over_concurrency"]

    cs = [r["concurrency"] for r in results]
    rates = [r["success_rate"] * 100 for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([str(c) for c in cs], rates, color="tab:red")
    ax.set_xlabel("并发数")
    ax.set_ylabel("成功率 (%)")
    ax.set_title("E7: 超并发下的成功率")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")
    # 在柱子上标数值
    for bar, v in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1,
                f"{v:.1f}%", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e7_failure.png"), dpi=150)
    plt.close()
    print("saved: e7_failure.png")


# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  画新增图表")
    print("=" * 60)

    # 检查所有数据文件是否存在
    required = [
        "e_ttft.json",
        "e1_hf_gpu.json",
        "e1_vllm_only.json",
        "e5v2_cache_on_same.json",
        "e5v2_cache_on_diff.json",
        "e5v2_cache_off_same.json",
        "e5v2_cache_off_diff.json",
        "e7_failure.json",
    ]

    missing = []
    for f in required:
        path = os.path.join(RESULTS, f)
        if not os.path.exists(path):
            missing.append(f)

    if missing:
        print("\n⚠️ 以下数据文件缺失（实验还没做）：")
        for f in missing:
            print(f"  - {f}")
        print("\n请先跑完实验，生成这些 JSON 文件，再运行本脚本。")
        sys.exit(1)

    print("\n所有数据文件都在，开始画图...\n")

    plot_ttft()
    plot_e1_rerun()
    plot_e5_v2()
    plot_e7_failure()

    print(f"\n所有图表已保存到: {os.path.abspath(PLOTS)}")