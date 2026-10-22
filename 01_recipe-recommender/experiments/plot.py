"""把所有实验结果画成图，保存到 results/plots/"""
import os
import json

import matplotlib.pyplot as plt
import matplotlib

# 中文字体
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
# E1: HF vs vLLM
# ============================================================
def plot_e1():
    data = load("e1.json")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 左：吞吐 vs 并发
    for key, label in [("hf", "HF 原生"), ("vllm", "vLLM")]:
        cs = [r["concurrency"] for r in data[key]["concurrent"]]
        tps = [r["throughput"] for r in data[key]["concurrent"]]
        axes[0].plot(cs, tps, marker="o", label=label, linewidth=2)

    axes[0].set_xlabel("并发数")
    axes[0].set_ylabel("吞吐 (req/s)")
    axes[0].set_title("E1: 吞吐 vs 并发")
    axes[0].set_yscale("log")  # HF 吞吐太小，用 log
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 右：P95 延迟 vs 并发
    for key, label in [("hf", "HF 原生"), ("vllm", "vLLM")]:
        cs = [r["concurrency"] for r in data[key]["concurrent"]]
        p95 = [r["p95"] for r in data[key]["concurrent"]]
        axes[1].plot(cs, p95, marker="s", label=label, linewidth=2)

    axes[1].set_xlabel("并发数")
    axes[1].set_ylabel("P95 延迟 (s)")
    axes[1].set_title("E1: P95 延迟 vs 并发")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e1_framework.png"), dpi=150)
    plt.close()
    print("saved: e1_framework.png")


# ============================================================
# E2: vLLM 并发扩展性
# ============================================================
def plot_e2():
    data = load("e2.json")

    cs = [r["concurrency"] for r in data["results"]]
    tps = [r["throughput"] for r in data["results"]]
    avg = [r["avg_latency"] for r in data["results"]]
    p95 = [r["p95"] for r in data["results"]]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    color1 = "tab:blue"
    ax1.set_xlabel("并发数")
    ax1.set_ylabel("吞吐 (req/s)", color=color1)
    ax1.plot(cs, tps, marker="o", color=color1, linewidth=2, label="吞吐")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color2 = "tab:red"
    ax2.set_ylabel("延迟 (s)", color=color2)
    ax2.plot(cs, avg, marker="s", color=color2, linewidth=2,
             linestyle="--", label="平均延迟")
    ax2.plot(cs, p95, marker="^", color=color2, linewidth=2,
             linestyle=":", label="P95 延迟")
    ax2.tick_params(axis="y", labelcolor=color2)

    plt.title("E2: vLLM 并发扩展性")
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.9))
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e2_concurrency.png"), dpi=150)
    plt.close()
    print("saved: e2_concurrency.png")


# ============================================================
# E3: FP16 vs AWQ
# ============================================================
def plot_e3():
    fp16 = load("e3_fp16.json")
    awq = load("e3_awq.json")

    cs = [r["concurrency"] for r in fp16["results"]]
    fp16_tps = [r["throughput"] for r in fp16["results"]]
    awq_tps = [r["throughput"] for r in awq["results"]]
    fp16_avg = [r["avg_latency"] for r in fp16["results"]]
    awq_avg = [r["avg_latency"] for r in awq["results"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    x = range(len(cs))
    w = 0.35
    axes[0].bar([i - w / 2 for i in x], fp16_tps, w, label="FP16")
    axes[0].bar([i + w / 2 for i in x], awq_tps, w, label="AWQ-INT4")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels([f"并发{c}" for c in cs])
    axes[0].set_ylabel("吞吐 (req/s)")
    axes[0].set_title("E3: 吞吐对比")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar([i - w / 2 for i in x], fp16_avg, w, label="FP16")
    axes[1].bar([i + w / 2 for i in x], awq_avg, w, label="AWQ-INT4")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([f"并发{c}" for c in cs])
    axes[1].set_ylabel("平均延迟 (s)")
    axes[1].set_title("E3: 延迟对比")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e3_quantization.png"), dpi=150)
    plt.close()
    print("saved: e3_quantization.png")


# ============================================================
# E4: gpu_memory_utilization
# ============================================================
def plot_e4():
    # 用重跑后的数据（热机状态）
    files = {
        "0.7": "e4_mem_0.7.json",
        "0.8": "e4_mem_0.8.json",
        "0.9": "e4_mem_0.9.json",
        "0.95": "e4_mem_0.95.json",
    }
    data = {k: load(v) for k, v in files.items()}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    labels = list(data.keys())
    tps_16 = [d["results"][-1]["throughput"] for d in data.values()]
    p95_16 = [d["results"][-1]["p95"] for d in data.values()]

    axes[0].bar(labels, tps_16, color="tab:blue")
    axes[0].set_ylabel("并发 16 吞吐 (req/s)")
    axes[0].set_title("E4: gpu_memory_utilization 对吞吐的影响")
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar(labels, p95_16, color="tab:red")
    axes[1].set_ylabel("并发 16 P95 延迟 (s)")
    axes[1].set_title("E4: gpu_memory_utilization 对 P95 的影响")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e4_param_tuning.png"), dpi=150)
    plt.close()
    print("saved: e4_param_tuning.png")


# ============================================================
# E5: Prefix Caching
# ============================================================
def plot_e5():
    files = {
        "开缓存\n相同prompt": "e5_cache_on_same.json",
        "开缓存\n不同prompt": "e5_cache_on_diff.json",
        "关缓存\n相同prompt": "e5_cache_off_same.json",
        "关缓存\n不同prompt": "e5_cache_off_diff.json",
    }
    data = {k: load(v) for k, v in files.items()}

    labels = list(data.keys())
    tps_16 = [d["results"][-1]["throughput"] for d in data.values()]
    p95_16 = [d["results"][-1]["p95"] for d in data.values()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(labels, tps_16, color="tab:green")
    axes[0].set_ylabel("并发 16 吞吐 (req/s)")
    axes[0].set_title("E5: Prefix Caching 对吞吐的影响")
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar(labels, p95_16, color="tab:orange")
    axes[1].set_ylabel("并发 16 P95 延迟 (s)")
    axes[1].set_title("E5: Prefix Caching 对 P95 的影响")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e5_prefix_cache.png"), dpi=150)
    plt.close()
    print("saved: e5_prefix_cache.png")


# ============================================================
# E6: max_model_len
# ============================================================
def plot_e6():
    files = {
        "512": "e6_len_512.json",
        "1024": "e6_len_1024.json",
        "2048": "e6_len_2048.json",
        "4096": "e6_len_4096.json",
    }
    data = {k: load(v) for k, v in files.items()}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    labels = list(data.keys())
    tps_16 = [d["results"][-1]["throughput"] for d in data.values()]
    avg_16 = [d["results"][-1]["avg_latency"] for d in data.values()]

    axes[0].bar(labels, tps_16, color="tab:purple")
    axes[0].set_xlabel("max_model_len")
    axes[0].set_ylabel("并发 16 吞吐 (req/s)")
    axes[0].set_title("E6: max_model_len 对吞吐的影响")
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar(labels, avg_16, color="tab:brown")
    axes[1].set_xlabel("max_model_len")
    axes[1].set_ylabel("并发 16 平均延迟 (s)")
    axes[1].set_title("E6: max_model_len 对延迟的影响")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "e6_max_len.png"), dpi=150)
    plt.close()
    print("saved: e6_max_len.png")


if __name__ == "__main__":
    print("生成所有图表...")
    plot_e1()
    plot_e2()
    plot_e3()
    plot_e4()
    plot_e5()
    plot_e6()
    print(f"\n所有图表已保存到: {os.path.abspath(PLOTS)}")