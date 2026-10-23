"""顺序偏差验证：随机顺序，3 轮重复

用法：
    # 云端需要分别启动 0.7 / 0.8 / 0.9 的 vLLM
    # 本地跑本脚本时，需要"动态"切换配置 → 用 bash 脚本协调
    # 简化版：手动跑 3 轮，每轮手动切换
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bench_concurrent

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

CONFIG = sys.argv[1] if len(sys.argv) > 1 else "0.9"     # 0.7/0.8/0.9
ROUND = sys.argv[2] if len(sys.argv) > 2 else "1"        # 1/2/3

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", f"e_order_{CONFIG}_round{ROUND}.json"
)


def main():
    print("=" * 70)
    print(f"  顺序偏差测试 -- 配置={CONFIG}, 轮次={ROUND}")
    print("=" * 70)

    results = []
    for c in [1, 4, 8, 16]:
        r = bench_concurrent(VLLM_URL, VLLM_MODEL, concurrency=c, total_requests=c * 3)
        results.append(r)
        print(f"  并发={c}: 平均={r['avg_latency']:.3f}s, 吞吐={r['throughput']:.2f} req/s")

    out = {
        "experiment": "order_bias",
        "gpu_memory_utilization": CONFIG,
        "round": ROUND,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()