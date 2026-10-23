"""E1-rerun: vLLM 压测（同硬件下的对照组）

用法：
    # 云端启 vLLM（8001），本地 SSH 隧道 8001
    # 本地跑本脚本
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bench_concurrent, call_api

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

CONCURRENCY_LEVELS = [1, 4, 8, 16]
REQUESTS_PER_CONCURRENCY = 3

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "e1_vllm_only.json"
)


def main():
    print("=" * 70)
    print("  E1-rerun: vLLM 压测（同硬件对照）")
    print("=" * 70)

    # 单请求 3 次
    print("\n[单请求 - 3 次]")
    single_latencies = []
    for i in range(3):
        r = call_api(VLLM_URL, VLLM_MODEL)
        single_latencies.append(r["latency"])
        print(f"  #{i+1}: {r['latency']:.3f}s  "
              f"prompt={r['prompt_tokens']}  completion={r['completion_tokens']}")

    single_avg = sum(single_latencies) / len(single_latencies)
    print(f"  平均: {single_avg:.3f}s")

    # 并发测试
    print("\n[并发测试]")
    concurrent_results = []
    for c in CONCURRENCY_LEVELS:
        total = c * REQUESTS_PER_CONCURRENCY
        print(f"\n[并发={c}] 请求数={total}")
        r = bench_concurrent(VLLM_URL, VLLM_MODEL,
                             concurrency=c, total_requests=total)
        concurrent_results.append(r)
        print(f"  平均={r['avg_latency']:.3f}s  P95={r['p95']:.3f}s  "
              f"吞吐={r['throughput']:.2f} req/s  "
              f"成功率={r['success_rate']*100:.1f}%")

    out = {
        "experiment": "E1_rerun_vllm_only",
        "framework": "vLLM",
        "base_url": VLLM_URL,
        "single_avg_latency": single_avg,
        "single_samples": single_latencies,
        "concurrent": concurrent_results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()