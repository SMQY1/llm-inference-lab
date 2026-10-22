"""TTFT 实验：vLLM + AWQ，不同并发下的首 token 延迟"""
import os
import sys
import json
import time
import statistics
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_ttft import call_api_ttft

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

CONCURRENCY_LEVELS = [1, 4, 8, 16, 32]
REQUESTS_PER_CONCURRENCY = 4

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "e_ttft.json"
)


def bench_ttft(concurrency: int, total_requests: int):
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [
            ex.submit(call_api_ttft, VLLM_URL, VLLM_MODEL)
            for _ in range(total_requests)
        ]
        results = [f.result() for f in futures]

    ttfts = sorted(r["ttft"] for r in results
                   if r["success"] and r["ttft"] > 0)
    totals = sorted(r["total_latency"] for r in results if r["success"])

    if not ttfts:
        return {
            "concurrency": concurrency,
            "total_requests": total_requests,
            "success_count": 0,
            "ttft_avg": 0, "ttft_p50": 0, "ttft_p95": 0, "ttft_p99": 0,
            "total_avg": 0, "total_p95": 0,
            "success_rate": 0,
        }

    def pct(data, p):
        return data[min(int(len(data) * p), len(data) - 1)]

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "success_count": len(ttfts),
        "ttft_avg": statistics.mean(ttfts),
        "ttft_p50": pct(ttfts, 0.50),
        "ttft_p95": pct(ttfts, 0.95),
        "ttft_p99": pct(ttfts, 0.99),
        "total_avg": statistics.mean(totals),
        "total_p95": pct(totals, 0.95),
        "success_rate": len(ttfts) / total_requests,
    }


def main():
    print("=" * 70)
    print("  补充实验：TTFT 测量")
    print("=" * 70)

    results = []
    for c in CONCURRENCY_LEVELS:
        total = c * REQUESTS_PER_CONCURRENCY
        print(f"\n[并发={c}] 请求数={total}")
        r = bench_ttft(c, total)
        results.append(r)
        print(f"  TTFT: avg={r['ttft_avg']:.3f}s  p50={r['ttft_p50']:.3f}s  "
              f"p95={r['ttft_p95']:.3f}s  p99={r['ttft_p99']:.3f}s")
        print(f"  总延迟: avg={r['total_avg']:.3f}s  p95={r['total_p95']:.3f}s  "
              f"成功率={r['success_rate']*100:.1f}%")

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "TTFT",
            "concurrency_levels": CONCURRENCY_LEVELS,
            "results": results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()