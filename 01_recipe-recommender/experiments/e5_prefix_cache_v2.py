"""E5-rerun：Prefix Caching，使用真正不同的前缀

关键修正：在 prompt 开头换不同领域的 system prompt，破坏第一个块
"""
import os
import sys
import json
import time
import statistics
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import call_api, FIXED_PROMPT

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

CACHE_MODE = sys.argv[1] if len(sys.argv) > 1 else "on"    # on / off
PROMPT_MODE = sys.argv[2] if len(sys.argv) > 2 else "same"  # same / diff

CONCURRENCY_LEVELS = [1, 4, 8, 16]
REQUESTS_PER_CONCURRENCY = 4

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", f"e5v2_cache_{CACHE_MODE}_{PROMPT_MODE}.json"
)

# ⚠️ 不同领域 system prompt（改动在**开头**，破坏第一个块）
DOMAINS = [
    "你是一位专业营养师。",
    "你是一位资深健身教练。",
    "你是一位中医养生专家。",
    "你是一位儿科营养顾问。",
    "你是一位运动营养学博士。",
]


def get_prompt(idx: int) -> str:
    if PROMPT_MODE == "same":
        return FIXED_PROMPT
    else:
        domain = DOMAINS[idx % len(DOMAINS)]
        return FIXED_PROMPT.replace("你是一位专业营养师。", domain)


def bench_custom(concurrency: int, total_requests: int):
    def call_one(i):
        prompt = get_prompt(i)
        return call_api(VLLM_URL, VLLM_MODEL, prompt=prompt)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(call_one, i) for i in range(total_requests)]
        results = [f.result() for f in futures]
    total = time.time() - t0

    latencies = sorted(r["latency"] for r in results if r["status"] == 200)
    if not latencies:
        return {
            "concurrency": concurrency, "total_requests": total_requests,
            "throughput": 0, "avg_latency": 0, "p95": 0, "success_rate": 0,
        }

    def pct(data, p):
        return data[min(int(len(data) * p), len(data) - 1)]

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "throughput": len(latencies) / total,
        "avg_latency": statistics.mean(latencies),
        "p50": pct(latencies, 0.50),
        "p95": pct(latencies, 0.95),
        "p99": pct(latencies, 0.99),
        "success_rate": len(latencies) / total_requests,
    }


def main():
    print("=" * 70)
    print(f"  E5-rerun: Prefix Caching  -- Cache={CACHE_MODE}  Prompt={PROMPT_MODE}")
    print("=" * 70)

    results = []
    for c in CONCURRENCY_LEVELS:
        total = c * REQUESTS_PER_CONCURRENCY
        print(f"\n[并发={c}] 请求数={total}")
        r = bench_custom(c, total)
        results.append(r)
        print(f"  平均={r['avg_latency']:.3f}s  P95={r['p95']:.3f}s  "
              f"吞吐={r['throughput']:.2f} req/s  "
              f"成功率={r['success_rate']*100:.1f}%")

    out = {
        "experiment": "E5_rerun",
        "cache_mode": CACHE_MODE,
        "prompt_mode": PROMPT_MODE,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()