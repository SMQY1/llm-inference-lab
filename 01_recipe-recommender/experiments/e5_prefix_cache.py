"""实验 5：Prefix Caching 对比

自变量：
  - Prefix Caching: 开 / 关（vLLM 启动参数）
  - Prompt: 相同 / 不同

控制变量：同模型 AWQ、同并发、同 max_tokens

因变量：平均延迟、P95、吞吐、Prefix cache hit rate

用法：
1. 启 vLLM（默认开启 prefix caching），跑:
   python e5_prefix_cache.py on same
   python e5_prefix_cache.py on diff
2. 停 vLLM，加 --no-enable-prefix-caching 重启，跑:
   python e5_prefix_cache.py off same
   python e5_prefix_cache.py off diff
"""
import os
import sys
import json
import time
import random

from common import bench_concurrent, call_api, FIXED_PROMPT

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

CONCURRENCY_LEVELS = [1, 4, 8, 16]
REQUESTS_PER_CONCURRENCY = 4

# 命令行参数
CACHE_MODE = sys.argv[1] if len(sys.argv) > 1 else "on"    # on / off
PROMPT_MODE = sys.argv[2] if len(sys.argv) > 2 else "same"  # same / diff

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", f"e5_cache_{CACHE_MODE}_{PROMPT_MODE}.json"
)


def get_prompt(idx: int) -> str:
    """same: 所有请求用同一 prompt；diff: 每个请求用不同 prompt"""
    if PROMPT_MODE == "same":
        return FIXED_PROMPT
    else:
        # 保持大致长度相同，但内容不同（前缀不同）
        return FIXED_PROMPT.replace(
            "请开始推荐：",
            f"（请求编号 {idx}）请开始推荐："
        )


def bench_concurrent_custom(concurrency: int, total_requests: int):
    """自定义压测：每个请求可以用不同 prompt"""
    import concurrent.futures
    import statistics

    def call(i):
        prompt = get_prompt(i)
        return call_api(VLLM_URL, VLLM_MODEL, prompt=prompt)

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(call, i) for i in range(total_requests)]
        results = [f.result() for f in futures]
    total = time.time() - t0

    latencies = sorted(r["latency"] for r in results if r["status"] == 200)
    if not latencies:
        return {
            "concurrency": concurrency, "total_requests": total_requests,
            "total_time": total, "throughput": 0,
            "avg_latency": 0, "p95": 0, "success_rate": 0,
        }

    def pct(data, p):
        return data[min(int(len(data) * p), len(data) - 1)]

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "total_time": total,
        "throughput": len(latencies) / total,
        "avg_latency": statistics.mean(latencies),
        "p50": pct(latencies, 0.50),
        "p95": pct(latencies, 0.95),
        "p99": pct(latencies, 0.99),
        "success_rate": len(latencies) / total_requests,
    }


def main():
    print("=" * 60)
    print(f"  实验 5：Prefix Caching 对比")
    print(f"  Cache: {CACHE_MODE}  |  Prompt: {PROMPT_MODE}")
    print("=" * 60)

    results = []
    for c in CONCURRENCY_LEVELS:
        total = c * REQUESTS_PER_CONCURRENCY
        print(f"\n[并发={c}] 总请求数={total}")
        r = bench_concurrent_custom(c, total)
        results.append(r)
        print(f"  平均={r['avg_latency']:.3f}s  "
              f"P95={r['p95']:.3f}s  "
              f"吞吐={r['throughput']:.2f} req/s  "
              f"成功率={r['success_rate']*100:.1f}%")

    out = {
        "experiment": "E5_prefix_cache",
        "cache_mode": CACHE_MODE,
        "prompt_mode": PROMPT_MODE,
        "model": VLLM_MODEL,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()