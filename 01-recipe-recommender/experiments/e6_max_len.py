"""实验 6：max_model_len 影响

自变量：--max-model-len [512, 1024, 2048, 4096]
控制变量：同模型 AWQ、同 gpu_memory_utilization=0.9、同并发
因变量：KV Cache 池、最大并发、延迟、吞吐

用法：
1. 用 --max-model-len=512 启动 vLLM，跑 python e6_max_len.py 512
2. 重启为 1024，跑 1024
3. 依次 512 / 1024 / 2048 / 4096
"""
import os
import sys
import json
import time

from common import bench_concurrent

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

CONCURRENCY_LEVELS = [1, 4, 8, 16]
REQUESTS_PER_CONCURRENCY = 4

MAX_LEN = sys.argv[1] if len(sys.argv) > 1 else "2048"

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", f"e6_len_{MAX_LEN}.json"
)


def main():
    print("=" * 60)
    print(f"  实验 6：max_model_len 影响  -- 当前值: {MAX_LEN}")
    print("=" * 60)

    results = []
    for c in CONCURRENCY_LEVELS:
        total = c * REQUESTS_PER_CONCURRENCY
        print(f"\n[并发={c}] 总请求数={total}")
        r = bench_concurrent(VLLM_URL, VLLM_MODEL,
                             concurrency=c, total_requests=total)
        results.append(r)
        print(f"  平均={r['avg_latency']:.3f}s  "
              f"P95={r['p95']:.3f}s  "
              f"吞吐={r['throughput']:.2f} req/s  "
              f"成功率={r['success_rate']*100:.1f}%")

    out = {
        "experiment": "E6_max_len",
        "max_model_len": MAX_LEN,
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