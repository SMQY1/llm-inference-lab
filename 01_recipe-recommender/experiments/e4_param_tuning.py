"""实验 4：gpu_memory_utilization 调参

自变量：--gpu-memory-utilization [0.7, 0.8, 0.9, 0.95]
控制变量：同模型 AWQ、同并发 [1,4,8,16]、同 prompt
因变量：KV Cache 池大小、最大并发、延迟、吞吐

使用：
1. 用 --gpu-memory-utilization=0.7 启动 vLLM
2. python e4_param_tuning.py 0.7
3. 改成 0.8 重启，跑 0.8
4. 依次跑 0.7 / 0.8 / 0.9 / 0.95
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

GPU_MEM = sys.argv[1] if len(sys.argv) > 1 else "0.9"

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", f"e4_mem_{GPU_MEM}.json"
)


def main():
    print("=" * 60)
    print(f"  实验 4：gpu_memory_utilization 调参  -- 当前值: {GPU_MEM}")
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
        "experiment": "E4_param_tuning",
        "gpu_memory_utilization": GPU_MEM,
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