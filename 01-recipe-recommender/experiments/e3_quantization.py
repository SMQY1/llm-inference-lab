"""实验 3：FP16 vs AWQ-INT4 量化对比

自变量：量化精度（FP16 vs AWQ-INT4）
控制变量：同卡、同模型家族、同 prompt、同并发
因变量：显存、延迟、吞吐、成功率

使用方法：
1. 先启动 FP16 vLLM（8001），跑本脚本（mode=fp16）
2. 换成 AWQ 模型重启 vLLM，再跑本脚本（mode=awq）
3. 对比两个 JSON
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

# 从命令行参数获取模式（fp16 / awq）
MODE = sys.argv[1] if len(sys.argv) > 1 else "fp16"

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", f"e3_{MODE}.json"
)


def main():
    print("=" * 60)
    print(f"  实验 3：量化对比  -- 当前模式: {MODE}")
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
        "experiment": "E3_quantization",
        "mode": MODE,
        "model": VLLM_MODEL,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)

    
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()