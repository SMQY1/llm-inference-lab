"""实验 2：vLLM 并发扩展性

自变量：并发数 [1, 2, 4, 8, 16, 32]
控制变量：同模型、同 prompt、同 temperature、同 max_tokens
因变量：平均延迟、P50/P95/P99、吞吐（req/s）、成功率

目的：找到 vLLM 在当前硬件下的"吞吐拐点"
"""
import os
import json
import time

from common import bench_concurrent

# vLLM 服务地址（通过 SSH 隧道映射到本地 8001）
VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

# 并发梯度
CONCURRENCY_LEVELS = [1, 2, 4, 8, 16, 32]
# 每个并发级别的请求数 = 并发数 × 3（保证每级至少跑几轮）
REQUESTS_PER_CONCURRENCY = 3

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "e2.json"
)


def main():
    print("=" * 60)
    print("  实验 2：vLLM 并发扩展性")
    print("=" * 60)

    results = []

    for c in CONCURRENCY_LEVELS:
        total = c * REQUESTS_PER_CONCURRENCY
        print(f"\n[并发={c}] 总请求数={total}")
        r = bench_concurrent(
            VLLM_URL, VLLM_MODEL,
            concurrency=c,
            total_requests=total,
        )
        results.append(r)
        print(f"  平均={r['avg_latency']:.3f}s  "
              f"P50={r['p50']:.3f}s  P95={r['p95']:.3f}s  P99={r['p99']:.3f}s")
        print(f"  吞吐={r['throughput']:.2f} req/s  "
              f"成功率={r['success_rate']*100:.1f}%")

    # 保存
    out = {
        "experiment": "E2_concurrency",
        "vllm_url": VLLM_URL,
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