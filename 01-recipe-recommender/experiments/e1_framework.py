"""实验 1：HF 原生 vs vLLM

自变量：推理框架
控制变量：同 prompt、同请求数、同 temperature
因变量：单请求延迟、并发延迟（P50/P95/P99）、吞吐（req/s）
"""
import os
import json
import time

from common import bench_concurrent, call_api

# 结果保存到 recipe-recommender/results/e1.json
# 用绝对路径，避免"从哪个目录跑"影响结果
RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),   # experiments/ 目录
    "..", "results", "e1.json"                     # ../results/e1.json
)


def run(base_url: str, model: str, framework: str):
    print(f"\n{'='*60}")
    print(f"  {framework} @ {base_url}")
    print(f"{'='*60}")

    # 单请求（3 次取平均，减少抖动）
    print("\n[单请求 - 3 次]")
    single_latencies = []
    for i in range(3):
        r = call_api(base_url, model)
        single_latencies.append(r["latency"])
        print(f"  #{i+1}: {r['latency']:.3f}s  "
              f"prompt_tokens={r['prompt_tokens']}  "
              f"completion_tokens={r['completion_tokens']}")

    single_avg = sum(single_latencies) / len(single_latencies)
    print(f"  平均单请求延迟: {single_avg:.3f}s")

    # 并发压测
    print("\n[并发压测]")
    results = []
    for c in [1, 4, 8]:
        r = bench_concurrent(base_url, model, concurrency=c,
                             total_requests=c * 4)
        results.append(r)
        print(f"  并发={c}  平均={r['avg_latency']:.2f}s  "
              f"P95={r['p95']:.2f}s  吞吐={r['throughput']:.2f} req/s")

    return {
        "framework": framework,
        "base_url": base_url,
        "single_avg_latency": single_avg,
        "single_samples": single_latencies,
        "concurrent": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


if __name__ == "__main__":
    results = {}

    # 1. 测 vLLM（云端 vLLM 通过 SSH 隧道映射到本地 8001）
    results["vllm"] = run("http://localhost:8001", "qwen", "vLLM")

    # 2. 测 HF 后端（本地 FastAPI，跑在 8000）
    results["hf"] = run("http://localhost:8002", "qwen", "HF-native")

    # 保存到 JSON
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")