"""E7：失败路径测试

三个场景：
1. 超并发（32 / 64 / 128）
2. 超长输出（max_tokens=2000）
3. 超长输入（prompt 5000 tokens，应触发 400）
"""
import os
import sys
import json
import time
import statistics
import concurrent.futures

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIXED_PROMPT

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

RESULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "e7_failure.json"
)


def call_one(prompt, max_tokens, timeout=60):
    t0 = time.time()
    try:
        resp = requests.post(
            f"{VLLM_URL}/v1/chat/completions",
            json={
                "model": VLLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        return {
            "latency": time.time() - t0,
            "status": resp.status_code,
            "success": resp.status_code == 200,
            "error": None if resp.status_code == 200 else resp.text[:200],
        }
    except Exception as e:
        return {
            "latency": time.time() - t0,
            "status": -1,
            "success": False,
            "error": str(e)[:200],
        }


def test_concurrency(concurrency, total):
    """场景 1：超并发"""
    print(f"\n[超并发] 并发={concurrency}, 总={total}")
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(call_one, FIXED_PROMPT, 200) for _ in range(total)]
        results = [f.result() for f in futures]
    total_time = time.time() - t0

    success = [r for r in results if r["success"]]
    failure = [r for r in results if not r["success"]]

    print(f"  成功: {len(success)}, 失败: {len(failure)}, "
          f"成功率: {len(success)/total*100:.1f}%")

    if failure:
        print(f"  失败样例:")
        for r in failure[:3]:
            print(f"    status={r['status']}, error={r['error'][:80] if r['error'] else ''}")

    return {
        "test": "over_concurrency",
        "concurrency": concurrency,
        "total": total,
        "success_count": len(success),
        "failure_count": len(failure),
        "success_rate": len(success) / total,
        "total_time": total_time,
        "failure_samples": [
            {"status": r["status"], "error": r["error"]} for r in failure[:5]
        ],
    }


def test_long_output(max_tokens):
    """场景 2：超长输出"""
    print(f"\n[超长输出] max_tokens={max_tokens}")
    r = call_one(FIXED_PROMPT, max_tokens, timeout=120)
    print(f"  status={r['status']}, latency={r['latency']:.2f}s, "
          f"success={r['success']}")
    return {
        "test": "long_output",
        "max_tokens": max_tokens,
        "latency": r["latency"],
        "status": r["status"],
        "success": r["success"],
        "error": r["error"],
    }


def test_long_input():
    """场景 3：超长输入"""
    print(f"\n[超长输入] 5000 tokens prompt")
    # 构造超长 prompt
    long_prompt = "请分析以下内容：\n" + ("这是一段测试内容。" * 500)
    r = call_one(long_prompt, 100, timeout=60)
    print(f"  status={r['status']}, latency={r['latency']:.2f}s, "
          f"success={r['success']}")
    if not r["success"]:
        print(f"  error: {r['error'][:200] if r['error'] else ''}")
    return {
        "test": "long_input",
        "prompt_tokens_approx": 5000,
        "latency": r["latency"],
        "status": r["status"],
        "success": r["success"],
        "error": r["error"],
    }


def main():
    print("=" * 70)
    print("  E7: 失败路径测试")
    print("=" * 70)

    results = []

    # 场景 1：超并发
    for c in [32, 64, 128]:
        results.append(test_concurrency(c, c * 2))

    # 场景 2：超长输出
    for mt in [200, 1000, 2000]:
        results.append(test_long_output(mt))

    # 场景 3：超长输入
    results.append(test_long_input())

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "E7_failure",
            "results": results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()