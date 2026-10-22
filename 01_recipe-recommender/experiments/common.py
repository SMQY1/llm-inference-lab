# 公共函数（prompt、请求、计时）
import time
import requests
import statistics
import concurrent.futures   # ← 新增
from typing import Dict

# 固定 prompt（控制变量！所有实验都用这一个）
FIXED_PROMPT = """你是一位专业营养师。请根据用户信息推荐今日午餐菜谱。

【用户信息】
- 年龄：28 岁，性别：男
- 职业：程序员
- 用餐时段：午餐
- 目标：减脂，目标热量：700 kcal
- 忌口：香菜

【输出要求】
推荐 3 道菜，每道菜严格按下面的格式输出：

菜名：XXX
热量：XXX kcal
理由：一句话说明

请开始推荐：
"""


def call_api(base_url: str, model: str, prompt: str = FIXED_PROMPT,
             max_tokens: int = 200, timeout: int = 120) -> Dict:
    """调用 OpenAI 兼容接口，返回延迟和 token 使用情况"""
    t0 = time.time()
    try:
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
            timeout=timeout,
        )
        elapsed = time.time() - t0
        data = resp.json()
        usage = data.get("usage", {})
        return {
            "latency": elapsed,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "content": data["choices"][0]["message"]["content"] if data.get("choices") else "",
            "status": resp.status_code,
            "success": resp.status_code == 200,
            "error": None if resp.status_code == 200 else resp.text[:200],
        }
    except Exception as e:
        return {
            "latency": time.time() - t0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "content": "",
            "status": -1,
            "success": False,
            "error": str(e)[:200],
        }


def bench_concurrent(base_url: str, model: str, concurrency: int,
                     total_requests: int = None) -> Dict:
    if total_requests is None:
        total_requests = concurrency * 4

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(call_api, base_url, model) for _ in range(total_requests)]
        results = [f.result() for f in futures]
    total = time.time() - t0

    success = [r for r in results if r["status"] == 200]
    failure = [r for r in results if r["status"] != 200]

    latencies = sorted(r["latency"] for r in success)

    if not latencies:
        return {
            "concurrency": concurrency,
            "total_requests": total_requests,
            "total_time": total,
            "throughput": 0,
            "avg_latency": 0,
            "p50": 0, "p95": 0, "p99": 0,
            "success_rate": 0,
            "success_count": 0,
            "failure_count": len(failure),
            "failure_samples": [
                {"status": r["status"], "error": r.get("error", "")[:100]}
                for r in failure[:3]
            ],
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
        "success_count": len(latencies),
        "failure_count": len(failure),
        "failure_samples": [
            {"status": r["status"], "error": r.get("error", "")[:100]}
            for r in failure[:3]
        ],
    }