# benchmark.py
import time
import requests
import statistics
import concurrent.futures

API = "http://localhost:8002/recommend"

PAYLOAD = {
    "age": 28, "gender": "male", "job": "程序员",
    "meal_time": "午餐", "target_calories": 700,
    "goal": "减脂", "taboos": ["香菜"],
}


def single_call():
    t0 = time.time()
    r = requests.post(API, json=PAYLOAD)
    return time.time() - t0, r.status_code


def bench(n=20, concurrency=1):
    latencies = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(single_call) for _ in range(n)]
        for f in concurrent.futures.as_completed(futures):
            dt, code = f.result()
            if code == 200:
                latencies.append(dt)

    latencies.sort()
    print(f"并发: {concurrency}, 平均: {statistics.mean(latencies):.2f}s, "
          f"P95: {latencies[int(len(latencies) * 0.95)]:.2f}s")


if __name__ == "__main__":
    for c in [1, 4, 8]:
        bench(n=20, concurrency=c)
        print("-" * 40)