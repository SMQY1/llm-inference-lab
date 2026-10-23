"""
手写板最小并发压测实现

目的：对vllm的OPENAI兼容接口做并发压测
输出：平均延迟、p50、p95、吞吐、成功率
"""

import time
import statistics
import concurrent.futures

import requests


#======================================
#配置区
#======================================

API_URL = "http://localhost:8001/v1/chat/completions"
MODEL = "qwen"

#要测试的并发梯度
CONCURRENCY_LEVELS = [1,2,4,8,16,32]

#每个并发级别有多少个请求
REQUESTS_PER_CONCURRENCY = 3

#固定prompt（控制变量，所有请求用同一个）
PROMPT = "你是一位专业的营养师。请推荐3道减脂午餐，每道菜给出菜名、热量、理由。"

#========================================
#核心：发一个请求，返回延迟和状态吗
#========================================

def single_call():
    """发一个请求，返回（延迟面熟，状态码）"""
    t0 = time.time()
    try:
        resp = requests.post(
            API_URL,
            json={
                "model":MODEL,
                "messages":[{"role":"user","content":PROMPT}],
                "max_tokens":200,
                "temperature":0.0,
            },
            timeout=120,
        )
        elapsed = time.time() - t0
        return elapsed,resp.status_code
    except Exception as e:
        #请求失败（超时、连接错误等），也要返回时间
        elapsed = time.time() - t0
        return elapsed,-1

#==================================
#核心：对某个并发级别做压测
#==================================
def bench_one_concurrency(concurrency):
    """在指定并发下，发total个请求，返回统计结果"""
    total = concurrency * REQUESTS_PER_CONCURRENCY

    #------------第一步：并发发请求--------------
    #ThreadPOOLExecutor（max_workers=N）会维护最多N个线程
    #这样同一时刻最多有N个请求在飞
    t_start = time.time()
    result = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        #一次性提交请求
        futures = [ex.submit(single_call) for _ in range(total)]

        #as_completed按“完成顺序”产出结果，不是提交顺序
        for f in concurrent.futures.as_completed(futures):
            result.append(f.result())

    t_total = time.time() - t_start

    #-----------第二步：分离成功和失败---------
    latecies_seccess = [lat for lat,code in result if code == 200]
    num_success = len(latecies_seccess)

    #-----------第三步：计算统计指标-------------
    if num_success == 0:
        return {
            "concurrency":concurrency,
            "total_requests":total,
            "num_success":0,
            "throughput":0.0,
            "avg_lateny":0.0,
            "p50":0.0,
            "p95":0.0,
            "success_rate":0.0,
            "total_time":t_total,
        }

    latecies_seccess.sort()

    def percentile(data,p):
        """计算p分数（p是0-1之间的小数）"""
        #注意：这个写法在Len（data）很小时可能去到最后一个元素
        idx = min(int(len(data) *p),len(data) - 1)
        return data[idx]

    return {
        "concurrency":concurrency,
        "total_requests":total,
        "num_success":num_success,
        #吞吐 = 成功请求数 / 总耗时
        #用num_success 而不是total，避免失败请求拉低真实吞吐
        "throughput":num_success / t_total,
        "avg_latency":statistics.mean(latecies_seccess),
        "p50":percentile(latecies_seccess,0.50),
        "p95":percentile(latecies_seccess,0.95),
        "success_rate":num_success/total,
        "total_time":t_total,
    }

#=====================================
#主流程：遍历所有并发级别
#====================================

def main():
    print("="*70)
    print(f" 并发压测 | 模型 = {MODEL} | 每级请求数 = 并发 × {REQUESTS_PER_CONCURRENCY}")
    print("="*70)

    #先打一个 warmup请求，避免冷启动影响第一个数据点
    print("\n[warmup] 发送预热请求...")
    single_call()
    print("[warmup] 完成\n")

    for c in CONCURRENCY_LEVELS:
        r = bench_one_concurrency(c)
        print(
            f"并发={r['concurrency']:>2} "
            f"成功={r['num_success']:>3}/{r['total_requests']:>3} "
            f"吞吐={r['throughput']:>6.2f}req/s "
            f"平均={r['avg_latency']:.3f}s "
            f"p50={r['p50']:.3f}s "
            f"p95={r['p95']:.3f}s "
            f"成功率={r['success_rate']*100:.1f}%"
        )

if __name__ == '__main__':
    main()