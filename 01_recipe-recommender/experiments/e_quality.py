"""质量评测：AWQ vs FP16

用法：
    # 1. 先启 FP16 vLLM，跑：
    python e_quality.py fp16
    # 2. 停 FP16，启 AWQ，跑：
    python e_quality.py awq
    # 3. 对比两份 JSON
    python e_quality_compare.py
"""
import os
import sys
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import call_api

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

MODE = sys.argv[1] if len(sys.argv) > 1 else "fp16"

# 20 个不同 prompt，覆盖多领域
PROMPTS = [
    # 菜谱类（10 个）
    "推荐一道减脂午餐，热量 500 kcal 以内。",
    "推荐一道增肌晚餐，高蛋白。",
    "推荐一道适合糖尿病人的早餐。",
    "推荐一道适合孕妇的补钙菜谱。",
    "推荐一道适合老人的软烂菜谱。",
    "推荐一道适合儿童的补铁菜谱。",
    "推荐一道适合健身后的加餐。",
    "推荐一道低嘌呤菜谱（痛风友好）。",
    "推荐一道高纤维菜谱（便秘友好）。",
    "推荐一道适合高血压患者的低盐菜谱。",
    # 营养知识（5 个）
    "西红柿炒鸡蛋的热量大约是多少？",
    "鸡胸肉和鸡腿肉的营养区别是什么？",
    "为什么深色蔬菜比浅色蔬菜更营养？",
    "一杯牛奶能提供多少钙？",
    "橄榄油和花生油的健康区别？",
    # 常识/推理（5 个）
    "1+1 等于几？",
    "如果明天下雨，我应该带什么？",
    "把'你好'翻译成英文。",
    "用一句话解释什么是卡路里。",
    "如果一个人每天少摄入 500 kcal，一周能减多少脂肪？",
]


def main():
    print("=" * 70)
    print(f"  质量评测 -- {MODE}")
    print("=" * 70)

    results = []
    for i, prompt in enumerate(PROMPTS):
        print(f"\n[{i+1}/20] {prompt[:30]}...")
        r = call_api(VLLM_URL, VLLM_MODEL, prompt=prompt, max_tokens=150, timeout=60)
        print(f"  延迟: {r['latency']:.2f}s, status: {r['status']}")
        print(f"  输出: {r['content'][:80]}...")
        results.append({
            "idx": i,
            "prompt": prompt,
            "content": r["content"],
            "latency": r["latency"],
            "status": r["status"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
        })

    out = {
        "mode": MODE,
        "model_url": VLLM_URL,
        "prompts": PROMPTS,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    RESULT_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "results", f"e_quality_{MODE}.json"
    )
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()