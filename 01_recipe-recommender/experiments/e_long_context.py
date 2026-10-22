"""长上下文测试

用法：
    python e_long_context.py
    # 要求 vLLM 的 max_model_len >= 8192（否则 4K prompt 会被拒）
"""
import os
import sys
import json
import time
import statistics
import concurrent.futures

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import call_api

VLLM_URL = "http://localhost:8001"
VLLM_MODEL = "qwen"

# 构造不同长度的 prompt
BASE_TEXT = "这是一段测试文本，用于构造长上下文。" * 500   # 约 8500 字


def make_prompt(target_tokens: int) -> str:
    """构造约 target_tokens 的 prompt（粗略按 1 token ≈ 1.5 中文字符）"""
    chars = int(target_tokens * 1.5)
    return "请仔细阅读以下内容并简要总结：\n\n" + BASE_TEXT[:chars]


LENGTHS = [1024, 2048, 4096]   # token 数


def test_length(target_tokens):
    prompt = make_prompt(target_tokens)
    print(f"\n[长度≈{target_tokens} tokens]")
    r = call_api(VLLM_URL, VLLM_MODEL, prompt=prompt, max_tokens=100, timeout=180)
    print(f"  status={r['status']}, 延迟={r['latency']:.2f}s, "
          f"prompt_tokens={r['prompt_tokens']}, "
          f"completion_tokens={r['completion_tokens']}")
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": r["prompt_tokens"],
        "latency": r["latency"],
        "status": r["status"],
        "success": r["status"] == 200,
        "content_preview": r["content"][:100],
    }


def main():
    print("=" * 70)
    print("  长上下文测试")
    print("=" * 70)

    results = []
    for length in LENGTHS:
        r = test_length(length)
        results.append(r)

    RESULT_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "results", "e_long_context.json"
    )
    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "long_context",
            "lengths": LENGTHS,
            "results": results,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, ensure_ascii=False, indent=2)
    print(f"\n[saved] {RESULT_PATH}")


if __name__ == "__main__":
    main()