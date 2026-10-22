"""TTFT 相关公共函数"""
import json
import time
import statistics
from typing import Dict

import requests

# 复用 common.py 里的 FIXED_PROMPT
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIXED_PROMPT


def call_api_ttft(base_url: str, model: str,
                  prompt: str = FIXED_PROMPT,
                  max_tokens: int = 200,
                  temperature: float = 0.0,
                  timeout: int = 120) -> Dict:
    """流式调用 OpenAI 兼容接口，测 TTFT（首 token 延迟）"""
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
            },
            stream=True,
            timeout=timeout,
        )

        ttft = None
        completion_text = ""
        chunk_count = 0

        for line in resp.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8", errors="ignore")
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str.strip() == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                delta = chunk["choices"][0].get("delta", {})
                content_piece = delta.get("content", "")
                if content_piece and ttft is None:
                    ttft = time.perf_counter() - t0
                completion_text += content_piece
                chunk_count += 1
            except (json.JSONDecodeError, KeyError, IndexError):
                pass

        total = time.perf_counter() - t0

        return {
            "ttft": ttft if ttft is not None else -1,
            "total_latency": total,
            "content": completion_text,
            "chunk_count": chunk_count,
            "status": resp.status_code,
            "success": True,
        }

    except Exception as e:
        return {
            "ttft": -1,
            "total_latency": time.perf_counter() - t0,
            "content": "",
            "chunk_count": 0,
            "status": -1,
            "success": False,
            "error": str(e)[:200],
        }