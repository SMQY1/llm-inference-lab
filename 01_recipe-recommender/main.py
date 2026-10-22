import os
import re
import time
from typing import List as TypingList

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel as PydanticBaseModel

from schemas import UserProfile, RecommendResponse, RecipeItem
from prompt import build_prompt

# 决定用 HF 还是 vLLM
USE_VLLM = os.getenv("USE_VLLM", "false").lower() == "true"

if USE_VLLM:
    from llm_vllm import generate_vllm
else:
    from llm import llm_service

app = FastAPI(title="智能菜谱推荐 API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def parse_recipes(text: str):
    """从模型输出中解析菜谱（简单正则）"""
    recipes = []
    pattern = re.compile(
        r"菜名[:：]\s*(.+?)\s*\n\s*热量[:：]\s*([\d.]+)\s*kcal\s*\n\s*理由[:：]\s*(.+)",
        re.MULTILINE,
    )
    for m in pattern.finditer(text):
        recipes.append(RecipeItem(
            name=m.group(1).strip(),
            calories=float(m.group(2)),
            reason=m.group(3).strip(),
        ))
    return recipes


@app.post("/recommend", response_model=RecommendResponse)
def recommend(profile: UserProfile):
    t0 = time.time()
    prompt = build_prompt(profile)

    if USE_VLLM:
        raw = generate_vllm(prompt)
    else:
        raw = llm_service.generate(prompt)

    elapsed = (time.time() - t0) * 1000

    return RecommendResponse(
        profile=profile,
        raw_text=raw,
        recipes=parse_recipes(raw),
        elapsed_ms=round(elapsed, 1),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


# ============================================================
# 下面是新增的：OpenAI 兼容路由（给实验脚本用）
# ============================================================

class ChatMessage(PydanticBaseModel):
    role: str
    content: str


class ChatCompletionRequest(PydanticBaseModel):
    model: str
    messages: TypingList[ChatMessage]
    max_tokens: int = 200
    temperature: float = 0.0


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    """模拟 OpenAI 的 /v1/chat/completions 接口。

    这样实验脚本就能用统一的 OpenAI 协议同时测 HF 后端和 vLLM 后端。
    """
    # 取最后一条 user 消息作为 prompt
    prompt = req.messages[-1].content if req.messages else ""
    t0 = time.time()

    if USE_VLLM:
        raw = generate_vllm(prompt, max_tokens=req.max_tokens)
    else:
        raw = llm_service.generate(prompt, max_new_tokens=req.max_tokens)

    elapsed = time.time() - t0

    # 返回 OpenAI 兼容的响应格式
    return {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": raw},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }