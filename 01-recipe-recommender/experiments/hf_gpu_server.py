"""在云端 GPU 上跑 HF 原生推理，提供 OpenAI 兼容接口。

用法（在云端）：
    pip install fastapi uvicorn
    # 注意：多 worker 时每个 worker 会加载一份模型
    # 对于 1.5B 模型，显存勉强够
    uvicorn hf_gpu_server:app --host 0.0.0.0 --port 8002 --workers 4
"""
import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.getenv(
    "HF_MODEL",
    "/root/autodl-tmp/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master"
)

app = FastAPI()

print(f"[HF-GPU] Loading model: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
).to("cuda:0")
model.eval()
print(f"[HF-GPU] Model loaded.")


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "qwen"
    messages: List[Message]
    max_tokens: int = 200
    temperature: float = 0.0


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": "qwen", "object": "model", "root": MODEL_NAME}]
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda")

    use_sample = req.temperature > 0.0

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            do_sample=use_sample,
            temperature=req.temperature if use_sample else 1.0,
            top_p=0.9 if use_sample else 1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
    content = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "id": "chatcmpl-hf",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "completion_tokens": int(len(gen_ids)),
            "total_tokens": int(inputs["input_ids"].shape[1] + len(gen_ids)),
        },
    }