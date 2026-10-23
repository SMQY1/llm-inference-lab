import os
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8001/v1",
    api_key="EMPTY"
)

# 从环境变量读，实验模式默认 0.0（确定性输出）
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

def generate_vllm(prompt: str, max_tokens: int = 300) -> str:
    resp = client.chat.completions.create(
        model="qwen",
        messages=[
            {"role": "system", "content": "你是一位专业营养师，回答简洁、格式规范。"},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        temperature=TEMPERATURE,
        top_p=0.9,
    )
    return resp.choices[0].message.content