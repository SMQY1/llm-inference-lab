from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8001/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="qwen",
    messages=[
        {"role": "user", "content": "你好，用一句话介绍你自己"}
    ],
    max_tokens=50,
)

print("模型回复：", resp.choices[0].message.content)
print("tokens:", resp.usage)