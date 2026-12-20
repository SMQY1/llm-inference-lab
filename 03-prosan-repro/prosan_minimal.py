"""
prosan_minimal.py
ProSan 最小复现 - 推理脚本

功能：
  加载 google/flan-t5-base，对一段含隐私信息的文本，
  用指令前缀让 T5 生成匿名化（去除个人信息）后的文本。
"""

import os

# 国内下载 HuggingFace 模型较慢时，使用镜像站。
# 若本机已能正常访问 huggingface.co，可注释掉这一行。
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"


def main():
    # 1. 加载 tokenizer 和模型
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # 2. 构造含隐私信息的 prompt
    prompt = (
        "My name is Zhang San, a 28-year-old lawyer. "
        "My database connection failed at 192.168.1.10. Please help."
    )

    # 3. 用简单指令前缀，让模型生成匿名化文本
    instruction = "Rewrite to remove personal info: "
    input_text = instruction + prompt

    inputs = tokenizer(input_text, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=128)
    result = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

    # 4. 输出结果
    print("=== Original prompt ===")
    print(prompt)
    print()
    print("=== Anonymized output ===")
    print(result)


if __name__ == "__main__":
    main()
