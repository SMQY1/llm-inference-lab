import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))

# 小模型，CPU 也能跑。有 GPU 可换 "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


class LLMService:
    def __init__(self):
        print(f"[LLM] Loading model: {MODEL_NAME} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        self.model.eval()
        print("[LLM] Model loaded.")

    def generate(self, prompt: str, max_new_tokens: int = 300) -> str:
        messages = [
            {"role": "system", "content": "你是一位专业营养师，回答简洁、格式规范。"},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt")
        use_sample = TEMPERATURE > 0.0

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=use_sample,
                temperature=TEMPERATURE,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)


# 全局单例
llm_service = LLMService()