# rag/llm_phi2.py

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class Phi2LLM:
    def __init__(self, model_name="microsoft/phi-2"):
        print("Loading Phi-2 model (this may take a few minutes first time)...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            device_map="cpu"
        )

        self.model.eval()
        print("Phi-2 loaded successfully.")

    def generate_answer(self, context, question, max_new_tokens=80):
        prompt = f"""
Answer the question using ONLY the context.

Context:
{context}

Question:
{question}

Answer:
"""

        inputs = self.tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():  # 🔥 VERY IMPORTANT
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False  # deterministic & faster
            )

        return self.tokenizer.decode(output[0], skip_special_tokens=True)
