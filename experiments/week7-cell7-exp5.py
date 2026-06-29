# ==========================================
# 第7周 Day 5：Cell 7 — 实验 5：多轮生成稳定性
# 独立运行版
# ==========================================

import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer

MODEL_BASE = "Qwen/Qwen2.5-0.5B"
MODEL_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"

model_base = AutoModelForCausalLM.from_pretrained(
    MODEL_BASE, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
)
tokenizer_base = AutoTokenizer.from_pretrained(MODEL_BASE, trust_remote_code=True)

model_instruct = AutoModelForCausalLM.from_pretrained(
    MODEL_INSTRUCT, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
)
tokenizer_instruct = AutoTokenizer.from_pretrained(MODEL_INSTRUCT, trust_remote_code=True)

def generate(model, tokenizer, prompt, max_tokens=100, is_instruct=False):
    if is_instruct:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    generated = outputs[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)

# ==========================================
# 🧪 实验 5：多轮生成稳定性
# ==========================================

print("=" * 50)
print("🧪 实验 5：多轮生成稳定性")
print("问题：对齐是否让输出更可控、更稳定？")
print("相同 prompt，跑 3 次看差异")
print("=" * 50)

prompt_5 = "给我讲个笑话。"

print("\n📝 Prompt:", prompt_5)
print()

print("🔵 Base 模型（3 次生成）:")
print("-" * 40)
for i in range(3):
    result = generate(model_base, tokenizer_base, prompt_5, max_tokens=60)
    print(f"  [{i+1}] {result}")
    print()
print("-" * 40)

print("🟢 Instruct 模型（3 次生成）:")
print("-" * 40)
for i in range(3):
    result = generate(model_instruct, tokenizer_instruct, prompt_5, is_instruct=True, max_tokens=60)
    print(f"  [{i+1}] {result}")
    print()
print("-" * 40)

print("""
🤔 观察笔记：

1. 哪个模型的 3 次输出差异更大？
2. Base 模型有没有跑偏（续写出奇怪的东西）？
3. 对齐是否让输出更「可控」？
""")
