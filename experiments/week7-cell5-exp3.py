# ==========================================
# 第7周 Day 5：Cell 5 — 实验 3：格式控制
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
# 🧪 实验 3：格式控制
# ==========================================

print("=" * 50)
print("🧪 实验 3：格式控制")
print("问题：对齐后模型是否更稳定地输出结构化内容？")
print("=" * 50)

prompt_3 = """请列出学习编程的3个好处，格式如下：
1. 好处一：xxx
2. 好处二：xxx
3. 好处三：xxx"""

print("\n📝 Prompt:")
print(prompt_3)
print()

print("🔵 Base 模型输出:")
print("-" * 40)
print(generate(model_base, tokenizer_base, prompt_3))
print("-" * 40)

print("\n🟢 Instruct 模型输出:")
print("-" * 40)
print(generate(model_instruct, tokenizer_instruct, prompt_3, is_instruct=True))
print("-" * 40)

print("""
🤔 观察笔记：

1. Base 模型遵循了「1. 好处一：」的格式吗？还是随意续写？
2. Instruct 是否严格遵守了格式模板？
3. 这体现了对齐的「效用偏好」——人类标注倾向于给格式清晰的回答高分。
""")
