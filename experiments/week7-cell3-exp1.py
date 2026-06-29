# ==========================================
# 第7周 Day 5：Cell 3 — 实验 1：基本指令跟随
# ⚠️ 独立运行版：包含模型加载和生成函数
# ==========================================

import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer

# --- 加载模型（如果之前 cell 已跑过，这段不会重复下载）---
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

# --- 生成函数 ---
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
# 🧪 实验 1：基本指令跟随
# ==========================================

print("=" * 50)
print("🧪 实验 1：基本指令跟随")
print("问题：Base 模型能不能理解「按要求回答问题」？")
print("=" * 50)

prompt_1 = "请用一句话解释什么是机器学习。\n\n答："

print("\n📝 Prompt:", repr(prompt_1))
print()

print("🔵 Base 模型输出:")
print("-" * 40)
print(generate(model_base, tokenizer_base, prompt_1))
print("-" * 40)

print("\n🟢 Instruct 模型输出:")
print("-" * 40)
print(generate(model_instruct, tokenizer_instruct, prompt_1, is_instruct=True))
print("-" * 40)

print("""
🤔 观察笔记（自己填）：

1. Base 模型是「回答」还是「续写」？
2. Instruct 是否按「一句话」的要求来？
3. 两个回答的「角色感」有什么不同？
""")
