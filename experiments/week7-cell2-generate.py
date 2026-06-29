# ==========================================
# 第7周 Day 5：Cell 2 — 通用生成函数
# 跑完 Cell 1 后运行这个
# ==========================================

# 通用生成函数
def generate(model, tokenizer, prompt, max_tokens=100, is_instruct=False):
    """
    用指定模型生成文本
    - base 模型：直接续写（因为是预训练补全模型）
    - instruct 模型：用 chat template 包裹
    """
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
    
    # 只取新生成的部分
    generated = outputs[0][inputs.input_ids.shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


print("✅ generate() 函数已就绪")
print("可以继续 Cell 3 实验了")
