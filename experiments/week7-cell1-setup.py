# ==========================================
# 第7周 Day 5：DPO 对齐对比实验
# Cell 1 — 环境准备 & 模型加载（ModelScope 版）
# ==========================================

# --- 1.1 安装依赖 ---
!pip install torch transformers modelscope --quiet

# --- 1.2 检查环境 ---
import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer

print(f"PyTorch 版本: {torch.__version__}")
print(f"GPU 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU 型号: {torch.cuda.get_device_name(0)}")
    prop = torch.cuda.get_device_properties(0)
    mem_attr = getattr(prop, "total_memory", None) or getattr(prop, "total_mem", 0)
    print(f"显存: {mem_attr / 1024**3:.1f} GB")

# --- 1.3 加载两个模型（ModelScope 源）---
MODEL_BASE = "Qwen/Qwen2.5-0.5B"
MODEL_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"

print("\n正在加载 Base 模型...")
tokenizer_base = AutoTokenizer.from_pretrained(MODEL_BASE, trust_remote_code=True)
model_base = AutoModelForCausalLM.from_pretrained(
    MODEL_BASE,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
print("Base 模型加载完成 ✅")

print("\n正在加载 Instruct 模型...")
tokenizer_instruct = AutoTokenizer.from_pretrained(MODEL_INSTRUCT, trust_remote_code=True)
model_instruct = AutoModelForCausalLM.from_pretrained(
    MODEL_INSTRUCT,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
print("Instruct 模型加载完成 ✅")
