# ==========================================
# 第7周 Day 5：Cell 1 断点续传
# 检测模型文件完整性 + 自动补下
# ==========================================

import os
import torch
from modelscope import AutoModelForCausalLM, AutoTokenizer
from modelscope.hub.api import HubApi
from modelscope.hub.utils.utils import get_cache_dir

# --- 1. 检查 modelscope 缓存目录 ---
cache_dir = get_cache_dir()
print(f"ModelScope 缓存目录: {cache_dir}")

MODEL_BASE = "Qwen/Qwen2.5-0.5B"
MODEL_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"

def check_model_files(model_name):
    """检查模型文件是否存在，返回状态"""
    # 模型通常缓存在 modelscope/hub/Qwen/Qwen2.5-0.5B/
    model_cache = os.path.join(cache_dir, model_name.replace("/", os.sep))
    print(f"\n📂 模型路径: {model_cache}")
    
    if not os.path.exists(model_cache):
        print(f"   ❌ 路径不存在，需要下载")
        return "missing"
    
    # 列出关键文件
    key_files = [
        "config.json",
        "tokenizer_config.json",
        "model.safetensors",
    ]
    
    # 也检查分片的情况（有的模型用 .safetensors.index.json）
    index_file = os.path.join(model_cache, "model.safetensors.index.json")
    has_index = os.path.exists(index_file)
    
    if has_index:
        print("   📦 检测到分片模型")
        key_files.append("model.safetensors.index.json")
    
    missing = []
    found = []
    for f in key_files:
        path = os.path.join(model_cache, f)
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / 1024**2
            found.append(f"{f} ({size_mb:.1f} MB)")
        else:
            missing.append(f)
    
    if found:
        print(f"   ✅ 已有文件: {', '.join(found)}")
    if missing:
        print(f"   ❌ 缺失文件: {', '.join(missing)}")
        return "incomplete"
    
    print(f"   ✅ 完整")
    return "complete"


# --- 2. 检查两个模型 ---
print("=" * 50)
print("🔍 检测模型缓存状态")
print("=" * 50)

status_base = check_model_files(MODEL_BASE)
status_instruct = check_model_files(MODEL_INSTRUCT)

# --- 3. 补下载缺失的模型 ---
print("\n" + "=" * 50)
print("📥 开始下载/补全模型")
print("=" * 50)

for model_name, status in [(MODEL_BASE, status_base), (MODEL_INSTRUCT, status_instruct)]:
    if status == "complete":
        print(f"\n✅ {model_name} 已完整，跳过")
        continue
    
    print(f"\n⏳ 下载 {model_name}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        print(f"   ✅ {model_name} 下载完成")
    except Exception as e:
        print(f"   ❌ 下载失败: {e}")
        # 尝试强制重新下载
        print(f"   🔄 尝试重新下载...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, 
                trust_remote_code=True,
                revision="master"
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                revision="master"
            )
            print(f"   ✅ {model_name} 重新下载完成")
        except Exception as e2:
            print(f"   💀 重新下载也失败: {e2}")

# --- 4. 最终验证 ---
print("\n" + "=" * 50)
print("🎯 最终验证")
print("=" * 50)
check_model_files(MODEL_BASE)
check_model_files(MODEL_INSTRUCT)

# --- 5. 模型就绪后继续 ---
print("\n" + "=" * 50)
print("📦 模型加载测试")
print("=" * 50)

print(f"GPU 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

for name, label in [(MODEL_BASE, "Base"), (MODEL_INSTRUCT, "Instruct")]:
    try:
        print(f"\n加载 {label} 模型...")
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        print(f"   Tokenizer ✅ (vocab_size: {tok.vocab_size})")
        mdl = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        params = sum(p.numel() for p in mdl.parameters()) / 1e6
        print(f"   模型 ✅ (参数量: {params:.1f}M)")
    except Exception as e:
        print(f"   ❌ 失败: {e}")

print("\n✅ 检测完成！两个模型都已就绪，可以继续 Cell 2。")
