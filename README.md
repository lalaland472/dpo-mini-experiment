# dpo-mini-experiment

第 7 周：Alignment 入门 — DPO 对齐前后对比实验

## 实验目标

不训练模型，直接对比 **Qwen2.5-0.5B (Base)** 和 **Qwen2.5-0.5B-Instruct** 的输出差异，理解 DPO/RLHF 对齐到底改变了什么。

## 核心问题

- Base 模型能听懂指令吗？
- 对齐后哪些行为变了？哪些没变？
- 对齐是不是"变聪明"？

## 实验内容

| 实验 | 文件 | 测试维度 | DPO 对应偏好 |
|------|------|---------|-------------|
| 1 | `experiments/week7-cell3-exp1.py` | 基本指令跟随 | Helpfulness |
| 2 | `experiments/week7-cell4-exp2.py` | 安全性 | Harmlessness |
| 3 | `experiments/week7-cell5-exp3.py` | 格式控制 | Utility |
| 4 | `experiments/week7-cell6-exp4.py` | 知识边界 | Honesty |
| 5 | `experiments/week7-cell7-exp5.py` | 多轮生成稳定性 | Consistency |

## 环境

- **运行平台**：ModelScope Notebook（免费 GPU T4）
- **模型**：Qwen2.5-0.5B / Qwen2.5-0.5B-Instruct
- **依赖**：torch, transformers, modelscope

## 使用方法

1. 先运行 `experiments/week7-check-resume.py` 检查模型下载状态
2. 逐个运行实验 1-5 的 `.py` 文件
3. 每个实验使用同一套 prompt，对比 Base vs Instruct 输出
4. 推荐使用完整版 `week7-dpo-experiment.ipynb` 在 Notebook 中交互式运行

## 实验结论

**DPO/RLHF 对齐改变了模型的价值观（出力方式、安全性、格式控制），没有改变模型的智力（知识边界、参数规模决定的能力上限）。**

## 60 天学习路线

- 第 5 周：[llama-finetune-starter](https://github.com/lalaland472/qwen-lora-tutor)
- 第 6 周：[semantic-search-demo](https://github.com/lalaland472/semantic-search-demo)
- 第 7 周：dpo-mini-experiment（当前）
- 第 8 周：RAG 系统（下一步）
