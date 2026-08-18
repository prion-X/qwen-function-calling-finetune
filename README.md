# Function Calling Fine-tuning for Qwen2.5-7B

提升 Qwen2.5-7B 的函数调用能力的 QLoRA 微调实验。

## 数据集

- `glaiveai/glaive-function-calling-v2` — 主流函数调用训练集
- `nvidia/Nemotron-Instruction-Following-Chat-v1` — 结构化输出子集作为补充

## 评估

使用 [Berkeley Function Calling Leaderboard (BFCL)](https://github.com/ShishirPatil/gorilla) 官方脚本，对比微调前后的函数选择准确率和参数填充正确率。

## 流程

```bash
# 1. 下载并准备数据
python prepare_data.py

# 2. QLoRA 微调（3 epochs，约 2-3 小时 on 3090）
python train.py

# 3. 用 BFCL 脚本评估微调前后
# （需要先 clone BFCL 仓库）
cd eval
git clone https://github.com/ShishirPatil/gorilla.git
# ...按 BFCL README 配置评估
```
