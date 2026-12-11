# llm-from-scratch · 从零实现 Transformer（目标：2027-01-31 前跑通 预训练 → SFT → 部署）

> 不依赖任何大模型训练框架，用原生 PyTorch 手写 Transformer 的全部组件；在一个中文小模型上完成「预训练 → LoRA 指令微调 → 部署」的可复现闭环。

**当前进度**：W1 / W8　｜　**最近更新**：2026-12-10

---

## 这个仓库在做什么

一句话：把「调包」变成「造过」。

- 不是复现某个 SOTA，而是**把每一层都写一遍**，并回答"为什么这么设计"。
- 每个模块都必须通过**数值对齐测试**（自写实现 vs PyTorch 官方实现，误差 < 1e-5），不能"看起来对"。
- 每个阶段都有**可验证的产出**（loss 数字、生成样例、延迟数据），不接受"跑通了但说不清"。

## 进度看板

| 周 | 任务 | 可验证的产出 | 状态 | 完成日期 |
|---|---|---|---|---|
| W1 | 手写 attention / MHA / RoPE / RMSNorm / SwiGLU | 与 `nn.MultiheadAttention` 对齐，max abs diff < 1e-5 | ✅ | |
| W2 | 堆 mini GPT，过拟合 4 条样本 | train loss < 0.1 | ⬜ | |
| W3 | 数据管线 + tokenizer | 中文语料 tokenize 后能抽 batch 并还原 | ⬜ | |
| W4 | 预训练 ~50M 模型 | 训练曲线 + 验证集 ppl 数字 | ⬜ | |
| W5 | 采样与评测 | top-k / top-p / temperature 对比样例；ppl 对比 | ⬜ | |
| W6 | 构造 2k 条 SFT 数据 | 数据统计 + 5 条人工检查样例 | ⬜ | |
| W7 | LoRA SFT | 微调前后指令跟随效果对比 | ⬜ | |
| W8 | 部署 + demo | 一个能演示的接口 + 延迟数字 | ⬜ | |

> 状态标记：⬜ 未开始 / 🟨 进行中 / ✅ 完成 / ⛔ 卡住（在下方"卡点记录"里写原因）

## 目录结构

```
llm-from-scratch/
├── src/
│   ├── attention.py      # scaled dot-product / MHA / GQA / RoPE
│   ├── norm.py           # RMSNorm vs LayerNorm
│   ├── block.py          # SwiGLU + 残差 + Pre-LN
│   ├── model.py          # mini GPT 组装
│   ├── tokenizer.py
│   ├── train.py          # 预训练
│   ├── sft.py            # LoRA 指令微调
│   └── sample.py         # 采样
├── tests/
│   └── test_attention.py # 数值对齐测试（pytest）
├── docs/
│   └── learning-log/     # 每周一篇，000-template.md 是模板
├── requirements.txt
└── README.md
```

## 环境

- Python 3.12
- PyTorch（CUDA 版）
- 本机：RTX 4060 Laptop 8GB

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 复现

```bash
pytest tests/ -v          # 数值对齐测试全部通过
python src/train.py --config configs/tiny.yaml
```

## 卡点记录

> 卡住超过 2 小时的问题写在这里：现象 → 排查过的方向 → 最终原因 → 怎么验证修好了。

| 日期 | 现象 | 原因 | 修复 | 验证方式 |
|---|---|---|---|---|
| | | | | |

## 参考

- Attention Is All You Need
- RoFormer（RoPE）
- LLaMA 2 / 3
- nanoGPT（结构参考，实现拒绝照抄）

## License

MIT
