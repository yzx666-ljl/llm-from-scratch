"""Scaled dot-product attention：从零实现。

三步公式：
    1. scores = q @ k^T / sqrt(D)      # (B, H, Lq, Lk)
    2. scores 里 mask 为 False 的位置填 -inf
    3. out = softmax(scores) @ v       # (B, H, Lq, D)

三个自检问题（要能脱稿回答）：
    1. scores 的形状是什么？
    2. mask 为什么填 -inf 而不是 0？填 0 会怎样？
    3. 为什么除以 sqrt(D)？不除会怎样？
"""

import math

import torch


def scaled_dot_product_attention(q: torch.Tensor,
                                 k: torch.Tensor,
                                 v: torch.Tensor,
                                 mask: torch.Tensor | None = None) -> torch.Tensor:
    """标准缩放点积注意力。

    参数
    ----
    q : (B, H, Lq, D)   query
    k : (B, H, Lk, D)   key
    v : (B, H, Lk, D)   value（注意长度是 Lk，不是 Lq）
    mask : 可选，dtype 为 bool，可广播到 (B, H, Lq, Lk)
           True 表示「允许注意」，False 表示「屏蔽」

    返回
    ----
    (B, H, Lq, D)

    要求
    ----
    - 禁止调用 F.scaled_dot_product_attention / nn.MultiheadAttention
    - 用 float64 输入时，结果与 PyTorch 官方实现的 max abs diff 必须 < 1e-10
    - 不允许原地修改 q / k / v
    """
    # D 取最后一维：q 是 (B, H, Lq, D)
    D = q.size(-1)

    # 1. 相似度 + 缩放
    #    (B, H, Lq, D) @ (B, H, D, Lk) -> (B, H, Lq, Lk)
    #    必须用 transpose(-2, -1) 只换最后两维；不能用 k.T（那会反转所有维度）
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)

    # 2. 屏蔽
    #    mask 中 True = 可见，所以要对 False 的位置动手，即 ~mask
    #    填 -inf 而不是 0：exp(-inf)=0，权重才会真的变成 0；填 0 的话 exp(0)=1 反而给了正常权重
    #    masked_fill 不带下划线，返回新张量，不会改动输入
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    # 3. 归一化到最后一维（key 维），使每个 query 对所有 key 的权重和为 1
    attn = torch.softmax(scores, dim=-1)

    # 4. 加权求和
    #    (B, H, Lq, Lk) @ (B, H, Lk, D) -> (B, H, Lq, D)
    out = attn @ v

    return out
