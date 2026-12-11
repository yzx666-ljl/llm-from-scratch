"""scaled_dot_product_attention 的数值对齐测试。

跑法（在仓库根目录）：
    pytest tests/ -v

判定标准：4 个用例全部通过，且与 PyTorch 官方实现的 max abs diff < 1e-10。
用 float64 是为了让数值 bug 无处可藏——float32 下很多错误会被精度掩盖。
"""

import pytest
import torch
import torch.nn.functional as F

from src.attention import scaled_dot_product_attention


def _rand(*shape: int) -> torch.Tensor:
    """固定种子的 float64 随机张量。"""
    torch.manual_seed(0)
    return torch.randn(*shape, dtype=torch.float64)


# ---------------------------------------------------------------- 1. 形状

def test_output_shape():
    B, H, L, D = 2, 4, 16, 8
    q, k, v = _rand(B, H, L, D), _rand(B, H, L, D), _rand(B, H, L, D)
    out = scaled_dot_product_attention(q, k, v)
    assert out.shape == (B, H, L, D), f"期望 {(B, H, L, D)}，实际 {tuple(out.shape)}"


# ---------------------------------------------------- 2. 无 mask 的数值对齐

def test_values_without_mask():
    B, H, L, D = 2, 4, 16, 8
    q, k, v = _rand(B, H, L, D), _rand(B, H, L, D), _rand(B, H, L, D)

    out = scaled_dot_product_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v)

    diff = (out - ref).abs().max().item()
    assert diff < 1e-10, f"与官方实现差异 {diff:.3e}，检查是否漏了 1/sqrt(D) 或写错转置"


# ------------------------------------------------------------ 3. causal mask

def test_causal_mask():
    B, H, L, D = 2, 4, 16, 8
    q, k, v = _rand(B, H, L, D), _rand(B, H, L, D), _rand(B, H, L, D)

    mask = torch.tril(torch.ones(L, L, dtype=torch.bool))  # 下三角为 True = 可见

    out = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    diff = (out - ref).abs().max().item()
    assert diff < 1e-10, f"causal mask 下差异 {diff:.3e}，检查 mask 方向是否反了（True 是可见，不是屏蔽）"

    # 语义检查：第 0 个位置只能看到自己，输出必须恰好等于 v 的第 0 个位置
    assert torch.allclose(out[:, :, 0, :], v[:, :, 0, :], atol=1e-12), \
        "causal mask 下第一个位置只能 attend 到自身，输出应等于 v[:, :, 0, :]"


# ------------------------------------------------------- 4. Q / K 长度不等

def test_non_square():
    B, H, Lq, Lk, D = 2, 3, 5, 16, 8
    q = _rand(B, H, Lq, D)
    k = _rand(B, H, Lk, D)
    v = _rand(B, H, Lk, D)

    out = scaled_dot_product_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v)

    assert out.shape == (B, H, Lq, D), f"期望 {(B, H, Lq, D)}，实际 {tuple(out.shape)}"
    diff = (out - ref).abs().max().item()
    assert diff < 1e-10, f"非方形输入下差异 {diff:.3e}"


# ------------------------------------------------------------ 5. 不修改输入

def test_inputs_not_mutated():
    B, H, L, D = 2, 4, 8, 8
    q, k, v = _rand(B, H, L, D), _rand(B, H, L, D), _rand(B, H, L, D)
    q0, k0, v0 = q.clone(), k.clone(), v.clone()

    scaled_dot_product_attention(q, k, v, torch.tril(torch.ones(L, L, dtype=torch.bool)))

    assert torch.equal(q, q0) and torch.equal(k, k0) and torch.equal(v, v0), \
        "函数不应原地修改输入，检查是否用了 scores.masked_fill_ 这类原地操作"
