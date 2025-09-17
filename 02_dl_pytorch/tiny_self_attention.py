"""Tiny self-attention demo in pure PyTorch.
Graceful fallback if torch is missing.

Run:
    python 02_dl_pytorch/tiny_self_attention.py
"""
from __future__ import annotations
import sys

try:
    import torch
    import torch.nn as nn
except Exception:
    print("PyTorch not installed. Please install via optional-requirements.txt or see https://pytorch.org.")
    sys.exit(0)


class TinySelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)

    def forward(self, x):  # x: (B, T, D)
        B, T, D = x.shape
        qkv = self.qkv(x)  # (B, T, 3D)
        q, k, v = qkv.chunk(3, dim=-1)
        # reshape to heads
        def split(z):
            return z.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, Dh)
        q, k, v = map(split, (q, k, v))
        att = (q @ k.transpose(-1, -2)) / (self.d_head ** 0.5)
        att = att.softmax(dim=-1)
        out = att @ v  # (B, H, T, Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o(out)


def demo():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)
    sa = TinySelfAttention(d_model=16, n_heads=4)
    y = sa(x)
    print("output shape:", y.shape)


if __name__ == "__main__":
    demo()
