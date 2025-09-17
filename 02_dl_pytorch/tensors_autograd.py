"""PyTorch tensors and autograd basics with graceful fallback if torch is missing.

Run:
    python 02_dl_pytorch/tensors_autograd.py
"""
from __future__ import annotations
import sys

try:
    import torch
except Exception as e:
    print("PyTorch not installed. Please install via optional-requirements.txt or see https://pytorch.org.")
    sys.exit(0)


def demo():
    x = torch.tensor([2.0, -3.0], requires_grad=True)
    y = (x ** 2).sum()
    y.backward()
    print("x:", x)
    print("y:", y.item())
    print("dy/dx:", x.grad)


if __name__ == "__main__":
    demo()
