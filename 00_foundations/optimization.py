"""Optimization essentials — gradient descent from scratch.

Run:
    python 00_foundations/optimization.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.math_tools import finite_diff_grad


def gradient_descent(f, x0, lr=0.01, steps=200):
    x = x0.astype(float).copy()
    hist = [x.copy()]
    for _ in range(steps):
        g = finite_diff_grad(f, x)
        x -= lr * g
        hist.append(x.copy())
    return np.array(hist)


def quad(x):
    return (x[0] - 3) ** 2 + (x[1] + 2) ** 2


def demo_gd():
    x0 = np.array([8.0, -8.0])
    path = gradient_descent(quad, x0, lr=0.1, steps=50)
    print("Final point:", path[-1])


if __name__ == "__main__":
    demo_gd()
