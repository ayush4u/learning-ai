"""Linear regression from scratch using normal equations and gradient descent.

Run:
    python 01_ml_core/linear_regression_scratch.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.plotting import set_mpl_style, plt


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.c_[X, np.ones((X.shape[0], 1))]


def fit_normal_equations(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    A = add_bias(X)
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    return w


def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return add_bias(X) @ w


def demo() -> None:
    set_mpl_style()
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(80, 1))
    y = 3.0 * X[:, 0] - 0.5 + 0.2 * rng.normal(size=80)

    w = fit_normal_equations(X, y)
    print("Estimated [coef, bias]:", w)

    xs = np.linspace(0, 1, 100)[:, None]
    ys = predict(xs, w)

    fig, ax = plt.subplots()
    ax.scatter(X[:, 0], y, s=18, label='data')
    ax.plot(xs[:, 0], ys, 'r-', label='fit')
    ax.legend(); ax.set_title('Linear Regression (scratch)')
    plt.show()


if __name__ == "__main__":
    demo()
