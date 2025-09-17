"""Linear algebra essentials with runnable demos.

Run:
    python 00_foundations/linear_algebra.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils import math_tools
from utils.plotting import set_mpl_style, plt


def demo_norms_projections() -> None:
    set_mpl_style()
    rng = np.random.default_rng(0)
    v = rng.normal(size=2)
    u = np.array([2.0, 1.0])
    u_hat = u / np.linalg.norm(u)
    proj = np.dot(v, u_hat) * u_hat

    print("v:", v)
    print("u:", u)
    print("projection of v onto u:", proj)

    # Plot
    fig, ax = plt.subplots()
    ax.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1, color='C0', label='v')
    ax.quiver(0, 0, u[0], u[1], angles='xy', scale_units='xy', scale=1, color='C1', label='u')
    ax.quiver(0, 0, proj[0], proj[1], angles='xy', scale_units='xy', scale=1, color='C2', label='proj_v_on_u')
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('Projection and vectors')
    plt.show()


def demo_least_squares() -> None:
    set_mpl_style()
    rng = np.random.default_rng(1)
    X = np.linspace(0, 1, 40)
    y = 2.5 * X + 0.3 + 0.1 * rng.normal(size=X.shape)

    # Closed-form w for y ~ a x + b using normal equations
    A = np.c_[X, np.ones_like(X)]
    w, *_ = np.linalg.lstsq(A, y, rcond=None)

    print("Estimated slope and intercept:", w)

    xx = np.linspace(0, 1, 100)
    yy = w[0] * xx + w[1]

    set_mpl_style(); fig, ax = plt.subplots()
    ax.scatter(X, y, s=20, label='data')
    ax.plot(xx, yy, 'r-', label='least squares fit')
    ax.legend(); ax.set_title('Least Squares Fit')
    plt.show()


if __name__ == "__main__":
    demo_norms_projections()
    demo_least_squares()
