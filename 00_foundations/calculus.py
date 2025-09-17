"""Calculus essentials — numerical gradients and loss surfaces.

Run:
    python 00_foundations/calculus.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.math_tools import finite_diff_grad
from utils.plotting import set_mpl_style, plt


def rosenbrock(x: np.ndarray) -> float:
    # Classic non-convex test function
    a, b = 1.0, 100.0
    return (a - x[0]) ** 2 + b * (x[1] - x[0] ** 2) ** 2


def demo_numerical_gradient() -> None:
    x0 = np.array([-1.2, 1.0])
    g = finite_diff_grad(rosenbrock, x0)
    print("x0:", x0, "gradient:", g)


def demo_contour() -> None:
    set_mpl_style()
    xs = np.linspace(-2, 2, 200)
    ys = np.linspace(-1, 3, 200)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = (1 - XX) ** 2 + 100 * (YY - XX ** 2) ** 2

    fig, ax = plt.subplots()
    cs = ax.contour(XX, YY, ZZ, levels=30)
    ax.clabel(cs, inline=True, fontsize=8)
    ax.set_title('Rosenbrock contours')
    plt.show()


if __name__ == "__main__":
    demo_numerical_gradient()
    demo_contour()
