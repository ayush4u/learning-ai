"""Math tools used across examples: finite-difference gradients, normalization, etc."""
from __future__ import annotations
import numpy as np
from typing import Callable


def finite_diff_grad(f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute numerical gradient of scalar function f at point x using central differences.

    Parameters
    ----------
    f : Callable[[np.ndarray], float]
        Function mapping R^n -> R.
    x : np.ndarray
        Point where gradient is evaluated.
    eps : float
        Small step for finite differences.

    Returns
    -------
    np.ndarray
        Gradient vector with same shape as x.
    """
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        x_fwd = x.copy(); x_fwd[i] += eps
        x_bwd = x.copy(); x_bwd[i] -= eps
        grad[i] = (f(x_fwd) - f(x_bwd)) / (2 * eps)
    return grad
