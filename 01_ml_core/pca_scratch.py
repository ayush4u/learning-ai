"""Principal Component Analysis (PCA) from scratch using SVD.

Run:
    python 01_ml_core/pca_scratch.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.plotting import set_mpl_style, plt


def pca(X: np.ndarray, k: int):
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comps = Vt[:k]
    Z = Xc @ comps.T
    return Z, comps


def demo():
    set_mpl_style()
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2*np.pi, 200)
    x1 = 2*np.cos(t) + 0.2*rng.normal(size=t.size)
    x2 = 0.5*np.sin(t) + 0.2*rng.normal(size=t.size)
    X = np.c_[x1 + x2, x1 - x2]

    Z, comps = pca(X, k=2)
    print("Components shape:", comps.shape)

    fig, ax = plt.subplots(1, 2, figsize=(10,4))
    ax[0].scatter(X[:,0], X[:,1], s=12)
    ax[0].set_title('Original space')
    ax[1].scatter(Z[:,0], Z[:,1], s=12)
    ax[1].set_title('PCA space')
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    demo()
