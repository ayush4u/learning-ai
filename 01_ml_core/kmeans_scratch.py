"""k-Means clustering from scratch with k-means++ init.

Run:
    python 01_ml_core/kmeans_scratch.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.plotting import set_mpl_style, plt
from utils.data import make_toy_blobs


def kmeans_pp_init(X, k, rng):
    n = X.shape[0]
    centers = [rng.integers(0, n)]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - X[centers][None, :, :]) ** 2).sum(axis=2), axis=1)
        probs = d2 / d2.sum()
        centers.append(rng.choice(n, p=probs))
    return np.array(centers)


def kmeans(X, k=3, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    centers_idx = kmeans_pp_init(X, k, rng)
    C = X[centers_idx]
    for _ in range(iters):
        dists = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        C_new = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        # Reinitialize empty clusters
        for i in range(k):
            if np.isnan(C_new[i]).any():
                C_new[i] = X[rng.integers(0, X.shape[0])]
        if np.allclose(C, C_new):
            break
        C = C_new
    return C, labels


def demo():
    set_mpl_style()
    X, y = make_toy_blobs(n_samples=360, centers=3, cluster_std=0.9, seed=1)
    C, labels = kmeans(X, k=3, iters=50, seed=2)

    fig, ax = plt.subplots()
    ax.scatter(X[:,0], X[:,1], c=labels, cmap='tab10', s=15)
    ax.scatter(C[:,0], C[:,1], c='black', s=80, marker='x', label='centers')
    ax.legend(); ax.set_title('k-Means (scratch)')
    plt.show()


if __name__ == "__main__":
    demo()
