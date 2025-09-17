"""Data helpers for synthetic datasets used across examples."""
from __future__ import annotations
import numpy as np


def make_toy_blobs(n_samples: int = 300, centers: int = 3, cluster_std: float = 1.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, centers, endpoint=False)
    radii = 5 * np.ones(centers)
    centers_xy = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
    X = []
    y = []
    for i in range(centers):
        pts = centers_xy[i] + cluster_std * rng.standard_normal(size=(n_samples // centers, 2))
        X.append(pts)
        y.append(np.full((pts.shape[0],), i))
    X = np.concatenate(X, axis=0)
    y = np.concatenate(y, axis=0)
    idx = rng.permutation(X.shape[0])
    return X[idx], y[idx]
