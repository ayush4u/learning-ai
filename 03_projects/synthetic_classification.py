"""End-to-end classification on synthetic blobs using sklearn pipeline.

Run:
    python 03_projects/synthetic_classification.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from utils.metrics import accuracy, precision_recall_f1


def make_blobs(n=600, centers=3, seed=0):
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2*np.pi, centers, endpoint=False)
    centers_xy = np.stack([5*np.cos(angles), 5*np.sin(angles)], axis=1)
    X = []; y = []
    for i in range(centers):
        pts = centers_xy[i] + 0.9 * rng.normal(size=(n//centers, 2))
        X.append(pts); y.append(np.full((pts.shape[0],), i))
    X = np.concatenate(X, axis=0); y = np.concatenate(y, axis=0)
    idx = rng.permutation(X.shape[0])
    return X[idx], y[idx]


def demo():
    X, y = make_blobs(n=600, centers=2, seed=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    pipe.fit(Xtr, ytr)
    yhat = pipe.predict(Xte)
    acc = accuracy(yte, yhat)
    p, r, f1 = precision_recall_f1(yte, yhat, positive=1)
    print(f"acc={acc:.3f} precision={p:.3f} recall={r:.3f} f1={f1:.3f}")


if __name__ == "__main__":
    demo()
