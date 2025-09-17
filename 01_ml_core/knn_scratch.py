"""k-Nearest Neighbors from scratch.

Run:
    python 01_ml_core/knn_scratch.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.plotting import set_mpl_style, plt
from utils.metrics import accuracy


def knn_predict(X_train, y_train, X_test, k=5):
    y_pred = []
    for x in X_test:
        dists = np.linalg.norm(X_train - x, axis=1)
        nn_idx = np.argsort(dists)[:k]
        votes, counts = np.unique(y_train[nn_idx], return_counts=True)
        y_pred.append(votes[np.argmax(counts)])
    return np.array(y_pred)


def demo():
    set_mpl_style()
    rng = np.random.default_rng(0)
    n = 300
    X0 = rng.normal(loc=[-1.0, 0.0], scale=0.9, size=(n//2, 2))
    X1 = rng.normal(loc=[1.2, 0.2], scale=0.9, size=(n//2, 2))
    X = np.vstack([X0, X1]); y = np.r_[np.zeros(n//2, dtype=int), np.ones(n//2, dtype=int)]

    idx = rng.permutation(n)
    train = idx[:200]; test = idx[200:]
    yhat = knn_predict(X[train], y[train], X[test], k=7)
    print("Test acc:", accuracy(y[test], yhat))

    # Visualize decision regions
    xs = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 200)
    ys = np.linspace(X[:,1].min()-1, X[:,1].max()+1, 200)
    XX, YY = np.meshgrid(xs, ys)
    grid = np.c_[XX.ravel(), YY.ravel()]
    Z = knn_predict(X[train], y[train], grid, k=7).reshape(XX.shape)

    fig, ax = plt.subplots()
    ax.contourf(XX, YY, Z, levels=[-0.5,0.5,1.5], alpha=0.15, colors=['C0','C1'])
    ax.scatter(X0[:,0], X0[:,1], s=12, label='class 0')
    ax.scatter(X1[:,0], X1[:,1], s=12, label='class 1')
    ax.legend(); ax.set_title('kNN (scratch)')
    plt.show()


if __name__ == "__main__":
    demo()
