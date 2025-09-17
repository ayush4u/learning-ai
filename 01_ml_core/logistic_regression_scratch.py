"""Binary Logistic Regression from scratch with gradient descent.

Run:
    python 01_ml_core/logistic_regression_scratch.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.plotting import set_mpl_style, plt
from utils.metrics import accuracy, precision_recall_f1


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def add_bias(X):
    return np.c_[X, np.ones((X.shape[0], 1))]


def fit_logreg(X, y, lr=0.5, steps=200):
    A = add_bias(X)
    w = np.zeros(A.shape[1])
    for _ in range(steps):
        p = sigmoid(A @ w)
        grad = A.T @ (p - y) / y.size
        w -= lr * grad
    return w


def predict(X, w):
    p = sigmoid(add_bias(X) @ w)
    return (p >= 0.5).astype(int)


def demo():
    set_mpl_style()
    rng = np.random.default_rng(0)
    n = 200
    X0 = rng.normal(loc=[-1.2, 0.0], scale=0.8, size=(n//2, 2))
    X1 = rng.normal(loc=[1.2, 0.2], scale=0.8, size=(n//2, 2))
    X = np.vstack([X0, X1]); y = np.r_[np.zeros(n//2), np.ones(n//2)]

    w = fit_logreg(X, y)
    yhat = predict(X, w)
    acc = accuracy(y, yhat)
    p, r, f1 = precision_recall_f1(y, yhat)
    print(f"acc={acc:.3f} precision={p:.3f} recall={r:.3f} f1={f1:.3f}")

    # Plot decision boundary
    xs = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 200)
    ys = np.linspace(X[:,1].min()-1, X[:,1].max()+1, 200)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = sigmoid(add_bias(np.c_[XX.ravel(), YY.ravel()]) @ w).reshape(XX.shape)

    fig, ax = plt.subplots()
    ax.contourf(XX, YY, ZZ, levels=[0,0.5,1], alpha=0.2, colors=['C0','C1'])
    ax.scatter(X0[:,0], X0[:,1], s=14, label='class 0')
    ax.scatter(X1[:,0], X1[:,1], s=14, label='class 1')
    ax.legend(); ax.set_title('Logistic Regression (scratch)')
    plt.show()


if __name__ == "__main__":
    demo()
