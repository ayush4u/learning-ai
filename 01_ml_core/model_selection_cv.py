"""Model selection and cross-validation with scikit-learn.

Run:
    python 01_ml_core/model_selection_cv.py
"""
from __future__ import annotations
import numpy as np
# Make 'utils' importable when running this file directly
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer


def demo():
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000))
    ])

    grid = {'clf__C': [0.01, 0.1, 1.0, 10.0], 'clf__penalty': ['l2']}
    cv = GridSearchCV(pipe, grid, cv=5, n_jobs=-1)
    cv.fit(X_train, y_train)

    print("Best params:", cv.best_params_)
    print("Train acc:", cv.score(X_train, y_train))
    print("Test acc:", cv.score(X_test, y_test))


if __name__ == "__main__":
    demo()
