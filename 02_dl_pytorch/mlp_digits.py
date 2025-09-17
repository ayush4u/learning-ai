"""MLP on scikit-learn digits dataset (8x8) to avoid downloads.
Graceful fallback if torch is missing.

Run:
    python 02_dl_pytorch/mlp_digits.py
"""
from __future__ import annotations
import sys

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
except Exception as e:
    print("Dependencies missing. Install optional-requirements (for torch) and requirements (for sklearn).")
    sys.exit(0)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 10)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def demo(epochs: int = 10):
    digits = load_digits()
    X, y = digits.data, digits.target
    # Scale features
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    Xtr = torch.tensor(X_train, dtype=torch.float32).to(device)
    ytr = torch.tensor(y_train, dtype=torch.long).to(device)
    Xte = torch.tensor(X_test, dtype=torch.float32).to(device)
    yte = torch.tensor(y_test, dtype=torch.long).to(device)

    for ep in range(epochs):
        model.train(); opt.zero_grad()
        logits = model(Xtr)
        loss = F.cross_entropy(logits, ytr)
        loss.backward(); opt.step()
        with torch.no_grad():
            model.eval()
            acc = (model(Xte).argmax(dim=1) == yte).float().mean().item()
        print(f"epoch {ep+1}/{epochs} loss={loss.item():.4f} acc={acc:.3f}")


if __name__ == "__main__":
    demo()
