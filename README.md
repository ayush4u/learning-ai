# Machine Learning & Deep Learning — A Practical, Math-First Path

Welcome! This is a hands-on, example-rich, Python-based learning path designed like a book. It balances mathematical intuition with practical coding, so you understand not just how to use tools—but why they work.

If you follow the chapters in order, you’ll build a deep mental model from first principles (vectors, gradients, optimization) to modern ML/DL (regularization, cross-validation, self-attention), with polished code you can run locally.

## Who is this for?
- Learners who want a rigorous but approachable path.
- Practitioners seeking strong math intuition and clean reference implementations.
- Teams who want a self-contained, reproducible ML/DL curriculum.

## Chapters (recommended order)
1. `00_foundations` — Math you actually use: linear algebra, calculus (finite differences), probability, and optimization basics.
2. `01_ml_core` — Core algorithms from scratch: linear/logistic regression, kNN, PCA, k-means, and model evaluation.
3. `02_dl_pytorch` — Deep learning with PyTorch: tensors and autograd, a compact MLP example, and a tiny self-attention demo.
4. `03_projects` — End-to-end mini-projects to connect the dots.

Cross-cutting utilities live in `utils/` and small scripts in `scripts/` help you set up the environment and run examples.

## Quickstart (Windows PowerShell)
1) Create a virtual environment and install core dependencies.

```powershell
# From the repo root or the learning_concepts folder
cd "c:/Just_Code/Sanga/learning_concepts"

# Create venv and install minimal requirements (NumPy, matplotlib, scikit-learn)
./scripts/setup.ps1
```

2) Run any example directly with Python, e.g., foundations linear algebra demo:

```powershell
# After the venv is created, activation is not required for these scripts
python .\00_foundations\linear_algebra.py
```

3) Deep learning (PyTorch) is optional. If you want PyTorch examples:

```powershell
# Install optional deep learning dependencies (PyTorch, torchvision)
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -InstallOptional
```

If PyTorch isn’t available, DL scripts will either skip gracefully or provide guidance.

## Run helper
You can also use the helper to run modules:

```powershell
# Example: run k-means scratch demo
./scripts/run.ps1 01_ml_core.kmeans_scratch
```

## Structure
- `00_foundations/` — Math-first code and notes.
- `01_ml_core/` — Classic ML algorithms from scratch + sklearn usage.
- `02_dl_pytorch/` — PyTorch-based tutorials (optional install).
- `03_projects/` — Mini end-to-end projects.
- `utils/` — Shared utilities: metrics, plotting, math tools, data helpers.
- `datasets/` — Local data storage (ignored by git except placeholder).
- `scripts/` — Setup/run scripts for PowerShell.

## Guiding principles
- Math-first, code-second, intuition always.
- Clean APIs and reproducible results.
- Minimal external dependencies; opt-in for heavy ones.
- Clear docstrings and inline comments.

## Contributing and roadmap
See `ROADMAP.md` for planned additions. PRs welcome once this goes on GitHub.

---
This content is designed to be a reference you’ll keep coming back to—both to recall the math and to copy/paste robust, well-commented code into your projects.
