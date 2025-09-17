# Roadmap

This roadmap outlines major additions planned for this learning path. Contributions are welcome.

## Near-term (Phase 1)
- Finish foundations with error analysis and numerical stability notes.
- Add regularization (L1/L2/Elastic Net) to linear/logistic regression from scratch.
- Add bias-variance demos and learning curves utilities.
- Add more metrics: PR AUC, ROC AUC, calibration.

## Mid-term (Phase 2)
- Decision trees and random forests from scratch (educational versions) + sklearn counterparts.
- SVM intuition + sklearn usage; hinge loss derivation.
- Gradient boosting intuition + lightweight examples with XGBoost/LightGBM (optional install).
- CNN introduction in PyTorch (MNIST/CIFAR-10) with data augmentation pipeline.
- RNN/Transformer basics: positional encodings, attention masks.

## Long-term (Phase 3)
- MLOps basics: experiment tracking, model packaging, simple FastAPI serving.
- Feature engineering playbook: scaling, encoding, target leakage pitfalls.
- Fairness and responsible AI: metrics and mitigation strategies.
- Advanced optimization: Adam, RMSProp, learning rate schedules, warmup.
- Tiny transformer pretraining on synthetic data; inference tricks.

## Quality bar
- Each concept has: intuition, math derivation (as needed), clean Python, and a runnable demo.
- Examples are small and fast to run locally (under a minute where possible).
- Heavy dependencies are optional; code fails gracefully with helpful messages.
