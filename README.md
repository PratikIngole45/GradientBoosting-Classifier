# GradientBoostingClassifier Optimization on Breast Cancer Dataset

Hyperparameter tuning and evaluation of scikit-learn's `GradientBoostingClassifier` on the Breast Cancer Wisconsin (Diagnostic) dataset using 5-fold `GridSearchCV`.

## Overview

This project benchmarks a default `GradientBoostingClassifier` baseline against a grid-searched model across `n_estimators`, `learning_rate`, and `max_depth`, evaluating generalization via 5-fold cross-validation and held-out test metrics (Accuracy, F1 Score, ROC AUC, Confusion Matrix, and Classification Report).

## Project Structure

- `optimize_gbc.py` — End-to-end pipeline: data loading, stratified train/test split, baseline evaluation, 5-fold `GridSearchCV`, best-model training, and comparative evaluation.
- `summary.md` — Concise summary of the best parameters and observed improvements.
- `README.md` — Project documentation and usage guide.

## Methodology

1. **Dataset & Split:** `sklearn.datasets.load_breast_cancer()` (569 samples, 30 features) split 80/20 with stratification (`455` training, `114` test, `random_state=42`).
2. **Parameter Grid:**
   - `n_estimators`: `[50, 100, 200]`
   - `learning_rate`: `[0.01, 0.05, 0.1, 0.2]`
   - `max_depth`: `[2, 3, 4]`
3. **Cross-Validation:** 5-fold `GridSearchCV` optimizing `accuracy`.
4. **Best Parameters Found:**
   ```python
   {'learning_rate': 0.1, 'max_depth': 2, 'n_estimators': 200}
   ```

## Results

| Metric | Baseline (Default) | Optimized (`GridSearchCV`) | Change |
| :--- | :---: | :---: | :---: |
| 5-Fold CV Accuracy | `0.9560` | `0.9714` | `+0.0154` |
| Test Accuracy | `0.9561` | `0.9474` | `-0.0088` |
| Test F1 Score | `0.9660` | `0.9589` | `-0.0071` |
| Test ROC AUC | `0.9907` | `0.9914` | `+0.0007` |

## Getting Started

### Prerequisites

- Python 3.10+
- `scikit-learn`

### Run

```bash
python optimize_gbc.py
```
