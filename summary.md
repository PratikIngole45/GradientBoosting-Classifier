# GradientBoostingClassifier Optimization Summary (Breast Cancer Dataset)

## Setup
- **Dataset:** `sklearn.datasets.load_breast_cancer()` (569 samples, 30 features)
- **Split:** 80/20 stratified train/test split (`455` training samples, `114` test samples, `random_state=42`)
- **Parameter Grid:**
  - `n_estimators`: `[50, 100, 200]`
  - `learning_rate`: `[0.01, 0.05, 0.1, 0.2]`
  - `max_depth`: `[2, 3, 4]`
- **Cross-Validation:** 5-fold `GridSearchCV` optimizing `accuracy` (`random_state=42`)

## Best Parameters Found
- `learning_rate`: `0.1`
- `max_depth`: `2`
- `n_estimators`: `200`

## Baseline vs. Optimized Comparison

| Metric | Baseline (Default) | Optimized (`GridSearchCV`) | Change |
| :--- | :---: | :---: | :---: |
| 5-Fold CV Accuracy | `0.9560` | `0.9714` | `+0.0154` |
| Test Accuracy | `0.9561` | `0.9474` | `-0.0088` |
| Test F1 Score | `0.9660` | `0.9589` | `-0.0071` |
| Test ROC AUC | `0.9907` | `0.9914` | `+0.0007` |

## Summary of Improvements
1. **Cross-Validation Gain:** Tuning reduced tree depth from the default `max_depth=3` to `max_depth=2` while increasing `n_estimators` from `100` to `200` (with `learning_rate=0.1`), raising 5-fold CV accuracy on the training set from `0.9560` to `0.9714` (`+1.54` percentage points).
2. **Probability Ranking (ROC AUC):** On the held-out test set, ROC AUC improved slightly from `0.9907` to `0.9914` (`+0.0007`), indicating marginally better class separation across thresholds.
3. **Test Accuracy & F1 Trade-off:** Because the test set has only 114 samples, a single additional false negative for class 1 (benign: `71` -> `70` correct out of `72`, while class 0 malignant remained `38` out of `42`) shifted test accuracy by `-0.0088` (`0.9561` -> `0.9474`) and F1 by `-0.0071` (`0.9660` -> `0.9589`). Overall, the tuned shallower-tree ensemble generalized better across CV folds and achieved higher ROC AUC, with near-identical performance on the small test split.
