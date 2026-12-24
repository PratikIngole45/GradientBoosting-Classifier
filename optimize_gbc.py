"""Optimize a GradientBoostingClassifier on the Breast Cancer dataset."""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split


def evaluate_model(model, X_test, y_test, label: str) -> dict:
    """Evaluate a fitted classifier on the test set and print metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "report": classification_report(y_test, y_pred, digits=4),
    }

    print(f"\n=== {label} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")
    print(f"ROC AUC  : {metrics['roc_auc']:.4f}")
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])
    print("Classification Report:")
    print(metrics["report"])
    return metrics


def main() -> None:
    # Step 1: Load and split the Breast Cancer dataset
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Dataset shape: {X.shape}")
    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

    # Baseline model with default hyperparameters for comparison
    baseline_model = GradientBoostingClassifier(random_state=42)
    baseline_cv_scores = cross_val_score(
        baseline_model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=1
    )
    baseline_model.fit(X_train, y_train)
    baseline_metrics = evaluate_model(
        baseline_model, X_test, y_test, "Baseline (Default Parameters)"
    )
    print(f"Baseline 5-fold CV Accuracy: {baseline_cv_scores.mean():.4f} (+/- {baseline_cv_scores.std():.4f})")

    # Step 2: Define a parameter grid for n_estimators, learning_rate, and max_depth
    param_grid = {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [2, 3, 4],
    }

    # Step 3: Execute GridSearchCV with 5-fold cross-validation
    grid_search = GridSearchCV(
        estimator=GradientBoostingClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=1,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    print("\n=== GridSearchCV Results ===")
    print(f"Best Parameters     : {grid_search.best_params_}")
    print(f"Best 5-fold CV Score: {grid_search.best_score_:.4f}")

    # Step 4: Train the model with the best parameters on the full training set
    best_model = GradientBoostingClassifier(
        random_state=42, **grid_search.best_params_
    )
    best_model.fit(X_train, y_train)

    # Step 5: Evaluate on the test set
    best_metrics = evaluate_model(
        best_model, X_test, y_test, "Optimized GradientBoostingClassifier"
    )

    print("\n=== Improvement Summary ===")
    print(
        f"CV Accuracy  : {baseline_cv_scores.mean():.4f} -> {grid_search.best_score_:.4f} "
        f"({grid_search.best_score_ - baseline_cv_scores.mean():+.4f})"
    )
    print(
        f"Test Accuracy: {baseline_metrics['accuracy']:.4f} -> {best_metrics['accuracy']:.4f} "
        f"({best_metrics['accuracy'] - baseline_metrics['accuracy']:+.4f})"
    )
    print(
        f"Test F1 Score: {baseline_metrics['f1']:.4f} -> {best_metrics['f1']:.4f} "
        f"({best_metrics['f1'] - baseline_metrics['f1']:+.4f})"
    )
    print(
        f"Test ROC AUC : {baseline_metrics['roc_auc']:.4f} -> {best_metrics['roc_auc']:.4f} "
        f"({best_metrics['roc_auc'] - baseline_metrics['roc_auc']:+.4f})"
    )


if __name__ == "__main__":
    main()
