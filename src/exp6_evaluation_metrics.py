"""
Experiment 6: Validation of Evaluation Metrics, Cross-Validation, and
Hyperparameter Search Procedures.

Validates:
  - Classification metrics: accuracy_score, classification_report, confusion_matrix
  - Regression metrics: MAE, MSE, R-squared
  - Clustering metrics: adjusted_rand_score, homogeneity_score, v_measure_score
  - Cross-validation: cross_val_score
  - Grid search: GridSearchCV
  - Randomized search: RandomizedSearchCV(n_iter=8, random_state=5)

OCR Reconstruction Log (evaluation-specific):
  classification_reports → classification_report
  confusion_metric       → confusion_matrix
  GridSearch(X           → GridSearchCV
  RandomizedSearch(X     → RandomizedSearchCV
  n_iter=8, random_state=5 → preserved exactly (high confidence)
  cv argument (corrupted) → cv=5 (inferred; logged)

# Using scikit-learn metrics and model_selection — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, make_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    homogeneity_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    v_measure_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# OCR Reconstruction Log
# ---------------------------------------------------------------------------

EVALUATION_OCR_LOG: list[dict[str, str]] = [
    {
        "literal_ocr_token": "classification_reports",
        "interpreted_object": "classification_report",
        "confidence": "high",
        "rationale": "Trailing 's' is OCR artifact; standard sklearn function.",
    },
    {
        "literal_ocr_token": "confusion_metric",
        "interpreted_object": "confusion_matrix",
        "confidence": "high",
        "rationale": "'metric' → 'matrix'; common OCR substitution.",
    },
    {
        "literal_ocr_token": "GridSearch(X",
        "interpreted_object": "GridSearchCV",
        "confidence": "high",
        "rationale": "Truncated token; 'CV' suffix standard for sklearn search.",
    },
    {
        "literal_ocr_token": "RandomizedSearch(X",
        "interpreted_object": "RandomizedSearchCV",
        "confidence": "high",
        "rationale": "Truncated token; 'CV' suffix standard for sklearn search.",
    },
    {
        "literal_ocr_token": "n_iter=8",
        "interpreted_object": "n_iter=8",
        "confidence": "high",
        "rationale": "Directly readable from source.",
    },
    {
        "literal_ocr_token": "random_state=5",
        "interpreted_object": "random_state=5",
        "confidence": "high",
        "rationale": "Directly readable from source.",
    },
    {
        "literal_ocr_token": "cv argument (corrupted)",
        "interpreted_object": "cv=5",
        "confidence": "medium",
        "rationale": "cv=5 is the sklearn default and most common choice; source text corrupted.",
    },
    {
        "literal_ocr_token": "parameter grid (corrupted)",
        "interpreted_object": "{'n_neighbors': [3, 5, 7, 9, 11]}",
        "confidence": "medium",
        "rationale": "Search space reconstructed for KNN; source grid not recoverable.",
    },
]


# ---------------------------------------------------------------------------
# Block 1: Classification Metrics
# ---------------------------------------------------------------------------

def run_classification_metrics(random_state: int = 32) -> dict[str, Any]:
    """
    Compute accuracy_score, classification_report, and confusion_matrix
    on Iris with KNN classifier.

    Parameters
    ----------
    random_state : seed for train_test_split

    Returns
    -------
    dict with all classification metric outputs
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = KNeighborsClassifier(n_neighbors=5)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    acc_metric = accuracy_score(y_test, y_pred)
    acc_score = clf.score(X_test_s, y_test)
    report = classification_report(y_test, y_pred, target_names=iris.target_names)
    cm = confusion_matrix(y_test, y_pred)

    assert abs(acc_metric - acc_score) < 1e-10, "accuracy_score and score() disagree"
    assert 0.0 <= acc_metric <= 1.0

    return {
        "block": "classification_metrics",
        "estimator": "KNeighborsClassifier(n_neighbors=5)",
        "dataset": "Iris",
        "accuracy_score": float(acc_metric),
        "classifier_score": float(acc_score),
        "scores_agree": bool(abs(acc_metric - acc_score) < 1e-10),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block 2: Regression Metrics
# ---------------------------------------------------------------------------

def run_regression_metrics(random_state: int = 0) -> dict[str, Any]:
    """
    Compute MAE, MSE, and R-squared on a synthetic regression dataset.

    Parameters
    ----------
    random_state : seed for data generation and split

    Returns
    -------
    dict with regression metric outputs
    """
    X, y = make_regression(
        n_samples=200, n_features=10, noise=20.0, random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state
    )

    reg = LinearRegression()
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    assert np.isfinite([mae, mse, r2]).all()
    assert mae >= 0.0
    assert mse >= 0.0

    return {
        "block": "regression_metrics",
        "estimator": "LinearRegression",
        "dataset": "synthetic make_regression",
        "mae": float(mae),
        "mse": float(mse),
        "r2": float(r2),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block 3: Clustering Metrics
# ---------------------------------------------------------------------------

def run_clustering_metrics(random_state: int = 8) -> dict[str, Any]:
    """
    Compute adjusted_rand_score, homogeneity_score, and v_measure_score
    for KMeans on Iris with true labels used only for external evaluation.

    Parameters
    ----------
    random_state : seed for KMeans

    Returns
    -------
    dict with clustering metric outputs
    """
    iris = load_iris()
    X, y_true = iris.data, iris.target

    km = KMeans(n_clusters=3, random_state=random_state, n_init="auto")
    labels = km.fit_predict(X)

    ari = adjusted_rand_score(y_true, labels)
    hom = homogeneity_score(y_true, labels)
    vms = v_measure_score(y_true, labels)

    assert -1.0 <= ari <= 1.0
    assert 0.0 <= hom <= 1.0
    assert 0.0 <= vms <= 1.0

    return {
        "block": "clustering_metrics",
        "estimator": "KMeans(n_clusters=3)",
        "dataset": "Iris",
        "adjusted_rand_score": float(ari),
        "homogeneity_score": float(hom),
        "v_measure_score": float(vms),
        "note": "True labels used only for external evaluation, not for fitting.",
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block 4: Cross-Validation
# ---------------------------------------------------------------------------

def run_cross_validation(cv: int = 5, random_state: int = 32) -> dict[str, Any]:
    """
    Run cross_val_score on Iris with KNN classifier.

    cv=5 is inferred (OCR text corrupted); logged as medium confidence.

    Parameters
    ----------
    cv           : number of folds (5 inferred from OCR)
    random_state : seed for data scaling (no effect on CV fold assignment here)

    Returns
    -------
    dict with fold scores, mean, and std
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = KNeighborsClassifier(n_neighbors=5)
    fold_scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring="accuracy")

    mean_score = float(fold_scores.mean())
    std_score = float(fold_scores.std())

    assert len(fold_scores) == cv
    assert all(0.0 <= s <= 1.0 for s in fold_scores)

    return {
        "block": "cross_validation",
        "estimator": "KNeighborsClassifier(n_neighbors=5)",
        "dataset": "Iris",
        "cv": cv,
        "cv_provenance": "inferred (OCR text corrupted); cv=5 is sklearn default",
        "fold_scores": fold_scores.tolist(),
        "mean_score": mean_score,
        "std_score": std_score,
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block 5: Grid Search
# ---------------------------------------------------------------------------

def run_grid_search(random_state: int = 32) -> dict[str, Any]:
    """
    Run GridSearchCV on Iris with KNN classifier.

    Parameter grid is reconstructed (OCR source not recoverable); logged.

    Parameters
    ----------
    random_state : seed for train_test_split

    Returns
    -------
    dict with best params, best score, and best estimator info
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Reconstructed parameter grid (source grid not recoverable from OCR)
    param_grid = {"n_neighbors": [3, 5, 7, 9, 11]}

    gs = GridSearchCV(
        KNeighborsClassifier(),
        param_grid,
        cv=5,
        scoring="accuracy",
    )
    gs.fit(X_train_s, y_train)

    best_score_test = gs.best_estimator_.score(X_test_s, y_test)

    assert 0.0 <= gs.best_score_ <= 1.0
    assert gs.best_params_["n_neighbors"] in param_grid["n_neighbors"]

    return {
        "block": "grid_search",
        "estimator": "KNeighborsClassifier",
        "dataset": "Iris",
        "param_grid": param_grid,
        "param_grid_provenance": "reconstructed (OCR source not recoverable)",
        "best_params": gs.best_params_,
        "best_cv_score": float(gs.best_score_),
        "best_estimator_test_score": float(best_score_test),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block 6: Randomized Search
# ---------------------------------------------------------------------------

def run_randomized_search(
    n_iter: int = 8, random_state: int = 5
) -> dict[str, Any]:
    """
    Run RandomizedSearchCV on Iris with KNN classifier.

    n_iter=8 and random_state=5 are preserved exactly from OCR source.
    Parameter distribution is reconstructed (OCR source not recoverable).

    Parameters
    ----------
    n_iter       : number of parameter settings sampled (8 from OCR)
    random_state : seed for search (5 from OCR)

    Returns
    -------
    dict with best params, best score, and best estimator info
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=32
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Reconstructed parameter distribution (source not recoverable from OCR)
    param_distributions = {"n_neighbors": list(range(1, 21))}

    rs = RandomizedSearchCV(
        KNeighborsClassifier(),
        param_distributions,
        n_iter=n_iter,
        cv=5,
        scoring="accuracy",
        random_state=random_state,
    )
    rs.fit(X_train_s, y_train)

    best_score_test = rs.best_estimator_.score(X_test_s, y_test)

    assert 0.0 <= rs.best_score_ <= 1.0
    assert rs.best_params_["n_neighbors"] in param_distributions["n_neighbors"]

    return {
        "block": "randomized_search",
        "estimator": "KNeighborsClassifier",
        "dataset": "Iris",
        "n_iter": n_iter,
        "random_state": random_state,
        "param_distributions": {"n_neighbors": "range(1, 21)"},
        "param_distributions_provenance": "reconstructed (OCR source not recoverable)",
        "best_params": rs.best_params_,
        "best_cv_score": float(rs.best_score_),
        "best_estimator_test_score": float(best_score_test),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------

def run_evaluation_validation() -> dict[str, Any]:
    """
    Run all evaluation and model-selection validation blocks.

    Returns
    -------
    dict with individual block results, OCR log, and summary
    """
    blocks = [
        ("classification_metrics", run_classification_metrics),
        ("regression_metrics", run_regression_metrics),
        ("clustering_metrics", run_clustering_metrics),
        ("cross_validation", run_cross_validation),
        ("grid_search", run_grid_search),
        ("randomized_search", run_randomized_search),
    ]

    results: dict[str, Any] = {}
    for name, fn in blocks:
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"block": name, "status": "FAIL", "error": str(exc)}

    n_pass = sum(1 for v in results.values() if v.get("status") == "PASS")
    n_fail = sum(1 for v in results.values() if v.get("status") == "FAIL")

    return {
        "block_results": results,
        "ocr_reconstruction_log": EVALUATION_OCR_LOG,
        "summary": {
            "total_blocks": len(blocks),
            "passed": n_pass,
            "failed": n_fail,
        },
        "discrepancy_report": {
            "directly_readable": [
                "n_iter=8 (RandomizedSearchCV)",
                "random_state=5 (RandomizedSearchCV)",
                "classification_report",
                "confusion_matrix",
                "GridSearchCV",
                "RandomizedSearchCV",
            ],
            "inferred_for_operational_completeness": [
                "cv=5 (cross-validation folds)",
                "param_grid for GridSearchCV",
                "param_distributions for RandomizedSearchCV",
            ],
        },
    }


# ---------------------------------------------------------------------------
# Save Outputs
# ---------------------------------------------------------------------------

def save_results(results: dict[str, Any], output_dir: str | Path = "results") -> None:
    """
    Persist experiment 6 results to JSON.

    Parameters
    ----------
    results    : dict returned by run_evaluation_validation()
    output_dir : directory path for output files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    serialisable = json.loads(json.dumps(results, default=str))
    with open(out / "exp6_results.json", "w") as f:
        json.dump(serialisable, f, indent=2)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_evaluation_validation()
    save_results(results)
    print(f"Blocks passed: {results['summary']['passed']} / {results['summary']['total_blocks']}")
    for name, block in results["block_results"].items():
        status = block.get("status", "UNKNOWN")
        print(f"  [{status}] {name}")
        if name == "classification_metrics":
            print(f"    accuracy: {block.get('accuracy_score', 'N/A'):.4f}")
        elif name == "regression_metrics":
            print(f"    R2: {block.get('r2', 'N/A'):.4f}")
        elif name == "cross_validation":
            print(f"    CV mean: {block.get('mean_score', 'N/A'):.4f} ± {block.get('std_score', 'N/A'):.4f}")
        elif name in ("grid_search", "randomized_search"):
            print(f"    best_params: {block.get('best_params')}, best_cv_score: {block.get('best_cv_score', 'N/A'):.4f}")
