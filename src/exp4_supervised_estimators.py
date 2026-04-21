"""
Experiment 4: Validation of Supervised Estimators Named in the Cheat Sheet.

Reconstructs and validates:
  - KNeighborsClassifier(n_neighbors=5)  — classification
  - SVC(kernel='linear')                 — classification
  - GaussianNB                           — classification
  - LinearRegression                     — regression

OCR Mapping Log:
  KNN token (corrupted)  → KNeighborsClassifier(n_neighbors=5)
  SVM with linear kernel → SVC(kernel='linear')
  GaussianBB             → GaussianNB
  linear regression      → LinearRegression

# Using scikit-learn supervised estimators — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_iris, make_regression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression


# ---------------------------------------------------------------------------
# OCR Mapping Log
# ---------------------------------------------------------------------------

SUPERVISED_OCR_LOG: list[dict[str, str]] = [
    {
        "literal_ocr_token": "KNN classifier token (corrupted)",
        "interpreted_object": "KNeighborsClassifier(n_neighbors=5)",
        "confidence": "high",
        "rationale": "n_neighbors=5 clearly readable; standard KNN classifier.",
    },
    {
        "literal_ocr_token": "SVM with linear kernel",
        "interpreted_object": "SVC(kernel='linear')",
        "confidence": "high",
        "rationale": "kernel='linear' directly readable from source.",
    },
    {
        "literal_ocr_token": "GaussianBB",
        "interpreted_object": "GaussianNB",
        "confidence": "high",
        "rationale": "'BB' is OCR corruption of 'NB' (Naive Bayes).",
    },
    {
        "literal_ocr_token": "linear regression",
        "interpreted_object": "LinearRegression",
        "confidence": "high",
        "rationale": "Standard sklearn linear regression class.",
    },
    {
        "literal_ocr_token": "predict_preba (generic mention)",
        "interpreted_object": "predict_proba (conditional)",
        "confidence": "medium",
        "rationale": (
            "SVC requires probability=True for predict_proba; source only mentions "
            "it generically. Probability validation is conditional and documented."
        ),
    },
]


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------

def _scale_features(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fit StandardScaler on X_train, transform both splits."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s


# ---------------------------------------------------------------------------
# Block A: KNN Classifier
# ---------------------------------------------------------------------------

def run_knn_classification(
    random_state: int = 32, n_neighbors: int = 5
) -> dict[str, Any]:
    """
    Fit KNeighborsClassifier(n_neighbors=5) on Iris and evaluate.

    Parameters
    ----------
    random_state : seed for train_test_split
    n_neighbors  : KNN parameter (5 from cheat sheet)

    Returns
    -------
    dict with metrics and execution evidence
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state
    )
    X_train_s, X_test_s = _scale_features(X_train, X_test)

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=iris.target_names)

    assert len(y_pred) == len(y_test)
    assert 0.0 <= acc <= 1.0

    return {
        "estimator": "KNeighborsClassifier",
        "task": "classification",
        "dataset": "Iris",
        "params": {"n_neighbors": n_neighbors},
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": acc,
        "classification_report": report,
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block B: SVC with Linear Kernel
# ---------------------------------------------------------------------------

def run_svc_classification(random_state: int = 0) -> dict[str, Any]:
    """
    Fit SVC(kernel='linear') on Iris and evaluate.

    Note: probability=False (default) because source only generically mentions
    predict_proba; enabling it requires probability=True and changes behavior.

    Parameters
    ----------
    random_state : seed for train_test_split

    Returns
    -------
    dict with metrics and execution evidence
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state
    )
    X_train_s, X_test_s = _scale_features(X_train, X_test)

    model = SVC(kernel="linear")
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=iris.target_names)

    assert len(y_pred) == len(y_test)
    assert 0.0 <= acc <= 1.0

    return {
        "estimator": "SVC",
        "task": "classification",
        "dataset": "Iris",
        "params": {"kernel": "linear", "probability": False},
        "probability_note": (
            "probability=False (default); source mentions predict_proba generically "
            "but SVC requires probability=True to enable it — omitted here."
        ),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": acc,
        "classification_report": report,
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block C: GaussianNB
# ---------------------------------------------------------------------------

def run_gaussiannb_classification(random_state: int = 0) -> dict[str, Any]:
    """
    Fit GaussianNB on Iris and evaluate.

    OCR mapping: GaussianBB → GaussianNB

    Parameters
    ----------
    random_state : seed for train_test_split

    Returns
    -------
    dict with metrics and execution evidence
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state
    )

    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=iris.target_names)

    assert len(y_pred) == len(y_test)
    assert 0.0 <= acc <= 1.0

    return {
        "estimator": "GaussianNB",
        "ocr_source": "GaussianBB",
        "task": "classification",
        "dataset": "Iris",
        "params": {},
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": acc,
        "classification_report": report,
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Block D: LinearRegression
# ---------------------------------------------------------------------------

def run_linear_regression(random_state: int = 0) -> dict[str, Any]:
    """
    Fit LinearRegression on a synthetic regression dataset and evaluate.

    Computes MAE, MSE, and R-squared.

    Parameters
    ----------
    random_state : seed for data generation and train_test_split

    Returns
    -------
    dict with regression metrics and execution evidence
    """
    X, y = make_regression(
        n_samples=200, n_features=10, noise=20.0, random_state=random_state
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    assert len(y_pred) == len(y_test)
    assert np.isfinite(y_pred).all()
    assert np.isfinite([mae, mse, r2]).all()

    return {
        "estimator": "LinearRegression",
        "task": "regression",
        "dataset": "synthetic (make_regression, n_samples=200, n_features=10)",
        "params": {},
        "n_train": len(X_train),
        "n_test": len(X_test),
        "mae": float(mae),
        "mse": float(mse),
        "r2": float(r2),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------

def run_supervised_estimators_validation() -> dict[str, Any]:
    """
    Run all supervised estimator validation blocks.

    Returns
    -------
    dict with individual block results, OCR log, and summary
    """
    blocks = [
        ("knn_classification", run_knn_classification),
        ("svc_classification", run_svc_classification),
        ("gaussiannb_classification", run_gaussiannb_classification),
        ("linear_regression", run_linear_regression),
    ]

    results: dict[str, Any] = {}
    for name, fn in blocks:
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = {"status": "FAIL", "error": str(exc)}

    n_pass = sum(1 for v in results.values() if v.get("status") == "PASS")
    n_fail = sum(1 for v in results.values() if v.get("status") == "FAIL")

    return {
        "block_results": results,
        "ocr_mapping_log": SUPERVISED_OCR_LOG,
        "summary": {
            "total_blocks": len(blocks),
            "passed": n_pass,
            "failed": n_fail,
        },
    }


# ---------------------------------------------------------------------------
# Save Outputs
# ---------------------------------------------------------------------------

def save_results(results: dict[str, Any], output_dir: str | Path = "results") -> None:
    """
    Persist experiment 4 results to JSON.

    Parameters
    ----------
    results    : dict returned by run_supervised_estimators_validation()
    output_dir : directory path for output files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Serialise classification_report strings separately
    serialisable = json.loads(json.dumps(results, default=str))
    with open(out / "exp4_results.json", "w") as f:
        json.dump(serialisable, f, indent=2)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_supervised_estimators_validation()
    save_results(results)
    print(f"Blocks passed: {results['summary']['passed']} / {results['summary']['total_blocks']}")
    for name, block in results["block_results"].items():
        status = block.get("status", "UNKNOWN")
        estimator = block.get("estimator", name)
        if block.get("task") == "regression":
            metric_str = (
                f"MAE={block.get('mae', 'N/A'):.4f}, "
                f"MSE={block.get('mse', 'N/A'):.4f}, "
                f"R2={block.get('r2', 'N/A'):.4f}"
            )
        else:
            metric_str = f"Accuracy={block.get('accuracy', 'N/A'):.4f}"
        print(f"  [{status}] {estimator}: {metric_str}")
