"""
Experiment 1: End-to-End Reproduction of the Core Iris Classification Workflow
from the OCR-Degraded scikit-learn Cheat Sheet.

Reconstructs the canonical supervised learning pipeline:
  load data → split → scale (train only) → KNN fit → predict → accuracy

OCR Reconstruction Log (literal → interpreted):
  allearn          → sklearn
  train_best_split → train_test_split
  X_best           → X_test
  y_best           → y_test
  KNN token        → KNeighborsClassifier

# Using scikit-learn StandardScaler, train_test_split, KNeighborsClassifier
# — Context7 confirmed
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# OCR Reconstruction Log
# ---------------------------------------------------------------------------

OCR_RECONSTRUCTION_LOG: list[dict[str, str]] = [
    {
        "literal_ocr_token": "allearn",
        "interpreted_object": "sklearn",
        "confidence": "high",
        "implementation_decision": "Single-character OCR corruption of 'sklearn'; standard import alias.",
    },
    {
        "literal_ocr_token": "train_best_split",
        "interpreted_object": "train_test_split",
        "confidence": "high",
        "implementation_decision": "'best' is OCR corruption of 'test'; canonical sklearn split function.",
    },
    {
        "literal_ocr_token": "X_best",
        "interpreted_object": "X_test",
        "confidence": "high",
        "implementation_decision": "'best' → 'test'; consistent with train_best_split mapping.",
    },
    {
        "literal_ocr_token": "y_best",
        "interpreted_object": "y_test",
        "confidence": "high",
        "implementation_decision": "'best' → 'test'; consistent with X_best mapping.",
    },
    {
        "literal_ocr_token": "datasets (add_iris)",
        "interpreted_object": "datasets.load_iris()",
        "confidence": "high",
        "implementation_decision": "'add_iris' is OCR corruption of 'load_iris'; standard Iris loader.",
    },
    {
        "literal_ocr_token": "KNN classifier token (corrupted)",
        "interpreted_object": "KNeighborsClassifier(n_neighbors=5)",
        "confidence": "high",
        "implementation_decision": "n_neighbors=5 appears high-confidence in source; standard KNN.",
    },
    {
        "literal_ocr_token": "random_state=32",
        "interpreted_object": "random_state=32",
        "confidence": "high",
        "implementation_decision": "Directly readable from source; used as-is.",
    },
    {
        "literal_ocr_token": "test_size (not specified)",
        "interpreted_object": "test_size=default (0.25 in sklearn 1.5.1)",
        "confidence": "medium",
        "implementation_decision": (
            "Source does not specify test_size; omitted to rely on sklearn default. "
            "In sklearn 1.5.1 the default is 0.25, yielding 112 train / 38 test samples."
        ),
    },
]


# ---------------------------------------------------------------------------
# Environment Metadata
# ---------------------------------------------------------------------------

def get_environment_metadata() -> dict[str, str]:
    """Return a snapshot of the runtime environment for reproducibility."""
    return {
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": platform.platform(),
    }


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------

def load_iris_dataset() -> dict[str, Any]:
    """
    Load the Iris dataset from scikit-learn.

    Returns
    -------
    dict with keys:
        X            : feature matrix (150, 4)
        y            : target vector (150,)
        feature_names: list of feature name strings
        class_names  : list of class label strings
        n_samples    : int
        n_features   : int
    """
    # OCR inference: `datasets (add_iris)` → `datasets.load_iris()`
    iris = load_iris()
    return {
        "X": iris.data,
        "y": iris.target,
        "feature_names": list(iris.feature_names),
        "class_names": list(iris.target_names),
        "n_samples": iris.data.shape[0],
        "n_features": iris.data.shape[1],
    }


# ---------------------------------------------------------------------------
# Core Pipeline
# ---------------------------------------------------------------------------

def run_iris_pipeline(
    random_state: int = 32,
    n_neighbors: int = 5,
    test_size: float | None = None,
) -> dict[str, Any]:
    """
    Execute the cheat-sheet's canonical supervised learning pipeline on Iris.

    Steps (matching cheat-sheet sequence):
      1. Load Iris dataset
      2. Split into train / test (random_state=32, test_size=default)
      3. Instantiate StandardScaler
      4. Fit scaler on X_train ONLY (no leakage)
      5. Transform X_train and X_test
      6. Instantiate KNeighborsClassifier(n_neighbors=5)
      7. Fit classifier on scaled training data
      8. Predict on scaled test data
      9. Compute accuracy via score() and accuracy_score()
      10. Compute supplemental classification_report and confusion_matrix

    Parameters
    ----------
    random_state : int
        Seed for train_test_split. Source specifies 32.
    n_neighbors : int
        Number of neighbors for KNN. Source specifies 5.
    test_size : float or None
        Fraction for test set. None → sklearn default (0.25).

    Returns
    -------
    dict containing all intermediate objects, predictions, and metrics.
    """
    dataset = load_iris_dataset()
    X: np.ndarray = dataset["X"]
    y: np.ndarray = dataset["y"]

    # Step 2: Split — test_size omitted to use sklearn default
    split_kwargs: dict[str, Any] = {"random_state": random_state}
    if test_size is not None:
        split_kwargs["test_size"] = test_size

    X_train, X_test, y_train, y_test = train_test_split(X, y, **split_kwargs)

    # Step 3-5: Scaler — fit on training data ONLY
    scaler = StandardScaler()
    scaler.fit(X_train)                          # fit on train only
    X_train_scaled: np.ndarray = scaler.transform(X_train)
    X_test_scaled: np.ndarray = scaler.transform(X_test)

    # Sanity: scaler learned from training data
    assert scaler.mean_ is not None, "Scaler mean_ must be set after fit"
    assert scaler.scale_ is not None, "Scaler scale_ must be set after fit"
    assert scaler.mean_.shape == (X_train.shape[1],), "Scaler mean_ shape mismatch"

    # Step 6-8: KNN classifier
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train_scaled, y_train)
    y_pred: np.ndarray = model.predict(X_test_scaled)

    # Step 9: Accuracy — two methods must agree
    accuracy_via_score: float = model.score(X_test_scaled, y_test)
    accuracy_via_metric: float = accuracy_score(y_test, y_pred)

    assert abs(accuracy_via_score - accuracy_via_metric) < 1e-10, (
        f"Accuracy mismatch: score={accuracy_via_score}, metric={accuracy_via_metric}"
    )

    # Step 10: Supplemental metrics
    report: str = classification_report(
        y_test, y_pred, target_names=dataset["class_names"]
    )
    cm: np.ndarray = confusion_matrix(y_test, y_pred)

    # Sanity checks
    assert len(y_pred) == len(y_test), "Prediction length must equal test sample count"
    assert X_train_scaled.shape == X_train.shape, "Scaled train shape mismatch"
    assert X_test_scaled.shape == X_test.shape, "Scaled test shape mismatch"

    return {
        "dataset_metadata": dataset,
        "split_settings": {
            "random_state": random_state,
            "test_size": test_size if test_size is not None else "default (0.25)",
            "n_train": len(X_train),
            "n_test": len(X_test),
        },
        "model_params": {"n_neighbors": n_neighbors},
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "y_pred": y_pred.tolist(),
        "y_test": y_test.tolist(),
        "accuracy_via_score": accuracy_via_score,
        "accuracy_via_metric": accuracy_via_metric,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "environment": get_environment_metadata(),
        "ocr_reconstruction_log": OCR_RECONSTRUCTION_LOG,
    }


# ---------------------------------------------------------------------------
# Save Outputs
# ---------------------------------------------------------------------------

def save_results(results: dict[str, Any], output_dir: str | Path = "results") -> None:
    """
    Persist experiment results to JSON and CSV files.

    Parameters
    ----------
    results    : dict returned by run_iris_pipeline()
    output_dir : directory path for output files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Metrics JSON
    metrics = {
        "accuracy_via_score": results["accuracy_via_score"],
        "accuracy_via_metric": results["accuracy_via_metric"],
        "split_settings": results["split_settings"],
        "model_params": results["model_params"],
        "environment": results["environment"],
    }
    with open(out / "exp1_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # OCR reconstruction log CSV
    log_df = pd.DataFrame(results["ocr_reconstruction_log"])
    log_df.to_csv(out / "exp1_ocr_reconstruction_log.csv", index=False)

    # Predictions CSV
    pred_df = pd.DataFrame({"y_test": results["y_test"], "y_pred": results["y_pred"]})
    pred_df.to_csv(out / "exp1_predictions.csv", index=False)

    # Classification report text
    with open(out / "exp1_classification_report.txt", "w") as f:
        f.write(results["classification_report"])


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_iris_pipeline()
    save_results(results)
    print(f"Accuracy (score):        {results['accuracy_via_score']:.4f}")
    print(f"Accuracy (metric):       {results['accuracy_via_metric']:.4f}")
    print(f"Train samples:           {results['split_settings']['n_train']}")
    print(f"Test samples:            {results['split_settings']['n_test']}")
    print("\nClassification Report:")
    print(results["classification_report"])
