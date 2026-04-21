"""
Experiment 2: Validation of Generic Data Input and Array Handling Claims
Using a Synthetic Numeric Matrix of shape (18, 52).

Smoke-tests scikit-learn preprocessing and estimator APIs on generic numeric
array-like data, independent of the Iris dataset.

# Using scikit-learn StandardScaler, PCA, KMeans, KNeighborsClassifier,
# LinearRegression — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MATRIX_ROWS: int = 18
MATRIX_COLS: int = 52
RANDOM_SEED: int = 42
N_CLASSES: int = 3
N_CLUSTERS: int = 3


# ---------------------------------------------------------------------------
# Data Generation
# ---------------------------------------------------------------------------

def generate_synthetic_data(
    n_samples: int = MATRIX_ROWS,
    n_features: int = MATRIX_COLS,
    random_seed: int = RANDOM_SEED,
) -> dict[str, np.ndarray]:
    """
    Generate a synthetic numeric feature matrix and compatible targets.

    Parameters
    ----------
    n_samples   : number of rows (18 from OCR source)
    n_features  : number of columns (52 from OCR source)
    random_seed : fixed seed for reproducibility

    Returns
    -------
    dict with keys: X, y_class, y_reg
    """
    rng = np.random.default_rng(random_seed)

    # Feature matrix: standard normal distribution (distribution not specified by source)
    X = rng.standard_normal((n_samples, n_features))

    # Classification targets: evenly distributed across N_CLASSES
    y_class = np.array([i % N_CLASSES for i in range(n_samples)])

    # Regression targets: continuous values
    y_reg = rng.standard_normal(n_samples)

    return {"X": X, "y_class": y_class, "y_reg": y_reg}


# ---------------------------------------------------------------------------
# Smoke Tests
# ---------------------------------------------------------------------------

def smoke_test_preprocessing(X: np.ndarray) -> dict[str, Any]:
    """
    Verify StandardScaler accepts (18, 52) input and preserves row count.

    Parameters
    ----------
    X : feature matrix of shape (18, 52)

    Returns
    -------
    dict with operation name, input/output shapes, and pass/fail status
    """
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        assert X_scaled.shape == X.shape, "Shape mismatch after scaling"
        assert X_scaled.dtype in (np.float32, np.float64), "Unexpected dtype"
        return {
            "operation": "StandardScaler.fit_transform",
            "input_shape": list(X.shape),
            "output_shape": list(X_scaled.shape),
            "status": "PASS",
            "note": "Row count preserved; dtype float64",
        }
    except Exception as exc:
        return {
            "operation": "StandardScaler.fit_transform",
            "input_shape": list(X.shape),
            "output_shape": None,
            "status": "FAIL",
            "note": str(exc),
        }


def smoke_test_classification(
    X: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
    """
    Verify KNeighborsClassifier accepts generic numeric input.

    Parameters
    ----------
    X : feature matrix
    y : integer class labels

    Returns
    -------
    dict with operation name, input/output shapes, and pass/fail status
    """
    try:
        clf = KNeighborsClassifier(n_neighbors=3)
        clf.fit(X, y)
        y_pred = clf.predict(X)
        assert len(y_pred) == len(y), "Prediction length mismatch"
        return {
            "operation": "KNeighborsClassifier.fit+predict",
            "input_shape": list(X.shape),
            "output_shape": [len(y_pred)],
            "status": "PASS",
            "note": f"Predicted {len(y_pred)} labels",
        }
    except Exception as exc:
        return {
            "operation": "KNeighborsClassifier.fit+predict",
            "input_shape": list(X.shape),
            "output_shape": None,
            "status": "FAIL",
            "note": str(exc),
        }


def smoke_test_regression(
    X: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
    """
    Verify LinearRegression accepts generic numeric input.

    Parameters
    ----------
    X : feature matrix
    y : continuous regression targets

    Returns
    -------
    dict with operation name, input/output shapes, and pass/fail status
    """
    try:
        reg = LinearRegression()
        reg.fit(X, y)
        y_pred = reg.predict(X)
        assert len(y_pred) == len(y), "Prediction length mismatch"
        assert np.isfinite(y_pred).all(), "Non-finite predictions"
        return {
            "operation": "LinearRegression.fit+predict",
            "input_shape": list(X.shape),
            "output_shape": [len(y_pred)],
            "status": "PASS",
            "note": f"Predicted {len(y_pred)} continuous values",
        }
    except Exception as exc:
        return {
            "operation": "LinearRegression.fit+predict",
            "input_shape": list(X.shape),
            "output_shape": None,
            "status": "FAIL",
            "note": str(exc),
        }


def smoke_test_pca(X: np.ndarray, n_components: int = 5) -> dict[str, Any]:
    """
    Verify PCA accepts generic numeric input and reduces dimensionality.

    Parameters
    ----------
    X            : feature matrix
    n_components : number of PCA components to retain

    Returns
    -------
    dict with operation name, input/output shapes, and pass/fail status
    """
    try:
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X)
        assert X_pca.shape == (X.shape[0], n_components), "PCA output shape mismatch"
        explained = float(pca.explained_variance_ratio_.sum())
        return {
            "operation": f"PCA(n_components={n_components}).fit_transform",
            "input_shape": list(X.shape),
            "output_shape": list(X_pca.shape),
            "status": "PASS",
            "note": f"Explained variance ratio sum: {explained:.4f}",
        }
    except Exception as exc:
        return {
            "operation": f"PCA(n_components={n_components}).fit_transform",
            "input_shape": list(X.shape),
            "output_shape": None,
            "status": "FAIL",
            "note": str(exc),
        }


def smoke_test_kmeans(
    X: np.ndarray, n_clusters: int = N_CLUSTERS, random_state: int = RANDOM_SEED
) -> dict[str, Any]:
    """
    Verify KMeans accepts generic numeric input and assigns cluster labels.

    Parameters
    ----------
    X           : feature matrix
    n_clusters  : number of clusters
    random_state: seed for reproducibility

    Returns
    -------
    dict with operation name, input/output shapes, and pass/fail status
    """
    try:
        km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
        labels = km.fit_predict(X)
        assert len(labels) == X.shape[0], "Label count mismatch"
        assert len(np.unique(labels)) <= n_clusters, "Too many unique clusters"
        return {
            "operation": f"KMeans(n_clusters={n_clusters}).fit_predict",
            "input_shape": list(X.shape),
            "output_shape": [len(labels)],
            "status": "PASS",
            "note": f"Unique clusters: {len(np.unique(labels))}",
        }
    except Exception as exc:
        return {
            "operation": f"KMeans(n_clusters={n_clusters}).fit_predict",
            "input_shape": list(X.shape),
            "output_shape": None,
            "status": "FAIL",
            "note": str(exc),
        }


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------

def run_synthetic_matrix_validation(
    n_samples: int = MATRIX_ROWS,
    n_features: int = MATRIX_COLS,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """
    Run all smoke tests on the synthetic (18, 52) matrix.

    Parameters
    ----------
    n_samples   : rows (18 from OCR source)
    n_features  : columns (52 from OCR source)
    random_seed : fixed seed

    Returns
    -------
    dict with dataset spec, individual test results, and overall summary
    """
    data = generate_synthetic_data(n_samples, n_features, random_seed)
    X = data["X"]
    y_class = data["y_class"]
    y_reg = data["y_reg"]

    # Validate dimensions and dtype
    assert X.shape == (n_samples, n_features), f"Expected ({n_samples},{n_features}), got {X.shape}"
    assert X.dtype == np.float64, f"Expected float64, got {X.dtype}"
    assert len(y_class) == n_samples
    assert len(y_reg) == n_samples

    results_list = [
        smoke_test_preprocessing(X),
        smoke_test_classification(X, y_class),
        smoke_test_regression(X, y_reg),
        smoke_test_pca(X, n_components=5),
        smoke_test_kmeans(X, n_clusters=N_CLUSTERS, random_state=random_seed),
    ]

    n_pass = sum(1 for r in results_list if r["status"] == "PASS")
    n_fail = sum(1 for r in results_list if r["status"] == "FAIL")

    return {
        "dataset_spec": {
            "n_samples": n_samples,
            "n_features": n_features,
            "random_seed": random_seed,
            "distribution": "standard_normal",
            "n_classes_for_classification": N_CLASSES,
            "note": "Shape (18,52) from OCR source with high confidence",
        },
        "test_results": results_list,
        "summary": {
            "total_tests": len(results_list),
            "passed": n_pass,
            "failed": n_fail,
        },
    }


# ---------------------------------------------------------------------------
# Save Outputs
# ---------------------------------------------------------------------------

def save_results(results: dict[str, Any], output_dir: str | Path = "results") -> None:
    """
    Persist experiment 2 results to JSON.

    Parameters
    ----------
    results    : dict returned by run_synthetic_matrix_validation()
    output_dir : directory path for output files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "exp2_results.json", "w") as f:
        json.dump(results, f, indent=2)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_synthetic_matrix_validation()
    save_results(results)
    print(f"Matrix shape: ({MATRIX_ROWS}, {MATRIX_COLS})")
    print(f"Tests passed: {results['summary']['passed']} / {results['summary']['total_tests']}")
    for r in results["test_results"]:
        print(f"  [{r['status']}] {r['operation']} — {r['note']}")
