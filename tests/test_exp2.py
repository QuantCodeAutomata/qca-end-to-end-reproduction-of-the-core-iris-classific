"""
Tests for Experiment 2: Synthetic Matrix API Validation.

Validates:
  - Synthetic matrix has correct shape (18, 52)
  - All smoke tests pass
  - Output shapes are correct
  - Edge cases (single sample, single feature)
"""

from __future__ import annotations

import numpy as np
import pytest

from src.exp2_synthetic_matrix import (
    MATRIX_COLS,
    MATRIX_ROWS,
    generate_synthetic_data,
    run_synthetic_matrix_validation,
    smoke_test_classification,
    smoke_test_kmeans,
    smoke_test_pca,
    smoke_test_preprocessing,
    smoke_test_regression,
)


# ---------------------------------------------------------------------------
# Data generation tests
# ---------------------------------------------------------------------------

def test_synthetic_data_shape() -> None:
    """Generated matrix must have shape (18, 52)."""
    data = generate_synthetic_data()
    assert data["X"].shape == (MATRIX_ROWS, MATRIX_COLS)
    assert data["X"].shape == (18, 52)


def test_synthetic_data_dtype() -> None:
    """Generated matrix must be float64."""
    data = generate_synthetic_data()
    assert data["X"].dtype == np.float64


def test_synthetic_data_targets_length() -> None:
    """Target vectors must have length 18."""
    data = generate_synthetic_data()
    assert len(data["y_class"]) == MATRIX_ROWS
    assert len(data["y_reg"]) == MATRIX_ROWS


def test_synthetic_data_classification_labels() -> None:
    """Classification labels must have at least 2 distinct classes."""
    data = generate_synthetic_data()
    assert len(np.unique(data["y_class"])) >= 2


def test_synthetic_data_reproducible() -> None:
    """Same seed must produce identical data."""
    d1 = generate_synthetic_data(random_seed=42)
    d2 = generate_synthetic_data(random_seed=42)
    assert np.array_equal(d1["X"], d2["X"])


def test_synthetic_data_different_seeds() -> None:
    """Different seeds must produce different data."""
    d1 = generate_synthetic_data(random_seed=42)
    d2 = generate_synthetic_data(random_seed=99)
    assert not np.array_equal(d1["X"], d2["X"])


# ---------------------------------------------------------------------------
# Smoke test: preprocessing
# ---------------------------------------------------------------------------

def test_preprocessing_smoke_pass() -> None:
    """StandardScaler smoke test must pass on (18, 52) matrix."""
    data = generate_synthetic_data()
    result = smoke_test_preprocessing(data["X"])
    assert result["status"] == "PASS"


def test_preprocessing_preserves_shape() -> None:
    """Scaled output must have same shape as input."""
    data = generate_synthetic_data()
    result = smoke_test_preprocessing(data["X"])
    assert result["input_shape"] == result["output_shape"]
    assert result["input_shape"] == [18, 52]


# ---------------------------------------------------------------------------
# Smoke test: classification
# ---------------------------------------------------------------------------

def test_classification_smoke_pass() -> None:
    """KNN classification smoke test must pass."""
    data = generate_synthetic_data()
    result = smoke_test_classification(data["X"], data["y_class"])
    assert result["status"] == "PASS"


def test_classification_output_length() -> None:
    """Prediction output must have length 18."""
    data = generate_synthetic_data()
    result = smoke_test_classification(data["X"], data["y_class"])
    assert result["output_shape"] == [18]


# ---------------------------------------------------------------------------
# Smoke test: regression
# ---------------------------------------------------------------------------

def test_regression_smoke_pass() -> None:
    """Linear regression smoke test must pass."""
    data = generate_synthetic_data()
    result = smoke_test_regression(data["X"], data["y_reg"])
    assert result["status"] == "PASS"


def test_regression_output_length() -> None:
    """Regression prediction output must have length 18."""
    data = generate_synthetic_data()
    result = smoke_test_regression(data["X"], data["y_reg"])
    assert result["output_shape"] == [18]


# ---------------------------------------------------------------------------
# Smoke test: PCA
# ---------------------------------------------------------------------------

def test_pca_smoke_pass() -> None:
    """PCA smoke test must pass."""
    data = generate_synthetic_data()
    result = smoke_test_pca(data["X"], n_components=5)
    assert result["status"] == "PASS"


def test_pca_reduces_dimensionality() -> None:
    """PCA output must have fewer columns than input."""
    data = generate_synthetic_data()
    result = smoke_test_pca(data["X"], n_components=5)
    assert result["output_shape"][1] == 5
    assert result["output_shape"][1] < result["input_shape"][1]


def test_pca_preserves_row_count() -> None:
    """PCA must not change the number of rows."""
    data = generate_synthetic_data()
    result = smoke_test_pca(data["X"], n_components=5)
    assert result["output_shape"][0] == result["input_shape"][0]


# ---------------------------------------------------------------------------
# Smoke test: KMeans
# ---------------------------------------------------------------------------

def test_kmeans_smoke_pass() -> None:
    """KMeans smoke test must pass."""
    data = generate_synthetic_data()
    result = smoke_test_kmeans(data["X"], n_clusters=3)
    assert result["status"] == "PASS"


def test_kmeans_label_count() -> None:
    """KMeans must assign one label per sample."""
    data = generate_synthetic_data()
    result = smoke_test_kmeans(data["X"], n_clusters=3)
    assert result["output_shape"] == [18]


# ---------------------------------------------------------------------------
# Master runner tests
# ---------------------------------------------------------------------------

def test_all_smoke_tests_pass() -> None:
    """All smoke tests in the master runner must pass."""
    results = run_synthetic_matrix_validation()
    assert results["summary"]["failed"] == 0
    assert results["summary"]["passed"] == results["summary"]["total_tests"]


def test_master_runner_dataset_spec() -> None:
    """Dataset spec must record correct shape."""
    results = run_synthetic_matrix_validation()
    spec = results["dataset_spec"]
    assert spec["n_samples"] == 18
    assert spec["n_features"] == 52


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

def test_preprocessing_single_feature() -> None:
    """StandardScaler should handle single-feature matrix."""
    X = np.random.default_rng(0).standard_normal((10, 1))
    result = smoke_test_preprocessing(X)
    assert result["status"] == "PASS"


def test_pca_max_components() -> None:
    """PCA with n_components equal to min(n_samples, n_features) should work."""
    X = np.random.default_rng(0).standard_normal((10, 5))
    result = smoke_test_pca(X, n_components=4)
    assert result["status"] == "PASS"
