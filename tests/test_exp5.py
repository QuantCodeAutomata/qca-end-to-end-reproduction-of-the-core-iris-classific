"""
Tests for Experiment 5: Unsupervised Estimators (PCA + KMeans).

Validates:
  - PCA primary (n_components=0.95): explains >= 95% variance
  - PCA alternative (n_components=8): retains correct component count
  - KMeans(n_clusters=5, random_state=8): correct label count and cluster count
  - External clustering metrics are in valid ranges
"""

from __future__ import annotations

import numpy as np
import pytest

from src.exp5_unsupervised import (
    UNSUPERVISED_OCR_LOG,
    run_kmeans,
    run_pca_alternative,
    run_pca_primary,
    run_unsupervised_validation,
)


# ---------------------------------------------------------------------------
# PCA primary tests
# ---------------------------------------------------------------------------

def test_pca_primary_passes() -> None:
    """PCA primary interpretation must pass."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_primary(X)
    assert result["status"] == "PASS"


def test_pca_primary_explains_95_percent() -> None:
    """PCA(n_components=0.95) must explain at least 95% of variance."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_primary(X)
    assert result["explained_variance_total"] >= 0.95 - 1e-6


def test_pca_primary_reduces_dimensionality() -> None:
    """PCA primary must reduce dimensionality."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_primary(X)
    assert result["n_components_retained"] < X.shape[1]


def test_pca_primary_preserves_row_count() -> None:
    """PCA primary must not change number of samples."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_primary(X)
    assert result["output_shape"][0] == X.shape[0]


def test_pca_primary_interpretation_label() -> None:
    """PCA primary result must be labeled as 'primary'."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_primary(X)
    assert result["interpretation"] == "primary"


# ---------------------------------------------------------------------------
# PCA alternative tests
# ---------------------------------------------------------------------------

def test_pca_alternative_passes() -> None:
    """PCA alternative interpretation must pass."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_alternative(X, n_components=8)
    assert result["status"] == "PASS"


def test_pca_alternative_component_count() -> None:
    """PCA alternative must retain min(8, max_components) components."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_alternative(X, n_components=8)
    # Iris has 4 features, so max is 4
    assert result["n_components_actual"] <= min(8, X.shape[1])


def test_pca_alternative_output_shape() -> None:
    """PCA alternative output shape must match retained components."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_alternative(X, n_components=8)
    assert result["output_shape"] == [X.shape[0], result["n_components_actual"]]


def test_pca_alternative_interpretation_label() -> None:
    """PCA alternative result must be labeled as 'alternative'."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_pca_alternative(X, n_components=8)
    assert result["interpretation"] == "alternative"


# ---------------------------------------------------------------------------
# KMeans tests
# ---------------------------------------------------------------------------

def test_kmeans_passes() -> None:
    """KMeans block must pass."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_kmeans(X, n_clusters=5, random_state=8)
    assert result["status"] == "PASS"


def test_kmeans_label_count() -> None:
    """KMeans must assign one label per sample."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    result = run_kmeans(iris.data, n_clusters=5, random_state=8)
    assert len(result["cluster_labels"]) == iris.data.shape[0]


def test_kmeans_cluster_count_not_exceed_n_clusters() -> None:
    """Number of unique clusters must not exceed n_clusters=5."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_kmeans(X, n_clusters=5, random_state=8)
    assert result["n_unique_clusters"] <= 5


def test_kmeans_preserves_params() -> None:
    """KMeans result must record n_clusters=5 and random_state=8."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_kmeans(X, n_clusters=5, random_state=8)
    assert result["n_clusters_param"] == 5
    assert result["random_state"] == 8


def test_kmeans_inertia_positive() -> None:
    """KMeans inertia must be positive."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    result = run_kmeans(X, n_clusters=5, random_state=8)
    assert result["inertia"] > 0.0


def test_kmeans_deterministic() -> None:
    """KMeans with same random_state must produce identical labels."""
    from sklearn.datasets import load_iris
    X = load_iris().data
    r1 = run_kmeans(X, n_clusters=5, random_state=8)
    r2 = run_kmeans(X, n_clusters=5, random_state=8)
    assert r1["cluster_labels"] == r2["cluster_labels"]


# ---------------------------------------------------------------------------
# External clustering metrics tests
# ---------------------------------------------------------------------------

def test_kmeans_external_metrics_present() -> None:
    """KMeans with y_true must include external metrics."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    result = run_kmeans(iris.data, y_true=iris.target, n_clusters=5, random_state=8)
    assert "external_metrics" in result


def test_kmeans_ari_in_range() -> None:
    """Adjusted Rand Index must be in [-1, 1]."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    result = run_kmeans(iris.data, y_true=iris.target, n_clusters=5, random_state=8)
    ari = result["external_metrics"]["adjusted_rand_score"]
    assert -1.0 <= ari <= 1.0


def test_kmeans_homogeneity_in_range() -> None:
    """Homogeneity score must be in [0, 1]."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    result = run_kmeans(iris.data, y_true=iris.target, n_clusters=5, random_state=8)
    hom = result["external_metrics"]["homogeneity_score"]
    assert 0.0 <= hom <= 1.0


def test_kmeans_vmeasure_in_range() -> None:
    """V-measure score must be in [0, 1]."""
    from sklearn.datasets import load_iris
    iris = load_iris()
    result = run_kmeans(iris.data, y_true=iris.target, n_clusters=5, random_state=8)
    vms = result["external_metrics"]["v_measure_score"]
    assert 0.0 <= vms <= 1.0


# ---------------------------------------------------------------------------
# OCR log tests
# ---------------------------------------------------------------------------

def test_unsupervised_ocr_log_not_empty() -> None:
    """Unsupervised OCR log must have entries."""
    assert len(UNSUPERVISED_OCR_LOG) > 0


def test_unsupervised_ocr_log_has_pca_entry() -> None:
    """OCR log must document PCA ambiguity."""
    tokens = [e["literal_ocr_token"] for e in UNSUPERVISED_OCR_LOG]
    assert any("PCA" in t for t in tokens)


def test_unsupervised_ocr_log_has_kmeans_entry() -> None:
    """OCR log must document KMeans parameters."""
    tokens = [e["literal_ocr_token"] for e in UNSUPERVISED_OCR_LOG]
    assert any("KMeans" in t for t in tokens)


# ---------------------------------------------------------------------------
# Master runner tests
# ---------------------------------------------------------------------------

def test_master_runner_all_pass() -> None:
    """All unsupervised blocks must pass in master runner."""
    results = run_unsupervised_validation()
    assert results["summary"]["failed"] == 0


def test_master_runner_has_discrepancy_note() -> None:
    """Master runner must include a discrepancy note about PCA ambiguity."""
    results = run_unsupervised_validation()
    assert "discrepancy_note" in results
    assert "PCA" in results["discrepancy_note"]


def test_master_runner_has_both_pca_interpretations() -> None:
    """Master runner must include both PCA interpretations."""
    results = run_unsupervised_validation()
    assert "pca_primary" in results
    assert "pca_alternative" in results
