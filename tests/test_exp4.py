"""
Tests for Experiment 4: Supervised Estimators Validation.

Validates:
  - KNeighborsClassifier(n_neighbors=5) on Iris
  - SVC(kernel='linear') on Iris
  - GaussianNB on Iris
  - LinearRegression on synthetic regression data
"""

from __future__ import annotations

import pytest

from src.exp4_supervised_estimators import (
    SUPERVISED_OCR_LOG,
    run_gaussiannb_classification,
    run_knn_classification,
    run_linear_regression,
    run_supervised_estimators_validation,
    run_svc_classification,
)


# ---------------------------------------------------------------------------
# KNN classification tests
# ---------------------------------------------------------------------------

def test_knn_classification_passes() -> None:
    """KNN classification block must pass."""
    result = run_knn_classification()
    assert result["status"] == "PASS"


def test_knn_accuracy_in_range() -> None:
    """KNN accuracy must be in [0, 1]."""
    result = run_knn_classification()
    assert 0.0 <= result["accuracy"] <= 1.0


def test_knn_uses_correct_params() -> None:
    """KNN must use n_neighbors=5."""
    result = run_knn_classification()
    assert result["params"]["n_neighbors"] == 5


def test_knn_uses_iris_dataset() -> None:
    """KNN block must use Iris dataset."""
    result = run_knn_classification()
    assert result["dataset"] == "Iris"


def test_knn_classification_report_present() -> None:
    """KNN result must include a classification report."""
    result = run_knn_classification()
    assert "classification_report" in result
    assert len(result["classification_report"]) > 0


def test_knn_high_accuracy_on_iris() -> None:
    """KNN with n_neighbors=5 on Iris should achieve > 90% accuracy."""
    result = run_knn_classification()
    assert result["accuracy"] > 0.90, f"Accuracy too low: {result['accuracy']}"


# ---------------------------------------------------------------------------
# SVC classification tests
# ---------------------------------------------------------------------------

def test_svc_classification_passes() -> None:
    """SVC classification block must pass."""
    result = run_svc_classification()
    assert result["status"] == "PASS"


def test_svc_accuracy_in_range() -> None:
    """SVC accuracy must be in [0, 1]."""
    result = run_svc_classification()
    assert 0.0 <= result["accuracy"] <= 1.0


def test_svc_uses_linear_kernel() -> None:
    """SVC must use kernel='linear'."""
    result = run_svc_classification()
    assert result["params"]["kernel"] == "linear"


def test_svc_probability_documented() -> None:
    """SVC probability setting must be documented."""
    result = run_svc_classification()
    assert "probability" in result["params"]
    assert "probability_note" in result


def test_svc_high_accuracy_on_iris() -> None:
    """SVC with linear kernel on Iris should achieve > 90% accuracy."""
    result = run_svc_classification()
    assert result["accuracy"] > 0.90, f"Accuracy too low: {result['accuracy']}"


# ---------------------------------------------------------------------------
# GaussianNB classification tests
# ---------------------------------------------------------------------------

def test_gaussiannb_classification_passes() -> None:
    """GaussianNB classification block must pass."""
    result = run_gaussiannb_classification()
    assert result["status"] == "PASS"


def test_gaussiannb_accuracy_in_range() -> None:
    """GaussianNB accuracy must be in [0, 1]."""
    result = run_gaussiannb_classification()
    assert 0.0 <= result["accuracy"] <= 1.0


def test_gaussiannb_ocr_source_documented() -> None:
    """GaussianNB result must document OCR source 'GaussianBB'."""
    result = run_gaussiannb_classification()
    assert result["ocr_source"] == "GaussianBB"


def test_gaussiannb_reasonable_accuracy() -> None:
    """GaussianNB on Iris should achieve > 80% accuracy."""
    result = run_gaussiannb_classification()
    assert result["accuracy"] > 0.80, f"Accuracy too low: {result['accuracy']}"


# ---------------------------------------------------------------------------
# Linear regression tests
# ---------------------------------------------------------------------------

def test_linear_regression_passes() -> None:
    """Linear regression block must pass."""
    result = run_linear_regression()
    assert result["status"] == "PASS"


def test_linear_regression_metrics_finite() -> None:
    """MAE, MSE, and R2 must be finite numbers."""
    result = run_linear_regression()
    import math
    assert math.isfinite(result["mae"])
    assert math.isfinite(result["mse"])
    assert math.isfinite(result["r2"])


def test_linear_regression_mae_non_negative() -> None:
    """MAE must be non-negative."""
    result = run_linear_regression()
    assert result["mae"] >= 0.0


def test_linear_regression_mse_non_negative() -> None:
    """MSE must be non-negative."""
    result = run_linear_regression()
    assert result["mse"] >= 0.0


def test_linear_regression_r2_reasonable() -> None:
    """R2 on synthetic regression data should be > 0.5."""
    result = run_linear_regression()
    assert result["r2"] > 0.5, f"R2 too low: {result['r2']}"


def test_linear_regression_task_type() -> None:
    """Linear regression block must be labeled as regression task."""
    result = run_linear_regression()
    assert result["task"] == "regression"


# ---------------------------------------------------------------------------
# OCR mapping log tests
# ---------------------------------------------------------------------------

def test_supervised_ocr_log_not_empty() -> None:
    """Supervised OCR log must have entries."""
    assert len(SUPERVISED_OCR_LOG) > 0


def test_supervised_ocr_log_has_gaussiannb_entry() -> None:
    """OCR log must document GaussianBB → GaussianNB mapping."""
    tokens = [e["literal_ocr_token"] for e in SUPERVISED_OCR_LOG]
    assert any("GaussianBB" in t for t in tokens)


def test_supervised_ocr_log_has_svc_entry() -> None:
    """OCR log must document SVC kernel='linear'."""
    objects = [e["interpreted_object"] for e in SUPERVISED_OCR_LOG]
    assert any("SVC" in o for o in objects)


# ---------------------------------------------------------------------------
# Master runner tests
# ---------------------------------------------------------------------------

def test_all_supervised_blocks_pass() -> None:
    """All supervised estimator blocks must pass."""
    results = run_supervised_estimators_validation()
    assert results["summary"]["failed"] == 0
    assert results["summary"]["passed"] == results["summary"]["total_blocks"]


def test_master_runner_has_all_blocks() -> None:
    """Master runner must include all four estimator blocks."""
    results = run_supervised_estimators_validation()
    blocks = results["block_results"]
    assert "knn_classification" in blocks
    assert "svc_classification" in blocks
    assert "gaussiannb_classification" in blocks
    assert "linear_regression" in blocks
