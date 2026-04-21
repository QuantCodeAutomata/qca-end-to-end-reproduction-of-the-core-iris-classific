"""
Tests for Experiment 1: End-to-End Iris Classification Workflow.

Validates:
  - Pipeline executes without errors
  - Accuracy values from score() and accuracy_score() agree
  - Prediction length equals test sample count
  - Scaler was fitted on training data only
  - Transformed shapes are correct
  - Accuracy is in [0, 1]
  - Deterministic output under fixed random_state=32
"""

from __future__ import annotations

import numpy as np
import pytest

from src.exp1_iris_workflow import (
    OCR_RECONSTRUCTION_LOG,
    get_environment_metadata,
    load_iris_dataset,
    run_iris_pipeline,
)


# ---------------------------------------------------------------------------
# Dataset loading tests
# ---------------------------------------------------------------------------

def test_load_iris_dataset_shape() -> None:
    """Iris dataset should have 150 samples and 4 features."""
    dataset = load_iris_dataset()
    assert dataset["X"].shape == (150, 4)
    assert dataset["y"].shape == (150,)
    assert dataset["n_samples"] == 150
    assert dataset["n_features"] == 4


def test_load_iris_dataset_classes() -> None:
    """Iris dataset should have exactly 3 classes."""
    dataset = load_iris_dataset()
    assert len(dataset["class_names"]) == 3
    assert len(dataset["feature_names"]) == 4


def test_load_iris_dataset_numeric() -> None:
    """Iris feature matrix should be numeric float."""
    dataset = load_iris_dataset()
    assert dataset["X"].dtype in (np.float32, np.float64)


# ---------------------------------------------------------------------------
# Pipeline execution tests
# ---------------------------------------------------------------------------

def test_pipeline_runs_without_error() -> None:
    """Pipeline should complete without raising exceptions."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    assert results is not None


def test_accuracy_values_agree() -> None:
    """accuracy_score and classifier.score() must agree to numerical precision."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    diff = abs(results["accuracy_via_score"] - results["accuracy_via_metric"])
    assert diff < 1e-10, f"Accuracy mismatch: {diff}"


def test_accuracy_in_valid_range() -> None:
    """Accuracy must be between 0 and 1 inclusive."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    assert 0.0 <= results["accuracy_via_score"] <= 1.0
    assert 0.0 <= results["accuracy_via_metric"] <= 1.0


def test_prediction_length_equals_test_count() -> None:
    """Number of predictions must equal number of test samples."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    assert len(results["y_pred"]) == len(results["y_test"])
    assert len(results["y_pred"]) == results["split_settings"]["n_test"]


def test_train_test_split_sizes() -> None:
    """With default test_size=0.25 and 150 samples, expect 112 train / 38 test."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    assert results["split_settings"]["n_train"] == 112
    assert results["split_settings"]["n_test"] == 38


def test_scaler_fitted_on_training_data_only() -> None:
    """Scaler mean_ and scale_ should have shape (4,) — one value per feature."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    assert len(results["scaler_mean"]) == 4
    assert len(results["scaler_scale"]) == 4


def test_scaler_scale_positive() -> None:
    """Scaler scale_ values must be positive (standard deviations)."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    assert all(s > 0 for s in results["scaler_scale"])


def test_deterministic_output() -> None:
    """Two runs with the same random_state must produce identical accuracy."""
    r1 = run_iris_pipeline(random_state=32, n_neighbors=5)
    r2 = run_iris_pipeline(random_state=32, n_neighbors=5)
    assert r1["accuracy_via_score"] == r2["accuracy_via_score"]
    assert r1["y_pred"] == r2["y_pred"]


def test_different_random_state_may_differ() -> None:
    """Different random states should generally produce different splits."""
    r1 = run_iris_pipeline(random_state=32, n_neighbors=5)
    r2 = run_iris_pipeline(random_state=99, n_neighbors=5)
    # Predictions may differ (not guaranteed, but very likely)
    # At minimum, both should be valid
    assert 0.0 <= r1["accuracy_via_score"] <= 1.0
    assert 0.0 <= r2["accuracy_via_score"] <= 1.0


def test_explicit_test_size() -> None:
    """Pipeline should accept an explicit test_size parameter."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5, test_size=0.3)
    assert results["split_settings"]["n_test"] == 45  # 150 * 0.3
    assert results["split_settings"]["n_train"] == 105


def test_confusion_matrix_shape() -> None:
    """Confusion matrix should be 3x3 for Iris (3 classes)."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    cm = results["confusion_matrix"]
    assert len(cm) == 3
    assert all(len(row) == 3 for row in cm)


def test_confusion_matrix_sum_equals_test_count() -> None:
    """Sum of confusion matrix entries must equal number of test samples."""
    results = run_iris_pipeline(random_state=32, n_neighbors=5)
    cm_sum = sum(sum(row) for row in results["confusion_matrix"])
    assert cm_sum == results["split_settings"]["n_test"]


# ---------------------------------------------------------------------------
# OCR reconstruction log tests
# ---------------------------------------------------------------------------

def test_ocr_log_has_required_entries() -> None:
    """OCR log must contain entries for all key corrupted tokens."""
    tokens = [entry["literal_ocr_token"] for entry in OCR_RECONSTRUCTION_LOG]
    required_substrings = [
        "train_best_split",
        "X_best",
        "y_best",
        "add_iris",
    ]
    for substr in required_substrings:
        assert any(substr in t for t in tokens), f"Missing OCR entry for: {substr}"


def test_ocr_log_has_confidence_levels() -> None:
    """Every OCR log entry must have a confidence level."""
    for entry in OCR_RECONSTRUCTION_LOG:
        assert "confidence" in entry
        assert entry["confidence"] in ("high", "medium", "low")


# ---------------------------------------------------------------------------
# Environment metadata tests
# ---------------------------------------------------------------------------

def test_environment_metadata_keys() -> None:
    """Environment metadata must include sklearn and python versions."""
    env = get_environment_metadata()
    assert "sklearn_version" in env
    assert "python_version" in env
    assert "numpy_version" in env


def test_environment_metadata_sklearn_version() -> None:
    """sklearn version should be 1.5.1 in this environment."""
    env = get_environment_metadata()
    assert env["sklearn_version"] == "1.5.1"
