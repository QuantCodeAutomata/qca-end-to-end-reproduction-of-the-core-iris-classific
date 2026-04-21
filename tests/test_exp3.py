"""
Tests for Experiment 3: Preprocessing Components Validation.

Validates each preprocessing block independently:
  - StandardScaler: zero-mean, unit-variance on training data
  - Normalizer: unit L2 norm per row
  - Binarizer: binary output only
  - LabelEncoder: integer encoding and inverse transform
  - SimpleImputer: sentinel replacement with column means
  - PolynomialFeatures: correct feature count for degree=5
"""

from __future__ import annotations

import numpy as np
import pytest
from math import comb

from src.exp3_preprocessing import (
    PREPROCESSING_OCR_LOG,
    run_preprocessing_validation,
    test_binarization as run_binarization,
    test_imputation as run_imputation,
    test_label_encoding as run_label_encoding,
    test_normalization as run_normalization,
    test_polynomial_features as run_polynomial_features,
    test_standardization as run_standardization,
)


# ---------------------------------------------------------------------------
# Standardization tests
# ---------------------------------------------------------------------------

def test_standardization_passes() -> None:
    """Standardization test must pass."""
    result = run_standardization()
    assert result["status"] == "PASS"


def test_standardization_train_means_near_zero() -> None:
    """Training feature means after scaling must be approximately 0."""
    result = run_standardization()
    means = result["train_feature_means"]
    assert all(abs(m) < 1e-10 for m in means), f"Means not ~0: {means}"


def test_standardization_train_stds_near_one() -> None:
    """Training feature stds after scaling must be approximately 1."""
    result = run_standardization()
    stds = result["train_feature_stds"]
    assert all(abs(s - 1.0) < 1e-10 for s in stds), f"Stds not ~1: {stds}"


def test_standardization_shapes_preserved() -> None:
    """Standardization must preserve input shapes."""
    result = run_standardization()
    assert result["train_shape"][1] == result["input_shape"][1]
    assert result["test_shape"][1] == result["input_shape"][1]


def test_standardization_leakage_check() -> None:
    """Leakage check field must confirm scaler fitted on X_train only."""
    result = run_standardization()
    assert "X_train" in result["leakage_check"]


# ---------------------------------------------------------------------------
# Normalization tests
# ---------------------------------------------------------------------------

def test_normalization_passes() -> None:
    """Normalization test must pass."""
    result = run_normalization()
    assert result["status"] == "PASS"


def test_normalization_row_norms_near_one() -> None:
    """All row norms must be approximately 1.0."""
    result = run_normalization()
    assert abs(result["row_norm_min"] - 1.0) < 1e-10
    assert abs(result["row_norm_max"] - 1.0) < 1e-10


def test_normalization_uses_l2() -> None:
    """Normalizer must use L2 norm (sklearn default)."""
    result = run_normalization()
    assert result["norm_used"] == "l2"


# ---------------------------------------------------------------------------
# Binarization tests
# ---------------------------------------------------------------------------

def test_binarization_passes() -> None:
    """Binarization test must pass."""
    result = run_binarization()
    assert result["status"] == "PASS"


def test_binarization_binary_output() -> None:
    """Binarizer output must contain only 0 and 1."""
    result = run_binarization()
    assert set(result["unique_output_values"]).issubset({0.0, 1.0})


def test_binarization_threshold_documented() -> None:
    """Binarizer threshold must be documented with provenance."""
    result = run_binarization()
    assert "threshold" in result
    assert "provenance" in result["threshold_provenance"].lower() or "inferred" in result["threshold_provenance"].lower()


def test_binarization_custom_threshold() -> None:
    """Binarization should work with different thresholds."""
    result_low = run_binarization(threshold=0.0)
    result_high = run_binarization(threshold=1.5)
    assert result_low["status"] == "PASS"
    assert result_high["status"] == "PASS"


# ---------------------------------------------------------------------------
# Label encoding tests
# ---------------------------------------------------------------------------

def test_label_encoding_passes() -> None:
    """Label encoding test must pass."""
    result = run_label_encoding()
    assert result["status"] == "PASS"


def test_label_encoding_inverse_matches() -> None:
    """Inverse transform must recover original labels."""
    result = run_label_encoding()
    assert result["inverse_transform_matches"] is True


def test_label_encoding_integer_output() -> None:
    """Encoded labels must be non-negative integers."""
    result = run_label_encoding()
    assert all(isinstance(v, int) and v >= 0 for v in result["encoded_labels"])


def test_label_encoding_classes_count() -> None:
    """Number of classes must match unique labels in input."""
    result = run_label_encoding()
    assert len(result["classes"]) == 3  # setosa, versicolor, virginica


# ---------------------------------------------------------------------------
# Imputation tests
# ---------------------------------------------------------------------------

def test_imputation_passes() -> None:
    """Imputation test must pass."""
    result = run_imputation()
    assert result["status"] == "PASS"


def test_imputation_sentinel_replaced() -> None:
    """Sentinel-coded positions must be replaced with non-zero values."""
    result = run_imputation()
    imputed = result["imputed_values"]
    assert imputed["(1,0)"] != 0.0
    assert imputed["(2,1)"] != 0.0
    assert imputed["(3,2)"] != 0.0


def test_imputation_values_equal_column_means() -> None:
    """Imputed values must equal column means of non-missing entries."""
    result = run_imputation()
    imputed = result["imputed_values"]
    expected = result["expected_col_means"]
    assert abs(imputed["(1,0)"] - expected["col0"]) < 1e-10
    assert abs(imputed["(2,1)"] - expected["col1"]) < 1e-10
    assert abs(imputed["(3,2)"] - expected["col2"]) < 1e-10


def test_imputation_api_translation_documented() -> None:
    """API translation from Imputer to SimpleImputer must be documented."""
    result = run_imputation()
    assert "SimpleImputer" in result["api_translation"]
    assert "Imputer" in result["api_translation"]


# ---------------------------------------------------------------------------
# Polynomial features tests
# ---------------------------------------------------------------------------

def test_polynomial_features_passes() -> None:
    """Polynomial features test must pass."""
    result = run_polynomial_features(degree=5)
    assert result["status"] == "PASS"


def test_polynomial_features_correct_count() -> None:
    """Feature count must match C(n_features + degree, degree)."""
    result = run_polynomial_features(degree=5)
    expected = comb(result["n_input_features"] + result["degree"], result["degree"])
    assert result["n_output_features"] == expected


def test_polynomial_features_increases_dimensionality() -> None:
    """Polynomial expansion must increase feature count."""
    result = run_polynomial_features(degree=5)
    assert result["n_output_features"] > result["n_input_features"]


def test_polynomial_features_preserves_row_count() -> None:
    """Polynomial expansion must not change number of samples."""
    result = run_polynomial_features(degree=5)
    assert result["output_shape"][0] == result["input_shape"][0]


def test_polynomial_features_degree_1() -> None:
    """Degree=1 should return same number of features plus bias."""
    result = run_polynomial_features(degree=1)
    assert result["status"] == "PASS"
    # degree=1, n_features=2: C(3,1) = 3 (1 bias + 2 features)
    assert result["n_output_features"] == 3


# ---------------------------------------------------------------------------
# OCR log tests
# ---------------------------------------------------------------------------

def test_preprocessing_ocr_log_not_empty() -> None:
    """Preprocessing OCR log must have entries."""
    assert len(PREPROCESSING_OCR_LOG) > 0


def test_preprocessing_ocr_log_has_imputer_entry() -> None:
    """OCR log must document Imputer → SimpleImputer translation."""
    tokens = [e["literal_ocr_token"] for e in PREPROCESSING_OCR_LOG]
    assert any("Imputer" in t for t in tokens)


def test_preprocessing_ocr_log_has_binarizer_entry() -> None:
    """OCR log must document ambiguous Binarizer threshold."""
    tokens = [e["literal_ocr_token"] for e in PREPROCESSING_OCR_LOG]
    assert any("Binarizer" in t for t in tokens)


# ---------------------------------------------------------------------------
# Master runner tests
# ---------------------------------------------------------------------------

def test_all_preprocessing_tests_pass() -> None:
    """All preprocessing validation tests must pass."""
    results = run_preprocessing_validation()
    assert results["summary"]["failed"] == 0
    assert results["summary"]["passed"] == results["summary"]["total_tests"]


def test_master_runner_has_confidence_summary() -> None:
    """Master runner must include a confidence summary."""
    results = run_preprocessing_validation()
    assert "confidence_summary" in results
    assert "unresolved" in results["confidence_summary"]
