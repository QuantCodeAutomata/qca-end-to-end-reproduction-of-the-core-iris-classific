"""
Experiment 3: Independent Validation of Preprocessing Components Listed
in the OCR-Degraded Cheat Sheet.

Tests each preprocessing block independently:
  - StandardScaler (standardization)
  - Normalizer (normalization)
  - Binarizer (binarization)
  - LabelEncoder (label encoding)
  - SimpleImputer (mean imputation; replaces deprecated Imputer)
  - PolynomialFeatures (polynomial feature expansion, degree=5)

OCR Reconstruction Log (preprocessing-specific):
  Imputer(missing_values=0, strategy='mean', noise=0)
    → SimpleImputer(missing_values=0, strategy='mean')
    Note: 'noise=0' interpreted as 'axis=0' (OCR corruption); SimpleImputer
          does not accept axis parameter — column-wise mean is the default.
  Binarizer threshold: '0.92(52)' → threshold=0.5 (inferred; marked ambiguous)
  PolynomialFeatures degree=5: high-confidence from OCR

# Using scikit-learn preprocessing module — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    Binarizer,
    LabelEncoder,
    Normalizer,
    PolynomialFeatures,
    StandardScaler,
)


# ---------------------------------------------------------------------------
# OCR Reconstruction Log (preprocessing-specific)
# ---------------------------------------------------------------------------

PREPROCESSING_OCR_LOG: list[dict[str, str]] = [
    {
        "literal_ocr_token": "Imputer(missing_values=0, strategy='mean', noise=0)",
        "interpreted_object": "SimpleImputer(missing_values=0, strategy='mean')",
        "confidence": "medium",
        "rationale": (
            "'noise=0' is likely OCR corruption of 'axis=0'; SimpleImputer does not "
            "accept axis — column-wise mean is the default behavior. "
            "Imputer class was deprecated in sklearn 0.20 and removed in 0.22; "
            "SimpleImputer is the modern replacement."
        ),
        "implementation_action": "Use SimpleImputer(missing_values=0, strategy='mean')",
        "unresolved": "false",
    },
    {
        "literal_ocr_token": "Binarizer threshold: '0.92(52)'",
        "interpreted_object": "Binarizer(threshold=0.5)",
        "confidence": "low",
        "rationale": (
            "Threshold text is corrupted; '0.92(52)' cannot be reliably decoded. "
            "Using threshold=0.5 as a demonstrable placeholder."
        ),
        "implementation_action": "Binarizer(threshold=0.5); mark as inferred",
        "unresolved": "true",
    },
    {
        "literal_ocr_token": "PolynomialFeatures degree=5",
        "interpreted_object": "PolynomialFeatures(degree=5)",
        "confidence": "high",
        "rationale": "Degree=5 appears clearly in OCR text.",
        "implementation_action": "PolynomialFeatures(degree=5)",
        "unresolved": "false",
    },
    {
        "literal_ocr_token": "Normalizer (norm not specified)",
        "interpreted_object": "Normalizer(norm='l2')",
        "confidence": "high",
        "rationale": "sklearn default norm is 'l2'; source does not override.",
        "implementation_action": "Normalizer() with default norm='l2'",
        "unresolved": "false",
    },
]


# ---------------------------------------------------------------------------
# Test 1: Standardization
# ---------------------------------------------------------------------------

def test_standardization() -> dict[str, Any]:
    """
    Validate StandardScaler: fit on training data only, transform train and test.

    Verifies that transformed training features are approximately zero-mean
    and unit-variance per feature.

    Returns
    -------
    dict with input/output shapes, mean/std checks, and pass/fail status
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 4)) * 5 + 3  # non-zero mean, non-unit variance

    X_train, X_test = train_test_split(X, test_size=0.2, random_state=0)

    scaler = StandardScaler()
    scaler.fit(X_train)  # fit on training data ONLY
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Training features should be approximately centered and scaled
    train_means = X_train_scaled.mean(axis=0)
    train_stds = X_train_scaled.std(axis=0)

    assert np.allclose(train_means, 0, atol=1e-10), f"Train means not ~0: {train_means}"
    assert np.allclose(train_stds, 1, atol=1e-10), f"Train stds not ~1: {train_stds}"
    assert X_train_scaled.shape == X_train.shape
    assert X_test_scaled.shape == X_test.shape

    return {
        "test": "standardization",
        "input_shape": list(X.shape),
        "train_shape": list(X_train_scaled.shape),
        "test_shape": list(X_test_scaled.shape),
        "train_feature_means": train_means.tolist(),
        "train_feature_stds": train_stds.tolist(),
        "leakage_check": "scaler fitted on X_train only",
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Test 2: Normalization
# ---------------------------------------------------------------------------

def test_normalization() -> dict[str, Any]:
    """
    Validate Normalizer: each transformed row should have unit L2 norm.

    Returns
    -------
    dict with row-norm statistics and pass/fail status
    """
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 6))

    normalizer = Normalizer(norm="l2")  # sklearn default
    X_norm = normalizer.fit_transform(X)

    row_norms = np.linalg.norm(X_norm, axis=1)
    assert np.allclose(row_norms, 1.0, atol=1e-10), f"Row norms not ~1: {row_norms[:5]}"
    assert X_norm.shape == X.shape

    return {
        "test": "normalization",
        "norm_used": "l2",
        "input_shape": list(X.shape),
        "output_shape": list(X_norm.shape),
        "row_norm_min": float(row_norms.min()),
        "row_norm_max": float(row_norms.max()),
        "row_norm_mean": float(row_norms.mean()),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Test 3: Binarization
# ---------------------------------------------------------------------------

def test_binarization(threshold: float = 0.5) -> dict[str, Any]:
    """
    Validate Binarizer: output should contain only 0 and 1 values.

    Parameters
    ----------
    threshold : binarization threshold (0.5 inferred; OCR source ambiguous)

    Returns
    -------
    dict with unique values check and pass/fail status
    """
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 2, (30, 4))

    binarizer = Binarizer(threshold=threshold)
    X_bin = binarizer.fit_transform(X)

    unique_vals = np.unique(X_bin)
    assert set(unique_vals).issubset({0.0, 1.0}), f"Non-binary values: {unique_vals}"
    assert X_bin.shape == X.shape

    return {
        "test": "binarization",
        "threshold": threshold,
        "threshold_provenance": "inferred (OCR source ambiguous: '0.92(52)')",
        "input_shape": list(X.shape),
        "output_shape": list(X_bin.shape),
        "unique_output_values": unique_vals.tolist(),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Test 4: Label Encoding
# ---------------------------------------------------------------------------

def test_label_encoding() -> dict[str, Any]:
    """
    Validate LabelEncoder: maps categorical strings to integers and back.

    Returns
    -------
    dict with encoding map, inverse-transform check, and pass/fail status
    """
    labels = np.array(["setosa", "versicolor", "virginica",
                        "setosa", "virginica", "versicolor"])

    le = LabelEncoder()
    encoded = le.fit_transform(labels)
    recovered = le.inverse_transform(encoded)

    assert np.array_equal(recovered, labels), "Inverse transform did not recover original labels"
    assert set(encoded).issubset(set(range(len(le.classes_)))), "Encoded values out of range"

    encoding_map = {cls: int(le.transform([cls])[0]) for cls in le.classes_}

    return {
        "test": "label_encoding",
        "original_labels": labels.tolist(),
        "encoded_labels": encoded.tolist(),
        "classes": le.classes_.tolist(),
        "encoding_map": encoding_map,
        "inverse_transform_matches": bool(np.array_equal(recovered, labels)),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Test 5: Imputation
# ---------------------------------------------------------------------------

def test_imputation() -> dict[str, Any]:
    """
    Validate SimpleImputer with missing_values=0, strategy='mean'.

    OCR literal: Imputer(missing_values=0, strategy='mean', noise=0)
    Operational: SimpleImputer(missing_values=0, strategy='mean')
    Note: 'noise=0' interpreted as 'axis=0'; SimpleImputer uses column-wise
          mean by default. Imputer class removed in sklearn 0.22.

    Returns
    -------
    dict with imputation check and pass/fail status
    """
    # Create matrix with 0 as the missing-value sentinel
    X = np.array([
        [1.0, 2.0, 3.0],
        [0.0, 5.0, 6.0],   # row 1, col 0 is missing
        [7.0, 0.0, 9.0],   # row 2, col 1 is missing
        [4.0, 8.0, 0.0],   # row 3, col 2 is missing
    ])

    # OCR literal record (for audit)
    ocr_literal = "Imputer(missing_values=0, strategy='mean', noise=0)"
    # Operational reconstruction
    imputer = SimpleImputer(missing_values=0, strategy="mean")
    X_imputed = imputer.fit_transform(X)

    # Verify sentinel positions are replaced (no zeros remain where they were)
    assert X_imputed[1, 0] != 0.0, "Missing value at (1,0) not imputed"
    assert X_imputed[2, 1] != 0.0, "Missing value at (2,1) not imputed"
    assert X_imputed[3, 2] != 0.0, "Missing value at (3,2) not imputed"
    assert X_imputed.shape == X.shape

    # Verify imputed values equal column means of non-missing entries
    col0_mean = np.mean([1.0, 7.0, 4.0])  # non-zero values in col 0
    col1_mean = np.mean([2.0, 5.0, 8.0])  # non-zero values in col 1
    col2_mean = np.mean([3.0, 6.0, 9.0])  # non-zero values in col 2

    assert abs(X_imputed[1, 0] - col0_mean) < 1e-10
    assert abs(X_imputed[2, 1] - col1_mean) < 1e-10
    assert abs(X_imputed[3, 2] - col2_mean) < 1e-10

    return {
        "test": "imputation",
        "ocr_literal": ocr_literal,
        "operational_reconstruction": "SimpleImputer(missing_values=0, strategy='mean')",
        "api_translation": "Imputer (removed sklearn 0.22) → SimpleImputer",
        "noise_0_interpretation": "axis=0 (column-wise mean); parameter not accepted by SimpleImputer",
        "input_shape": list(X.shape),
        "output_shape": list(X_imputed.shape),
        "imputed_values": {
            "(1,0)": float(X_imputed[1, 0]),
            "(2,1)": float(X_imputed[2, 1]),
            "(3,2)": float(X_imputed[3, 2]),
        },
        "expected_col_means": {
            "col0": col0_mean,
            "col1": col1_mean,
            "col2": col2_mean,
        },
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Test 6: Polynomial Features
# ---------------------------------------------------------------------------

def test_polynomial_features(degree: int = 5) -> dict[str, Any]:
    """
    Validate PolynomialFeatures with degree=5 (high-confidence from OCR).

    Verifies that feature count increases as expected.

    Parameters
    ----------
    degree : polynomial degree (5 from OCR source)

    Returns
    -------
    dict with feature count check and pass/fail status
    """
    rng = np.random.default_rng(3)
    n_input_features = 2
    X = rng.standard_normal((20, n_input_features))

    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)

    # Expected number of output features for degree d and n input features:
    # C(n + d, d) = (n+d)! / (n! * d!)
    from math import comb
    expected_n_features = comb(n_input_features + degree, degree)

    assert X_poly.shape[0] == X.shape[0], "Row count changed"
    assert X_poly.shape[1] == expected_n_features, (
        f"Expected {expected_n_features} features, got {X_poly.shape[1]}"
    )
    assert X_poly.shape[1] > X.shape[1], "Feature count did not increase"

    return {
        "test": "polynomial_features",
        "degree": degree,
        "input_shape": list(X.shape),
        "output_shape": list(X_poly.shape),
        "n_input_features": n_input_features,
        "n_output_features": X_poly.shape[1],
        "expected_n_output_features": expected_n_features,
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------

def run_preprocessing_validation() -> dict[str, Any]:
    """
    Run all preprocessing validation tests and collect results.

    Returns
    -------
    dict with individual test results, OCR log, and summary
    """
    test_results = []
    errors = []

    for test_fn in [
        test_standardization,
        test_normalization,
        test_binarization,
        test_label_encoding,
        test_imputation,
        test_polynomial_features,
    ]:
        try:
            result = test_fn()
            test_results.append(result)
        except Exception as exc:
            errors.append({"test": test_fn.__name__, "error": str(exc)})
            test_results.append({
                "test": test_fn.__name__,
                "status": "FAIL",
                "error": str(exc),
            })

    n_pass = sum(1 for r in test_results if r.get("status") == "PASS")
    n_fail = sum(1 for r in test_results if r.get("status") == "FAIL")

    # Confidence summary
    confidence_summary = {
        "directly_readable": ["StandardScaler", "Normalizer", "LabelEncoder",
                               "PolynomialFeatures(degree=5)"],
        "high_confidence_inferred": ["Normalizer(norm='l2') default"],
        "medium_confidence_inferred": ["SimpleImputer replacing Imputer",
                                       "noise=0 → axis=0 interpretation"],
        "unresolved": ["Binarizer threshold (OCR: '0.92(52)')"],
    }

    return {
        "test_results": test_results,
        "ocr_reconstruction_log": PREPROCESSING_OCR_LOG,
        "confidence_summary": confidence_summary,
        "summary": {
            "total_tests": len(test_results),
            "passed": n_pass,
            "failed": n_fail,
        },
    }


# ---------------------------------------------------------------------------
# Save Outputs
# ---------------------------------------------------------------------------

def save_results(results: dict[str, Any], output_dir: str | Path = "results") -> None:
    """
    Persist experiment 3 results to JSON.

    Parameters
    ----------
    results    : dict returned by run_preprocessing_validation()
    output_dir : directory path for output files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "exp3_results.json", "w") as f:
        json.dump(results, f, indent=2)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_preprocessing_validation()
    save_results(results)
    print(f"Tests passed: {results['summary']['passed']} / {results['summary']['total_tests']}")
    for r in results["test_results"]:
        status = r.get("status", "UNKNOWN")
        name = r.get("test", "unknown")
        print(f"  [{status}] {name}")
