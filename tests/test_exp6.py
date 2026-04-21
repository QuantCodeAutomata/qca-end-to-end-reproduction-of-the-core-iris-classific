"""
Tests for Experiment 6: Evaluation Metrics, Cross-Validation, and
Hyperparameter Search.

Validates:
  - Classification metrics block
  - Regression metrics block
  - Clustering metrics block
  - Cross-validation block
  - Grid search block
  - Randomized search block (n_iter=8, random_state=5)
"""

from __future__ import annotations

import pytest

from src.exp6_evaluation_metrics import (
    EVALUATION_OCR_LOG,
    run_classification_metrics,
    run_clustering_metrics,
    run_cross_validation,
    run_evaluation_validation,
    run_grid_search,
    run_randomized_search,
    run_regression_metrics,
)


# ---------------------------------------------------------------------------
# Classification metrics tests
# ---------------------------------------------------------------------------

def test_classification_metrics_passes() -> None:
    """Classification metrics block must pass."""
    result = run_classification_metrics()
    assert result["status"] == "PASS"


def test_classification_accuracy_in_range() -> None:
    """Classification accuracy must be in [0, 1]."""
    result = run_classification_metrics()
    assert 0.0 <= result["accuracy_score"] <= 1.0


def test_classification_scores_agree() -> None:
    """accuracy_score and classifier.score() must agree."""
    result = run_classification_metrics()
    assert result["scores_agree"] is True


def test_classification_confusion_matrix_present() -> None:
    """Confusion matrix must be present and 3x3 for Iris."""
    result = run_classification_metrics()
    cm = result["confusion_matrix"]
    assert len(cm) == 3
    assert all(len(row) == 3 for row in cm)


def test_classification_report_present() -> None:
    """Classification report must be a non-empty string."""
    result = run_classification_metrics()
    assert isinstance(result["classification_report"], str)
    assert len(result["classification_report"]) > 0


# ---------------------------------------------------------------------------
# Regression metrics tests
# ---------------------------------------------------------------------------

def test_regression_metrics_passes() -> None:
    """Regression metrics block must pass."""
    result = run_regression_metrics()
    assert result["status"] == "PASS"


def test_regression_mae_non_negative() -> None:
    """MAE must be non-negative."""
    result = run_regression_metrics()
    assert result["mae"] >= 0.0


def test_regression_mse_non_negative() -> None:
    """MSE must be non-negative."""
    result = run_regression_metrics()
    assert result["mse"] >= 0.0


def test_regression_r2_finite() -> None:
    """R2 must be a finite number."""
    import math
    result = run_regression_metrics()
    assert math.isfinite(result["r2"])


def test_regression_r2_reasonable() -> None:
    """R2 on synthetic regression data should be > 0.5."""
    result = run_regression_metrics()
    assert result["r2"] > 0.5


# ---------------------------------------------------------------------------
# Clustering metrics tests
# ---------------------------------------------------------------------------

def test_clustering_metrics_passes() -> None:
    """Clustering metrics block must pass."""
    result = run_clustering_metrics()
    assert result["status"] == "PASS"


def test_clustering_ari_in_range() -> None:
    """Adjusted Rand Index must be in [-1, 1]."""
    result = run_clustering_metrics()
    assert -1.0 <= result["adjusted_rand_score"] <= 1.0


def test_clustering_homogeneity_in_range() -> None:
    """Homogeneity score must be in [0, 1]."""
    result = run_clustering_metrics()
    assert 0.0 <= result["homogeneity_score"] <= 1.0


def test_clustering_vmeasure_in_range() -> None:
    """V-measure score must be in [0, 1]."""
    result = run_clustering_metrics()
    assert 0.0 <= result["v_measure_score"] <= 1.0


def test_clustering_note_present() -> None:
    """Clustering result must note that true labels are for external eval only."""
    result = run_clustering_metrics()
    assert "note" in result
    assert "external" in result["note"].lower()


# ---------------------------------------------------------------------------
# Cross-validation tests
# ---------------------------------------------------------------------------

def test_cross_validation_passes() -> None:
    """Cross-validation block must pass."""
    result = run_cross_validation()
    assert result["status"] == "PASS"


def test_cross_validation_fold_count() -> None:
    """Number of fold scores must equal cv."""
    result = run_cross_validation(cv=5)
    assert len(result["fold_scores"]) == 5


def test_cross_validation_scores_in_range() -> None:
    """All fold scores must be in [0, 1]."""
    result = run_cross_validation()
    assert all(0.0 <= s <= 1.0 for s in result["fold_scores"])


def test_cross_validation_mean_score_reasonable() -> None:
    """Mean CV score on Iris with KNN should be > 0.90."""
    result = run_cross_validation()
    assert result["mean_score"] > 0.90


def test_cross_validation_cv_provenance_documented() -> None:
    """CV fold count provenance must be documented."""
    result = run_cross_validation()
    assert "cv_provenance" in result
    assert "inferred" in result["cv_provenance"].lower()


# ---------------------------------------------------------------------------
# Grid search tests
# ---------------------------------------------------------------------------

def test_grid_search_passes() -> None:
    """Grid search block must pass."""
    result = run_grid_search()
    assert result["status"] == "PASS"


def test_grid_search_best_params_present() -> None:
    """Grid search must return best_params."""
    result = run_grid_search()
    assert "best_params" in result
    assert "n_neighbors" in result["best_params"]


def test_grid_search_best_score_in_range() -> None:
    """Grid search best CV score must be in [0, 1]."""
    result = run_grid_search()
    assert 0.0 <= result["best_cv_score"] <= 1.0


def test_grid_search_best_params_in_grid() -> None:
    """Best n_neighbors must be in the defined parameter grid."""
    result = run_grid_search()
    assert result["best_params"]["n_neighbors"] in result["param_grid"]["n_neighbors"]


def test_grid_search_param_grid_provenance() -> None:
    """Grid search param_grid provenance must be documented."""
    result = run_grid_search()
    assert "provenance" in result["param_grid_provenance"].lower() or "reconstructed" in result["param_grid_provenance"].lower()


# ---------------------------------------------------------------------------
# Randomized search tests
# ---------------------------------------------------------------------------

def test_randomized_search_passes() -> None:
    """Randomized search block must pass."""
    result = run_randomized_search()
    assert result["status"] == "PASS"


def test_randomized_search_n_iter_preserved() -> None:
    """Randomized search must use n_iter=8 from OCR source."""
    result = run_randomized_search(n_iter=8, random_state=5)
    assert result["n_iter"] == 8


def test_randomized_search_random_state_preserved() -> None:
    """Randomized search must use random_state=5 from OCR source."""
    result = run_randomized_search(n_iter=8, random_state=5)
    assert result["random_state"] == 5


def test_randomized_search_best_params_present() -> None:
    """Randomized search must return best_params."""
    result = run_randomized_search()
    assert "best_params" in result
    assert "n_neighbors" in result["best_params"]


def test_randomized_search_best_score_in_range() -> None:
    """Randomized search best CV score must be in [0, 1]."""
    result = run_randomized_search()
    assert 0.0 <= result["best_cv_score"] <= 1.0


def test_randomized_search_deterministic() -> None:
    """Randomized search with same random_state must produce same best_params."""
    r1 = run_randomized_search(n_iter=8, random_state=5)
    r2 = run_randomized_search(n_iter=8, random_state=5)
    assert r1["best_params"] == r2["best_params"]


# ---------------------------------------------------------------------------
# OCR log tests
# ---------------------------------------------------------------------------

def test_evaluation_ocr_log_not_empty() -> None:
    """Evaluation OCR log must have entries."""
    assert len(EVALUATION_OCR_LOG) > 0


def test_evaluation_ocr_log_has_n_iter_entry() -> None:
    """OCR log must document n_iter=8."""
    tokens = [e["literal_ocr_token"] for e in EVALUATION_OCR_LOG]
    assert any("n_iter=8" in t for t in tokens)


def test_evaluation_ocr_log_has_random_state_entry() -> None:
    """OCR log must document random_state=5."""
    tokens = [e["literal_ocr_token"] for e in EVALUATION_OCR_LOG]
    assert any("random_state=5" in t for t in tokens)


# ---------------------------------------------------------------------------
# Master runner tests
# ---------------------------------------------------------------------------

def test_all_evaluation_blocks_pass() -> None:
    """All evaluation and model-selection blocks must pass."""
    results = run_evaluation_validation()
    assert results["summary"]["failed"] == 0
    assert results["summary"]["passed"] == results["summary"]["total_blocks"]


def test_master_runner_has_discrepancy_report() -> None:
    """Master runner must include a discrepancy report."""
    results = run_evaluation_validation()
    assert "discrepancy_report" in results
    assert "directly_readable" in results["discrepancy_report"]
    assert "inferred_for_operational_completeness" in results["discrepancy_report"]
