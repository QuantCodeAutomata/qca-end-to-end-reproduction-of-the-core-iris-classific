"""
Tests for Experiment 7: OCR Reconstruction and Version-Compatibility Audit.

Validates:
  - Ambiguity table completeness and structure
  - Version compatibility matrix entries
  - Unresolved issues list
  - Environment probe results
  - Confidence level distribution
"""

from __future__ import annotations

import pytest

from src.exp7_ocr_reconstruction import (
    AMBIGUITY_TABLE,
    UNRESOLVED_ISSUES,
    VERSION_COMPAT_MATRIX,
    probe_environment,
    run_ocr_reconstruction_audit,
)


# ---------------------------------------------------------------------------
# Ambiguity table structure tests
# ---------------------------------------------------------------------------

def test_ambiguity_table_not_empty() -> None:
    """Ambiguity table must have entries."""
    assert len(AMBIGUITY_TABLE) > 0


def test_ambiguity_table_required_columns() -> None:
    """Every ambiguity table entry must have required columns."""
    required_keys = [
        "source_snippet",
        "normalized_token",
        "likely_intended_object",
        "object_type",
        "confidence",
        "rationale",
        "implementation_action",
        "unresolved",
    ]
    for entry in AMBIGUITY_TABLE:
        for key in required_keys:
            assert key in entry, f"Missing key '{key}' in entry: {entry}"


def test_ambiguity_table_confidence_values() -> None:
    """Confidence levels must be high, medium, or low."""
    valid_levels = {"high", "medium", "low"}
    for entry in AMBIGUITY_TABLE:
        assert entry["confidence"] in valid_levels, (
            f"Invalid confidence '{entry['confidence']}' in: {entry['source_snippet']}"
        )


def test_ambiguity_table_unresolved_values() -> None:
    """Unresolved field must be 'true' or 'false'."""
    for entry in AMBIGUITY_TABLE:
        assert entry["unresolved"] in ("true", "false"), (
            f"Invalid unresolved value in: {entry['source_snippet']}"
        )


def test_ambiguity_table_has_train_test_split_entry() -> None:
    """Ambiguity table must map train_best_split → train_test_split."""
    snippets = [e["source_snippet"] for e in AMBIGUITY_TABLE]
    assert any("train_best_split" in s for s in snippets)


def test_ambiguity_table_has_x_best_entry() -> None:
    """Ambiguity table must map X_best → X_test."""
    snippets = [e["source_snippet"] for e in AMBIGUITY_TABLE]
    assert any("X_best" in s for s in snippets)


def test_ambiguity_table_has_y_best_entry() -> None:
    """Ambiguity table must map y_best → y_test."""
    snippets = [e["source_snippet"] for e in AMBIGUITY_TABLE]
    assert any("y_best" in s for s in snippets)


def test_ambiguity_table_has_gaussiannb_entry() -> None:
    """Ambiguity table must map GaussianBB → GaussianNB."""
    snippets = [e["source_snippet"] for e in AMBIGUITY_TABLE]
    assert any("GaussianBB" in s for s in snippets)


def test_ambiguity_table_has_pca_entry() -> None:
    """Ambiguity table must document PCA ambiguity."""
    snippets = [e["source_snippet"] for e in AMBIGUITY_TABLE]
    assert any("PCA" in s for s in snippets)


def test_ambiguity_table_has_binarizer_entry() -> None:
    """Ambiguity table must document Binarizer threshold ambiguity."""
    snippets = [e["source_snippet"] for e in AMBIGUITY_TABLE]
    assert any("Binarizer" in s for s in snippets)


def test_ambiguity_table_majority_high_confidence() -> None:
    """Majority of mappings should be high confidence."""
    high = sum(1 for e in AMBIGUITY_TABLE if e["confidence"] == "high")
    total = len(AMBIGUITY_TABLE)
    assert high / total > 0.5, f"Less than 50% high confidence: {high}/{total}"


# ---------------------------------------------------------------------------
# Version compatibility matrix tests
# ---------------------------------------------------------------------------

def test_version_compat_matrix_not_empty() -> None:
    """Version compatibility matrix must have entries."""
    assert len(VERSION_COMPAT_MATRIX) > 0


def test_version_compat_matrix_has_simpleimputer() -> None:
    """Version compat matrix must document SimpleImputer replacing Imputer."""
    objects = [e["object"] for e in VERSION_COMPAT_MATRIX]
    assert any("SimpleImputer" in o for o in objects)


def test_version_compat_matrix_has_kmeans_entry() -> None:
    """Version compat matrix must document KMeans n_init default change."""
    objects = [e["object"] for e in VERSION_COMPAT_MATRIX]
    assert any("KMeans" in o for o in objects)


def test_version_compat_matrix_required_fields() -> None:
    """Every compat matrix entry must have required fields."""
    required_keys = ["object", "exists_in_1_5_1", "deprecated", "replacement_required"]
    for entry in VERSION_COMPAT_MATRIX:
        for key in required_keys:
            assert key in entry, f"Missing key '{key}' in: {entry}"


# ---------------------------------------------------------------------------
# Unresolved issues tests
# ---------------------------------------------------------------------------

def test_unresolved_issues_not_empty() -> None:
    """Unresolved issues list must have entries."""
    assert len(UNRESOLVED_ISSUES) > 0


def test_unresolved_issues_has_binarizer() -> None:
    """Unresolved issues must include Binarizer threshold."""
    items = [e["item"] for e in UNRESOLVED_ISSUES]
    assert any("Binarizer" in i or "threshold" in i.lower() for i in items)


def test_unresolved_issues_has_pca() -> None:
    """Unresolved issues must include PCA parameter ambiguity."""
    items = [e["item"] for e in UNRESOLVED_ISSUES]
    assert any("PCA" in i for i in items)


def test_unresolved_issues_required_fields() -> None:
    """Every unresolved issue must have item, ocr_text, status, and notes."""
    required_keys = ["item", "ocr_text", "status", "notes"]
    for entry in UNRESOLVED_ISSUES:
        for key in required_keys:
            assert key in entry, f"Missing key '{key}' in: {entry}"


# ---------------------------------------------------------------------------
# Environment probe tests
# ---------------------------------------------------------------------------

def test_environment_probe_runs() -> None:
    """Environment probe must run without errors."""
    result = probe_environment()
    assert "environment" in result
    assert "object_probes" in result


def test_environment_probe_sklearn_version() -> None:
    """Environment probe must detect sklearn 1.5.1."""
    result = probe_environment()
    assert result["environment"]["sklearn_version"] == "1.5.1"


def test_environment_probe_all_objects_exist() -> None:
    """All probed sklearn objects must exist in the environment."""
    result = probe_environment()
    failures = [
        p for p in result["object_probes"]
        if p["status"] == "FAIL"
    ]
    assert len(failures) == 0, f"Missing objects: {[f['object'] for f in failures]}"


def test_environment_probe_imputer_absent() -> None:
    """Deprecated Imputer class must be absent (removed in sklearn 0.22)."""
    result = probe_environment()
    imputer_probes = [
        p for p in result["object_probes"]
        if "Imputer (deprecated" in p.get("object", "")
    ]
    if imputer_probes:
        assert imputer_probes[0]["exists"] == "False" or imputer_probes[0]["status"] == "EXPECTED_ABSENT"


# ---------------------------------------------------------------------------
# Master runner tests
# ---------------------------------------------------------------------------

def test_master_runner_runs() -> None:
    """Master runner must complete without errors."""
    results = run_ocr_reconstruction_audit()
    assert results is not None


def test_master_runner_confidence_summary() -> None:
    """Master runner must include confidence summary."""
    results = run_ocr_reconstruction_audit()
    cs = results["confidence_summary"]
    assert "high" in cs
    assert "medium" in cs
    assert "low" in cs
    assert "total_mappings" in cs
    assert "unresolved_count" in cs


def test_master_runner_probe_summary() -> None:
    """Master runner must include probe summary."""
    results = run_ocr_reconstruction_audit()
    ps = results["probe_summary"]
    assert "total_probes" in ps
    assert "passed" in ps
    assert "failed" in ps


def test_master_runner_all_probes_pass() -> None:
    """All object probes must pass in master runner."""
    results = run_ocr_reconstruction_audit()
    assert results["probe_summary"]["failed"] == 0


def test_master_runner_high_confidence_majority() -> None:
    """Majority of OCR mappings must be high confidence."""
    results = run_ocr_reconstruction_audit()
    cs = results["confidence_summary"]
    assert cs["high"] > cs["medium"] + cs["low"]
