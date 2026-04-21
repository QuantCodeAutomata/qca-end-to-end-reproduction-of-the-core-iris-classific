"""
Experiment 7: OCR Reconstruction, Ambiguity Logging, and Version-Compatibility
Audit for the scikit-learn Cheat Sheet.

Produces a formal documentation artifact that:
  - Preserves literal OCR text
  - Maps corrupted tokens to likely sklearn objects
  - Assigns confidence levels (high/medium/low)
  - Identifies unresolved ambiguities
  - Audits version-compatibility for all inferred objects

This experiment is documentation-centric and does not require model fitting.
"""

from __future__ import annotations

import importlib
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn


# ---------------------------------------------------------------------------
# Ambiguity Table
# ---------------------------------------------------------------------------

AMBIGUITY_TABLE: list[dict[str, str]] = [
    # ── Core workflow tokens ──────────────────────────────────────────────
    {
        "source_snippet": "allearn",
        "normalized_token": "sklearn",
        "likely_intended_object": "sklearn (package)",
        "object_type": "module",
        "confidence": "high",
        "rationale": "Single-character OCR corruption of 'sklearn'; canonical import.",
        "implementation_action": "import sklearn",
        "unresolved": "false",
    },
    {
        "source_snippet": "train_best_split",
        "normalized_token": "train_test_split",
        "likely_intended_object": "sklearn.model_selection.train_test_split",
        "object_type": "function",
        "confidence": "high",
        "rationale": "'best' is OCR corruption of 'test'; standard split function.",
        "implementation_action": "from sklearn.model_selection import train_test_split",
        "unresolved": "false",
    },
    {
        "source_snippet": "X_best",
        "normalized_token": "X_test",
        "likely_intended_object": "X_test (variable)",
        "object_type": "variable",
        "confidence": "high",
        "rationale": "Consistent with train_best_split → train_test_split mapping.",
        "implementation_action": "X_train, X_test, y_train, y_test = train_test_split(...)",
        "unresolved": "false",
    },
    {
        "source_snippet": "y_best",
        "normalized_token": "y_test",
        "likely_intended_object": "y_test (variable)",
        "object_type": "variable",
        "confidence": "high",
        "rationale": "Consistent with X_best → X_test mapping.",
        "implementation_action": "X_train, X_test, y_train, y_test = train_test_split(...)",
        "unresolved": "false",
    },
    {
        "source_snippet": "datasets (add_iris)",
        "normalized_token": "datasets.load_iris()",
        "likely_intended_object": "sklearn.datasets.load_iris",
        "object_type": "function",
        "confidence": "high",
        "rationale": "'add_iris' is OCR corruption of 'load_iris'; standard Iris loader.",
        "implementation_action": "from sklearn.datasets import load_iris; iris = load_iris()",
        "unresolved": "false",
    },
    {
        "source_snippet": "KNN classifier token (corrupted)",
        "normalized_token": "KNeighborsClassifier",
        "likely_intended_object": "sklearn.neighbors.KNeighborsClassifier(n_neighbors=5)",
        "object_type": "class",
        "confidence": "high",
        "rationale": "n_neighbors=5 clearly readable; standard KNN classifier.",
        "implementation_action": "KNeighborsClassifier(n_neighbors=5)",
        "unresolved": "false",
    },
    {
        "source_snippet": "random_state=32",
        "normalized_token": "random_state=32",
        "likely_intended_object": "random_state parameter",
        "object_type": "parameter",
        "confidence": "high",
        "rationale": "Directly readable from source.",
        "implementation_action": "train_test_split(..., random_state=32)",
        "unresolved": "false",
    },
    {
        "source_snippet": "test_size (not specified)",
        "normalized_token": "test_size=default",
        "likely_intended_object": "test_size parameter",
        "object_type": "parameter",
        "confidence": "medium",
        "rationale": (
            "Source does not specify test_size; sklearn 1.5.1 default is 0.25. "
            "Omitted to rely on version default."
        ),
        "implementation_action": "Omit test_size; document sklearn version default",
        "unresolved": "false",
    },
    # ── Preprocessing tokens ──────────────────────────────────────────────
    {
        "source_snippet": "predict.preba",
        "normalized_token": "predict_proba",
        "likely_intended_object": "estimator.predict_proba",
        "object_type": "function",
        "confidence": "medium",
        "rationale": (
            "OCR corruption; 'preba' → 'proba'. SVC requires probability=True; "
            "source mentions it generically."
        ),
        "implementation_action": "Conditional; document SVC probability requirement",
        "unresolved": "false",
    },
    {
        "source_snippet": "GaussianBB",
        "normalized_token": "GaussianNB",
        "likely_intended_object": "sklearn.naive_bayes.GaussianNB",
        "object_type": "class",
        "confidence": "high",
        "rationale": "'BB' is OCR corruption of 'NB' (Naive Bayes).",
        "implementation_action": "from sklearn.naive_bayes import GaussianNB",
        "unresolved": "false",
    },
    {
        "source_snippet": "classification_reports",
        "normalized_token": "classification_report",
        "likely_intended_object": "sklearn.metrics.classification_report",
        "object_type": "function",
        "confidence": "high",
        "rationale": "Trailing 's' is OCR artifact.",
        "implementation_action": "from sklearn.metrics import classification_report",
        "unresolved": "false",
    },
    {
        "source_snippet": "confusion_metric",
        "normalized_token": "confusion_matrix",
        "likely_intended_object": "sklearn.metrics.confusion_matrix",
        "object_type": "function",
        "confidence": "high",
        "rationale": "'metric' → 'matrix'; common OCR substitution.",
        "implementation_action": "from sklearn.metrics import confusion_matrix",
        "unresolved": "false",
    },
    {
        "source_snippet": "GridSearch(X",
        "normalized_token": "GridSearchCV",
        "likely_intended_object": "sklearn.model_selection.GridSearchCV",
        "object_type": "class",
        "confidence": "high",
        "rationale": "Truncated token; 'CV' suffix standard for sklearn search.",
        "implementation_action": "from sklearn.model_selection import GridSearchCV",
        "unresolved": "false",
    },
    {
        "source_snippet": "RandomizedSearch(X",
        "normalized_token": "RandomizedSearchCV",
        "likely_intended_object": "sklearn.model_selection.RandomizedSearchCV",
        "object_type": "class",
        "confidence": "high",
        "rationale": "Truncated token; 'CV' suffix standard for sklearn search.",
        "implementation_action": "from sklearn.model_selection import RandomizedSearchCV",
        "unresolved": "false",
    },
    {
        "source_snippet": "Imputer(missing_values=0, strategy='mean', noise=0)",
        "normalized_token": "SimpleImputer(missing_values=0, strategy='mean')",
        "likely_intended_object": "sklearn.impute.SimpleImputer",
        "object_type": "class",
        "confidence": "medium",
        "rationale": (
            "Imputer removed in sklearn 0.22; SimpleImputer is the replacement. "
            "'noise=0' interpreted as 'axis=0' (OCR corruption); not a valid "
            "SimpleImputer parameter — column-wise mean is the default."
        ),
        "implementation_action": "SimpleImputer(missing_values=0, strategy='mean')",
        "unresolved": "false",
    },
    {
        "source_snippet": "Binarizer threshold: '0.92(52)'",
        "normalized_token": "Binarizer(threshold=0.5)",
        "likely_intended_object": "sklearn.preprocessing.Binarizer",
        "object_type": "class",
        "confidence": "low",
        "rationale": (
            "Threshold text is corrupted; '0.92(52)' cannot be reliably decoded. "
            "Using threshold=0.5 as a demonstrable placeholder."
        ),
        "implementation_action": "Binarizer(threshold=0.5); mark as inferred",
        "unresolved": "true",
    },
    {
        "source_snippet": "PCA(n, components=8, 95)",
        "normalized_token": "PCA(n_components=0.95) or PCA(n_components=8)",
        "likely_intended_object": "sklearn.decomposition.PCA",
        "object_type": "class",
        "confidence": "medium",
        "rationale": (
            "OCR text is corrupted; '8, 95' could mean n_components=8 or "
            "n_components=0.95. Both interpretations implemented."
        ),
        "implementation_action": "Run both; primary=PCA(n_components=0.95)",
        "unresolved": "true",
    },
    {
        "source_snippet": "KMeans(n_clusters=5, random_state=8)",
        "normalized_token": "KMeans(n_clusters=5, random_state=8)",
        "likely_intended_object": "sklearn.cluster.KMeans",
        "object_type": "class",
        "confidence": "high",
        "rationale": "Both parameters appear clearly in OCR text.",
        "implementation_action": "KMeans(n_clusters=5, random_state=8, n_init='auto')",
        "unresolved": "false",
    },
    {
        "source_snippet": "cv argument (corrupted)",
        "normalized_token": "cv=5",
        "likely_intended_object": "cv parameter",
        "object_type": "parameter",
        "confidence": "medium",
        "rationale": "cv=5 is the sklearn default and most common choice.",
        "implementation_action": "cv=5; log as inferred",
        "unresolved": "false",
    },
    {
        "source_snippet": "n_iter=8",
        "normalized_token": "n_iter=8",
        "likely_intended_object": "n_iter parameter (RandomizedSearchCV)",
        "object_type": "parameter",
        "confidence": "high",
        "rationale": "Directly readable from source.",
        "implementation_action": "RandomizedSearchCV(..., n_iter=8, ...)",
        "unresolved": "false",
    },
    {
        "source_snippet": "random_state=5",
        "normalized_token": "random_state=5",
        "likely_intended_object": "random_state parameter (RandomizedSearchCV)",
        "object_type": "parameter",
        "confidence": "high",
        "rationale": "Directly readable from source.",
        "implementation_action": "RandomizedSearchCV(..., random_state=5)",
        "unresolved": "false",
    },
    {
        "source_snippet": "PolynomialFeatures degree=5",
        "normalized_token": "PolynomialFeatures(degree=5)",
        "likely_intended_object": "sklearn.preprocessing.PolynomialFeatures",
        "object_type": "class",
        "confidence": "high",
        "rationale": "Degree=5 appears clearly in OCR text.",
        "implementation_action": "PolynomialFeatures(degree=5)",
        "unresolved": "false",
    },
    {
        "source_snippet": "synthetic matrix shape (18, 52)",
        "normalized_token": "(18, 52)",
        "likely_intended_object": "X.shape",
        "object_type": "variable",
        "confidence": "high",
        "rationale": "Shape appears clearly in OCR text.",
        "implementation_action": "np.random.default_rng(seed).standard_normal((18, 52))",
        "unresolved": "false",
    },
]


# ---------------------------------------------------------------------------
# Version Compatibility Matrix
# ---------------------------------------------------------------------------

VERSION_COMPAT_MATRIX: list[dict[str, str]] = [
    {
        "object": "sklearn.impute.SimpleImputer",
        "replaces": "sklearn.preprocessing.Imputer (removed 0.22)",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "true",
        "notes": "Imputer removed; SimpleImputer is the modern API.",
    },
    {
        "object": "train_test_split default test_size",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": "Default is 0.25 in sklearn 1.5.1; was 0.25 since 0.20.",
    },
    {
        "object": "KMeans n_init default",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": (
            "Default changed from 10 to 'warn' in 1.2, then to 'auto' in 1.4. "
            "Using n_init='auto' explicitly to avoid version-dependent warnings."
        ),
    },
    {
        "object": "SVC probability support",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": "SVC requires probability=True to enable predict_proba; default is False.",
    },
    {
        "object": "PCA n_components syntax",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": (
            "Both float (variance threshold) and int (component count) are valid. "
            "OCR source is ambiguous; both interpretations implemented."
        ),
    },
    {
        "object": "sklearn.preprocessing.StandardScaler",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": "Stable API; no changes relevant to this workflow.",
    },
    {
        "object": "sklearn.preprocessing.Normalizer",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": "Stable API.",
    },
    {
        "object": "sklearn.preprocessing.Binarizer",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": "Stable API; threshold parameter is ambiguous in OCR source.",
    },
    {
        "object": "sklearn.preprocessing.LabelEncoder",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": "Stable API.",
    },
    {
        "object": "sklearn.preprocessing.PolynomialFeatures",
        "replaces": "N/A",
        "exists_in_1_5_1": "true",
        "deprecated": "false",
        "replacement_required": "false",
        "notes": "Stable API; degree=5 from OCR source.",
    },
]


# ---------------------------------------------------------------------------
# Unresolved Issues
# ---------------------------------------------------------------------------

UNRESOLVED_ISSUES: list[dict[str, str]] = [
    {
        "item": "Binarizer threshold",
        "ocr_text": "0.92(52)",
        "status": "unresolved",
        "notes": "Cannot reliably decode; using 0.5 as placeholder.",
    },
    {
        "item": "PCA parameter list",
        "ocr_text": "PCA(n, components=8, 95)",
        "status": "unresolved",
        "notes": "Two interpretations implemented; primary is n_components=0.95.",
    },
    {
        "item": "Cross-validation fold count",
        "ocr_text": "cv argument (corrupted)",
        "status": "inferred",
        "notes": "cv=5 used as sklearn default; source text not recoverable.",
    },
    {
        "item": "GridSearchCV parameter grid",
        "ocr_text": "parameter grid (corrupted)",
        "status": "inferred",
        "notes": "{'n_neighbors': [3,5,7,9,11]} used as operational reconstruction.",
    },
    {
        "item": "RandomizedSearchCV parameter distributions",
        "ocr_text": "parameter distributions (corrupted)",
        "status": "inferred",
        "notes": "{'n_neighbors': range(1,21)} used as operational reconstruction.",
    },
]


# ---------------------------------------------------------------------------
# Environment Probe
# ---------------------------------------------------------------------------

def probe_environment() -> dict[str, Any]:
    """
    Probe the runtime environment and verify inferred sklearn objects exist.

    Returns
    -------
    dict with environment metadata and object existence checks
    """
    env = {
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "platform": platform.platform(),
    }

    # Probe each inferred object
    probes = [
        ("sklearn.model_selection", "train_test_split"),
        ("sklearn.model_selection", "GridSearchCV"),
        ("sklearn.model_selection", "RandomizedSearchCV"),
        ("sklearn.model_selection", "cross_val_score"),
        ("sklearn.preprocessing", "StandardScaler"),
        ("sklearn.preprocessing", "Normalizer"),
        ("sklearn.preprocessing", "Binarizer"),
        ("sklearn.preprocessing", "LabelEncoder"),
        ("sklearn.preprocessing", "PolynomialFeatures"),
        ("sklearn.impute", "SimpleImputer"),
        ("sklearn.neighbors", "KNeighborsClassifier"),
        ("sklearn.svm", "SVC"),
        ("sklearn.naive_bayes", "GaussianNB"),
        ("sklearn.linear_model", "LinearRegression"),
        ("sklearn.decomposition", "PCA"),
        ("sklearn.cluster", "KMeans"),
        ("sklearn.metrics", "accuracy_score"),
        ("sklearn.metrics", "classification_report"),
        ("sklearn.metrics", "confusion_matrix"),
        ("sklearn.metrics", "mean_absolute_error"),
        ("sklearn.metrics", "mean_squared_error"),
        ("sklearn.metrics", "r2_score"),
        ("sklearn.metrics", "adjusted_rand_score"),
        ("sklearn.metrics", "homogeneity_score"),
        ("sklearn.metrics", "v_measure_score"),
        ("sklearn.datasets", "load_iris"),
    ]

    probe_results = []
    for module_name, attr_name in probes:
        try:
            mod = importlib.import_module(module_name)
            exists = hasattr(mod, attr_name)
            probe_results.append({
                "module": module_name,
                "object": attr_name,
                "exists": str(exists),
                "status": "PASS" if exists else "FAIL",
            })
        except ImportError as exc:
            probe_results.append({
                "module": module_name,
                "object": attr_name,
                "exists": "false",
                "status": "FAIL",
                "error": str(exc),
            })

    # Check deprecated Imputer (removed in 0.22)
    try:
        importlib.import_module("sklearn.preprocessing")
        import sklearn.preprocessing as skpp
        imputer_exists = hasattr(skpp, "Imputer")
        probe_results.append({
            "module": "sklearn.preprocessing",
            "object": "Imputer (deprecated/removed)",
            "exists": str(imputer_exists),
            "status": "EXPECTED_ABSENT",
            "note": "Removed in sklearn 0.22; SimpleImputer is the replacement.",
        })
    except Exception:
        pass

    return {"environment": env, "object_probes": probe_results}


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------

def run_ocr_reconstruction_audit() -> dict[str, Any]:
    """
    Build the complete OCR reconstruction and version-compatibility audit.

    Returns
    -------
    dict with ambiguity table, version matrix, unresolved issues, and env probe
    """
    env_probe = probe_environment()

    # Confidence summary
    high = sum(1 for r in AMBIGUITY_TABLE if r["confidence"] == "high")
    medium = sum(1 for r in AMBIGUITY_TABLE if r["confidence"] == "medium")
    low = sum(1 for r in AMBIGUITY_TABLE if r["confidence"] == "low")
    unresolved = sum(1 for r in AMBIGUITY_TABLE if r["unresolved"] == "true")

    n_probes = len(env_probe["object_probes"])
    n_pass = sum(
        1 for p in env_probe["object_probes"]
        if p["status"] in ("PASS", "EXPECTED_ABSENT")
    )

    return {
        "ambiguity_table": AMBIGUITY_TABLE,
        "version_compatibility_matrix": VERSION_COMPAT_MATRIX,
        "unresolved_issues": UNRESOLVED_ISSUES,
        "environment_probe": env_probe,
        "confidence_summary": {
            "high": high,
            "medium": medium,
            "low": low,
            "total_mappings": len(AMBIGUITY_TABLE),
            "unresolved_count": unresolved,
        },
        "probe_summary": {
            "total_probes": n_probes,
            "passed": n_pass,
            "failed": n_probes - n_pass,
        },
    }


# ---------------------------------------------------------------------------
# Save Outputs
# ---------------------------------------------------------------------------

def save_results(results: dict[str, Any], output_dir: str | Path = "results") -> None:
    """
    Persist experiment 7 results to JSON and CSV.

    Parameters
    ----------
    results    : dict returned by run_ocr_reconstruction_audit()
    output_dir : directory path for output files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Full JSON
    with open(out / "exp7_ocr_audit.json", "w") as f:
        json.dump(results, f, indent=2)

    # Ambiguity table CSV
    df_ambiguity = pd.DataFrame(results["ambiguity_table"])
    df_ambiguity.to_csv(out / "exp7_ambiguity_table.csv", index=False)

    # Version compat CSV
    df_compat = pd.DataFrame(results["version_compatibility_matrix"])
    df_compat.to_csv(out / "exp7_version_compat.csv", index=False)

    # Unresolved issues CSV
    df_unresolved = pd.DataFrame(results["unresolved_issues"])
    df_unresolved.to_csv(out / "exp7_unresolved_issues.csv", index=False)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_ocr_reconstruction_audit()
    save_results(results)

    cs = results["confidence_summary"]
    ps = results["probe_summary"]
    print(f"Total OCR mappings:  {cs['total_mappings']}")
    print(f"  High confidence:   {cs['high']}")
    print(f"  Medium confidence: {cs['medium']}")
    print(f"  Low confidence:    {cs['low']}")
    print(f"  Unresolved:        {cs['unresolved_count']}")
    print(f"\nObject probes:       {ps['total_probes']}")
    print(f"  Passed:            {ps['passed']}")
    print(f"  Failed:            {ps['failed']}")
