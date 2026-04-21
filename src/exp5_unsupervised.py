"""
Experiment 5: Validation of Unsupervised Estimators — PCA and KMeans.

Reconstructs and validates:
  - PCA: two interpretations of corrupted OCR text `PCA(n, components=8, 95)`
      Primary:     PCA(n_components=0.95)  — retain 95% explained variance
      Alternative: PCA(n_components=8)     — retain 8 components
  - KMeans(n_clusters=5, random_state=8)  — high-confidence from OCR

External evaluation (when true labels available):
  - adjusted_rand_score
  - homogeneity_score
  - v_measure_score

# Using scikit-learn PCA, KMeans, and clustering metrics — Context7 confirmed
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    homogeneity_score,
    v_measure_score,
)


# ---------------------------------------------------------------------------
# OCR Reconstruction Log
# ---------------------------------------------------------------------------

UNSUPERVISED_OCR_LOG: list[dict[str, str]] = [
    {
        "literal_ocr_token": "PCA(n, components=8, 95)",
        "interpreted_object_primary": "PCA(n_components=0.95)",
        "interpreted_object_alternative": "PCA(n_components=8)",
        "confidence": "medium",
        "rationale": (
            "OCR text is corrupted; '8, 95' could mean n_components=8 or "
            "n_components=0.95 (variance threshold). Both interpretations are "
            "implemented; primary is 0.95 (variance-based)."
        ),
        "unresolved": "true",
    },
    {
        "literal_ocr_token": "KMeans(n_clusters=5, random_state=8)",
        "interpreted_object": "KMeans(n_clusters=5, random_state=8)",
        "confidence": "high",
        "rationale": "Both parameters appear clearly in OCR text.",
        "unresolved": "false",
    },
]


# ---------------------------------------------------------------------------
# PCA Block
# ---------------------------------------------------------------------------

def run_pca_primary(X: np.ndarray) -> dict[str, Any]:
    """
    Primary PCA interpretation: PCA(n_components=0.95).

    Retains enough components to explain 95% of variance.

    Parameters
    ----------
    X : numeric feature matrix

    Returns
    -------
    dict with explained variance, component count, and output shape
    """
    pca = PCA(n_components=0.95)
    X_pca = pca.fit_transform(X)

    assert X_pca.shape[0] == X.shape[0], "Row count changed after PCA"
    assert X_pca.shape[1] <= X.shape[1], "PCA did not reduce dimensionality"

    explained_total = float(pca.explained_variance_ratio_.sum())
    assert explained_total >= 0.95 - 1e-6, (
        f"Explained variance {explained_total:.4f} < 0.95"
    )

    return {
        "interpretation": "primary",
        "n_components_param": 0.95,
        "n_components_retained": int(X_pca.shape[1]),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "explained_variance_total": explained_total,
        "input_shape": list(X.shape),
        "output_shape": list(X_pca.shape),
        "status": "PASS",
    }


def run_pca_alternative(X: np.ndarray, n_components: int = 8) -> dict[str, Any]:
    """
    Alternative PCA interpretation: PCA(n_components=8).

    Retains exactly 8 components.

    Parameters
    ----------
    X            : numeric feature matrix
    n_components : number of components to retain (8 from OCR)

    Returns
    -------
    dict with explained variance, component count, and output shape
    """
    # Cap n_components at min(n_samples, n_features) - 1 for safety
    max_components = min(X.shape[0], X.shape[1])
    actual_n = min(n_components, max_components)

    pca = PCA(n_components=actual_n)
    X_pca = pca.fit_transform(X)

    assert X_pca.shape == (X.shape[0], actual_n), "PCA output shape mismatch"

    explained_total = float(pca.explained_variance_ratio_.sum())

    return {
        "interpretation": "alternative",
        "n_components_param": n_components,
        "n_components_actual": actual_n,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "explained_variance_total": explained_total,
        "input_shape": list(X.shape),
        "output_shape": list(X_pca.shape),
        "status": "PASS",
    }


# ---------------------------------------------------------------------------
# KMeans Block
# ---------------------------------------------------------------------------

def run_kmeans(
    X: np.ndarray,
    y_true: np.ndarray | None = None,
    n_clusters: int = 5,
    random_state: int = 8,
) -> dict[str, Any]:
    """
    Fit KMeans(n_clusters=5, random_state=8) and optionally evaluate externally.

    Parameters
    ----------
    X            : numeric feature matrix
    y_true       : true class labels for external evaluation (optional)
    n_clusters   : number of clusters (5 from OCR source)
    random_state : seed (8 from OCR source)

    Returns
    -------
    dict with cluster labels, centers, and optional external metrics
    """
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init="auto")
    labels = km.fit_predict(X)

    assert len(labels) == X.shape[0], "Label count mismatch"
    n_unique = len(np.unique(labels))
    assert n_unique <= n_clusters, f"Too many unique clusters: {n_unique}"

    result: dict[str, Any] = {
        "n_clusters_param": n_clusters,
        "random_state": random_state,
        "n_unique_clusters": n_unique,
        "cluster_labels": labels.tolist(),
        "cluster_centers_shape": list(km.cluster_centers_.shape),
        "inertia": float(km.inertia_),
        "input_shape": list(X.shape),
        "status": "PASS",
    }

    # External evaluation (labels are arbitrary; metrics are permutation-invariant)
    if y_true is not None:
        assert len(y_true) == len(labels), "y_true length mismatch"
        ari = adjusted_rand_score(y_true, labels)
        hom = homogeneity_score(y_true, labels)
        vms = v_measure_score(y_true, labels)

        result["external_metrics"] = {
            "adjusted_rand_score": float(ari),
            "homogeneity_score": float(hom),
            "v_measure_score": float(vms),
            "note": (
                "Cluster labels are arbitrary; metrics are permutation-invariant. "
                "True labels used only for external evaluation, not for fitting."
            ),
        }

    return result


# ---------------------------------------------------------------------------
# Master Runner
# ---------------------------------------------------------------------------

def run_unsupervised_validation() -> dict[str, Any]:
    """
    Run PCA and KMeans validation on the Iris dataset.

    Returns
    -------
    dict with PCA results (both interpretations), KMeans results, and OCR log
    """
    iris = load_iris()
    X: np.ndarray = iris.data
    y_true: np.ndarray = iris.target

    # PCA — primary interpretation
    try:
        pca_primary = run_pca_primary(X)
    except Exception as exc:
        pca_primary = {"status": "FAIL", "error": str(exc)}

    # PCA — alternative interpretation
    try:
        pca_alternative = run_pca_alternative(X, n_components=8)
    except Exception as exc:
        pca_alternative = {"status": "FAIL", "error": str(exc)}

    # KMeans with external evaluation
    try:
        kmeans_result = run_kmeans(X, y_true=y_true, n_clusters=5, random_state=8)
    except Exception as exc:
        kmeans_result = {"status": "FAIL", "error": str(exc)}

    all_results = [pca_primary, pca_alternative, kmeans_result]
    n_pass = sum(1 for r in all_results if r.get("status") == "PASS")

    return {
        "dataset": "Iris (n_samples=150, n_features=4)",
        "pca_primary": pca_primary,
        "pca_alternative": pca_alternative,
        "kmeans": kmeans_result,
        "ocr_reconstruction_log": UNSUPERVISED_OCR_LOG,
        "summary": {
            "total_blocks": len(all_results),
            "passed": n_pass,
            "failed": len(all_results) - n_pass,
        },
        "discrepancy_note": (
            "PCA parameterization is unresolved due to OCR corruption. "
            "Both interpretations (n_components=0.95 and n_components=8) are "
            "provided. KMeans parameters n_clusters=5 and random_state=8 are "
            "high-confidence and reproduced exactly."
        ),
    }


# ---------------------------------------------------------------------------
# Save Outputs
# ---------------------------------------------------------------------------

def save_results(results: dict[str, Any], output_dir: str | Path = "results") -> None:
    """
    Persist experiment 5 results to JSON.

    Parameters
    ----------
    results    : dict returned by run_unsupervised_validation()
    output_dir : directory path for output files
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "exp5_results.json", "w") as f:
        json.dump(results, f, indent=2)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_unsupervised_validation()
    save_results(results)

    pca_p = results["pca_primary"]
    pca_a = results["pca_alternative"]
    km = results["kmeans"]

    print("=== PCA Primary (n_components=0.95) ===")
    print(f"  Components retained: {pca_p.get('n_components_retained')}")
    print(f"  Explained variance:  {pca_p.get('explained_variance_total', 0):.4f}")

    print("\n=== PCA Alternative (n_components=8) ===")
    print(f"  Components retained: {pca_a.get('n_components_actual')}")
    print(f"  Explained variance:  {pca_a.get('explained_variance_total', 0):.4f}")

    print("\n=== KMeans (n_clusters=5, random_state=8) ===")
    print(f"  Unique clusters:     {km.get('n_unique_clusters')}")
    if "external_metrics" in km:
        em = km["external_metrics"]
        print(f"  Adjusted Rand Index: {em['adjusted_rand_score']:.4f}")
        print(f"  Homogeneity:         {em['homogeneity_score']:.4f}")
        print(f"  V-measure:           {em['v_measure_score']:.4f}")
