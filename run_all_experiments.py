"""
Master runner for all seven experiments.

Executes each experiment, collects results, and writes:
  - results/RESULTS.md  — human-readable summary with all metrics
  - results/exp*.json   — machine-readable per-experiment outputs
  - results/exp*.csv    — tabular outputs where applicable
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ---------------------------------------------------------------------------
# Import experiment modules
# ---------------------------------------------------------------------------
from src.exp1_iris_workflow import run_iris_pipeline, save_results as save_exp1
from src.exp2_synthetic_matrix import run_synthetic_matrix_validation, save_results as save_exp2
from src.exp3_preprocessing import run_preprocessing_validation, save_results as save_exp3
from src.exp4_supervised_estimators import run_supervised_estimators_validation, save_results as save_exp4
from src.exp5_unsupervised import run_unsupervised_validation, save_results as save_exp5
from src.exp6_evaluation_metrics import run_evaluation_validation, save_results as save_exp6
from src.exp7_ocr_reconstruction import run_ocr_reconstruction_audit, save_results as save_exp7


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def plot_exp1_confusion_matrix(results: dict, output_dir: Path) -> None:
    """Save confusion matrix heatmap for Experiment 1."""
    cm = np.array(results["confusion_matrix"])
    class_names = results["dataset_metadata"]["class_names"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_title("Exp 1 — Confusion Matrix (KNN, Iris, random_state=32)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(output_dir / "exp1_confusion_matrix.png", dpi=120)
    plt.close(fig)


def plot_exp5_pca_variance(results: dict, output_dir: Path) -> None:
    """Save explained variance bar chart for Experiment 5 PCA."""
    pca_p = results.get("pca_primary", {})
    ratios = pca_p.get("explained_variance_ratio", [])
    if not ratios:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    components = list(range(1, len(ratios) + 1))
    ax.bar(components, ratios, color="steelblue", alpha=0.8)
    ax.set_title("Exp 5 — PCA Explained Variance Ratio (primary: n_components=0.95)")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_xticks(components)
    plt.tight_layout()
    fig.savefig(output_dir / "exp5_pca_variance.png", dpi=120)
    plt.close(fig)


def plot_exp6_cv_scores(results: dict, output_dir: Path) -> None:
    """Save cross-validation fold scores bar chart for Experiment 6."""
    cv_block = results.get("block_results", {}).get("cross_validation", {})
    fold_scores = cv_block.get("fold_scores", [])
    if not fold_scores:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    folds = list(range(1, len(fold_scores) + 1))
    ax.bar(folds, fold_scores, color="seagreen", alpha=0.8)
    ax.axhline(
        y=cv_block.get("mean_score", 0),
        color="red", linestyle="--", label=f"Mean={cv_block.get('mean_score', 0):.4f}"
    )
    ax.set_title("Exp 6 — Cross-Validation Fold Scores (KNN, Iris, cv=5)")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_dir / "exp6_cv_scores.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# RESULTS.md writer
# ---------------------------------------------------------------------------

def write_results_md(
    exp_results: dict,
    output_dir: Path,
    timestamp: str,
) -> None:
    """
    Write a comprehensive RESULTS.md file with all experiment metrics.

    Parameters
    ----------
    exp_results : dict mapping experiment id to result dict
    output_dir  : directory to write RESULTS.md
    timestamp   : ISO timestamp string
    """
    lines = []

    lines.append("# Experiment Results")
    lines.append(f"\n**Generated:** {timestamp}")
    lines.append("\n---\n")

    # ── Experiment 1 ──────────────────────────────────────────────────────
    lines.append("## Experiment 1: End-to-End Iris Classification Workflow\n")
    e1 = exp_results.get("exp1", {})
    if e1.get("status") == "ERROR":
        lines.append(f"**Status:** ERROR — {e1.get('error')}\n")
    else:
        r = e1.get("result", {})
        lines.append(f"**Status:** PASS\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Accuracy (score) | {r.get('accuracy_via_score', 'N/A'):.4f} |")
        lines.append(f"| Accuracy (metric) | {r.get('accuracy_via_metric', 'N/A'):.4f} |")
        lines.append(f"| Scores agree | {abs(r.get('accuracy_via_score', 0) - r.get('accuracy_via_metric', 0)) < 1e-10} |")
        ss = r.get("split_settings", {})
        lines.append(f"| Train samples | {ss.get('n_train', 'N/A')} |")
        lines.append(f"| Test samples | {ss.get('n_test', 'N/A')} |")
        lines.append(f"| random_state | {ss.get('random_state', 'N/A')} |")
        lines.append(f"| test_size | {ss.get('test_size', 'N/A')} |")
        lines.append(f"| n_neighbors | {r.get('model_params', {}).get('n_neighbors', 'N/A')} |")
        env = r.get("environment", {})
        lines.append(f"| sklearn version | {env.get('sklearn_version', 'N/A')} |")
        lines.append(f"\n**Classification Report:**\n```\n{r.get('classification_report', '')}\n```\n")
        lines.append(f"![Confusion Matrix](exp1_confusion_matrix.png)\n")

    lines.append("\n---\n")

    # ── Experiment 2 ──────────────────────────────────────────────────────
    lines.append("## Experiment 2: Synthetic Matrix API Validation (18×52)\n")
    e2 = exp_results.get("exp2", {})
    if e2.get("status") == "ERROR":
        lines.append(f"**Status:** ERROR — {e2.get('error')}\n")
    else:
        r = e2.get("result", {})
        s = r.get("summary", {})
        lines.append(f"**Status:** {'PASS' if s.get('failed', 1) == 0 else 'PARTIAL'}\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Tests passed | {s.get('passed', 'N/A')} / {s.get('total_tests', 'N/A')} |")
        spec = r.get("dataset_spec", {})
        lines.append(f"| Matrix shape | ({spec.get('n_samples', 'N/A')}, {spec.get('n_features', 'N/A')}) |")
        lines.append(f"| Distribution | {spec.get('distribution', 'N/A')} |")
        lines.append(f"\n**Smoke Test Results:**\n")
        for t in r.get("test_results", []):
            lines.append(f"- [{t.get('status')}] `{t.get('operation')}` — {t.get('note')}")
        lines.append("")

    lines.append("\n---\n")

    # ── Experiment 3 ──────────────────────────────────────────────────────
    lines.append("## Experiment 3: Preprocessing Components Validation\n")
    e3 = exp_results.get("exp3", {})
    if e3.get("status") == "ERROR":
        lines.append(f"**Status:** ERROR — {e3.get('error')}\n")
    else:
        r = e3.get("result", {})
        s = r.get("summary", {})
        lines.append(f"**Status:** {'PASS' if s.get('failed', 1) == 0 else 'PARTIAL'}\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Tests passed | {s.get('passed', 'N/A')} / {s.get('total_tests', 'N/A')} |")
        lines.append(f"\n**Test Results:**\n")
        for t in r.get("test_results", []):
            name = t.get("test", "unknown")
            status = t.get("status", "UNKNOWN")
            lines.append(f"- [{status}] `{name}`")
        cs = r.get("confidence_summary", {})
        lines.append(f"\n**Unresolved OCR items:** {cs.get('unresolved', [])}\n")

    lines.append("\n---\n")

    # ── Experiment 4 ──────────────────────────────────────────────────────
    lines.append("## Experiment 4: Supervised Estimators Validation\n")
    e4 = exp_results.get("exp4", {})
    if e4.get("status") == "ERROR":
        lines.append(f"**Status:** ERROR — {e4.get('error')}\n")
    else:
        r = e4.get("result", {})
        s = r.get("summary", {})
        lines.append(f"**Status:** {'PASS' if s.get('failed', 1) == 0 else 'PARTIAL'}\n")
        lines.append(f"| Estimator | Task | Metric | Value |")
        lines.append(f"|-----------|------|--------|-------|")
        blocks = r.get("block_results", {})
        for name, block in blocks.items():
            est = block.get("estimator", name)
            task = block.get("task", "N/A")
            if task == "regression":
                lines.append(f"| {est} | {task} | R² | {block.get('r2', 'N/A'):.4f} |")
                lines.append(f"| {est} | {task} | MAE | {block.get('mae', 'N/A'):.4f} |")
                lines.append(f"| {est} | {task} | MSE | {block.get('mse', 'N/A'):.4f} |")
            else:
                lines.append(f"| {est} | {task} | Accuracy | {block.get('accuracy', 'N/A'):.4f} |")

    lines.append("\n---\n")

    # ── Experiment 5 ──────────────────────────────────────────────────────
    lines.append("## Experiment 5: Unsupervised Estimators (PCA + KMeans)\n")
    e5 = exp_results.get("exp5", {})
    if e5.get("status") == "ERROR":
        lines.append(f"**Status:** ERROR — {e5.get('error')}\n")
    else:
        r = e5.get("result", {})
        s = r.get("summary", {})
        lines.append(f"**Status:** {'PASS' if s.get('failed', 1) == 0 else 'PARTIAL'}\n")
        pca_p = r.get("pca_primary", {})
        pca_a = r.get("pca_alternative", {})
        km = r.get("kmeans", {})
        lines.append(f"| Component | Metric | Value |")
        lines.append(f"|-----------|--------|-------|")
        lines.append(f"| PCA primary (n_components=0.95) | Components retained | {pca_p.get('n_components_retained', 'N/A')} |")
        lines.append(f"| PCA primary | Explained variance | {pca_p.get('explained_variance_total', 0):.4f} |")
        lines.append(f"| PCA alternative (n_components=8) | Components actual | {pca_a.get('n_components_actual', 'N/A')} |")
        lines.append(f"| PCA alternative | Explained variance | {pca_a.get('explained_variance_total', 0):.4f} |")
        lines.append(f"| KMeans (n_clusters=5, rs=8) | Unique clusters | {km.get('n_unique_clusters', 'N/A')} |")
        lines.append(f"| KMeans | Inertia | {km.get('inertia', 0):.4f} |")
        if "external_metrics" in km:
            em = km["external_metrics"]
            lines.append(f"| KMeans | Adjusted Rand Index | {em.get('adjusted_rand_score', 0):.4f} |")
            lines.append(f"| KMeans | Homogeneity | {em.get('homogeneity_score', 0):.4f} |")
            lines.append(f"| KMeans | V-measure | {em.get('v_measure_score', 0):.4f} |")
        lines.append(f"\n![PCA Explained Variance](exp5_pca_variance.png)\n")

    lines.append("\n---\n")

    # ── Experiment 6 ──────────────────────────────────────────────────────
    lines.append("## Experiment 6: Evaluation Metrics, CV, and Hyperparameter Search\n")
    e6 = exp_results.get("exp6", {})
    if e6.get("status") == "ERROR":
        lines.append(f"**Status:** ERROR — {e6.get('error')}\n")
    else:
        r = e6.get("result", {})
        s = r.get("summary", {})
        lines.append(f"**Status:** {'PASS' if s.get('failed', 1) == 0 else 'PARTIAL'}\n")
        blocks = r.get("block_results", {})

        lines.append(f"| Block | Metric | Value |")
        lines.append(f"|-------|--------|-------|")

        cm_block = blocks.get("classification_metrics", {})
        lines.append(f"| Classification | Accuracy | {cm_block.get('accuracy_score', 'N/A'):.4f} |")

        reg_block = blocks.get("regression_metrics", {})
        lines.append(f"| Regression | MAE | {reg_block.get('mae', 'N/A'):.4f} |")
        lines.append(f"| Regression | MSE | {reg_block.get('mse', 'N/A'):.4f} |")
        lines.append(f"| Regression | R² | {reg_block.get('r2', 'N/A'):.4f} |")

        cl_block = blocks.get("clustering_metrics", {})
        lines.append(f"| Clustering | Adjusted Rand Index | {cl_block.get('adjusted_rand_score', 'N/A'):.4f} |")
        lines.append(f"| Clustering | Homogeneity | {cl_block.get('homogeneity_score', 'N/A'):.4f} |")
        lines.append(f"| Clustering | V-measure | {cl_block.get('v_measure_score', 'N/A'):.4f} |")

        cv_block = blocks.get("cross_validation", {})
        lines.append(f"| Cross-validation | Mean score (cv=5) | {cv_block.get('mean_score', 'N/A'):.4f} ± {cv_block.get('std_score', 'N/A'):.4f} |")

        gs_block = blocks.get("grid_search", {})
        lines.append(f"| GridSearchCV | Best CV score | {gs_block.get('best_cv_score', 'N/A'):.4f} |")
        lines.append(f"| GridSearchCV | Best params | {gs_block.get('best_params', 'N/A')} |")

        rs_block = blocks.get("randomized_search", {})
        lines.append(f"| RandomizedSearchCV (n_iter=8, rs=5) | Best CV score | {rs_block.get('best_cv_score', 'N/A'):.4f} |")
        lines.append(f"| RandomizedSearchCV | Best params | {rs_block.get('best_params', 'N/A')} |")

        lines.append(f"\n![CV Fold Scores](exp6_cv_scores.png)\n")

    lines.append("\n---\n")

    # ── Experiment 7 ──────────────────────────────────────────────────────
    lines.append("## Experiment 7: OCR Reconstruction and Version-Compatibility Audit\n")
    e7 = exp_results.get("exp7", {})
    if e7.get("status") == "ERROR":
        lines.append(f"**Status:** ERROR — {e7.get('error')}\n")
    else:
        r = e7.get("result", {})
        cs = r.get("confidence_summary", {})
        ps = r.get("probe_summary", {})
        lines.append(f"**Status:** PASS\n")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Total OCR mappings | {cs.get('total_mappings', 'N/A')} |")
        lines.append(f"| High confidence | {cs.get('high', 'N/A')} |")
        lines.append(f"| Medium confidence | {cs.get('medium', 'N/A')} |")
        lines.append(f"| Low confidence | {cs.get('low', 'N/A')} |")
        lines.append(f"| Unresolved | {cs.get('unresolved_count', 'N/A')} |")
        lines.append(f"| Object probes passed | {ps.get('passed', 'N/A')} / {ps.get('total_probes', 'N/A')} |")
        lines.append(f"\n**Unresolved OCR Items:**\n")
        for issue in r.get("unresolved_issues", []):
            lines.append(f"- **{issue.get('item')}**: `{issue.get('ocr_text')}` — {issue.get('notes')}")
        lines.append("")

    lines.append("\n---\n")

    # ── Overall Summary ────────────────────────────────────────────────────
    lines.append("## Overall Summary\n")
    lines.append(f"| Experiment | Status |")
    lines.append(f"|------------|--------|")
    for exp_id, exp_data in exp_results.items():
        status = "ERROR" if exp_data.get("status") == "ERROR" else "PASS"
        lines.append(f"| {exp_id} | {status} |")

    lines.append(f"\n*All experiments executed at {timestamp}*\n")

    with open(output_dir / "RESULTS.md", "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all experiments, save outputs, and generate RESULTS.md."""
    timestamp = datetime.now().isoformat(timespec="seconds")
    exp_results: dict = {}

    print("=" * 60)
    print("Running all experiments")
    print("=" * 60)

    # ── Experiment 1 ──────────────────────────────────────────────────────
    print("\n[1/7] Experiment 1: Iris Classification Workflow...")
    try:
        r1 = run_iris_pipeline()
        save_exp1(r1, RESULTS_DIR)
        plot_exp1_confusion_matrix(r1, RESULTS_DIR)
        exp_results["exp1"] = {"status": "PASS", "result": r1}
        print(f"      Accuracy: {r1['accuracy_via_score']:.4f}")
    except Exception as exc:
        exp_results["exp1"] = {"status": "ERROR", "error": str(exc)}
        traceback.print_exc()

    # ── Experiment 2 ──────────────────────────────────────────────────────
    print("\n[2/7] Experiment 2: Synthetic Matrix Validation...")
    try:
        r2 = run_synthetic_matrix_validation()
        save_exp2(r2, RESULTS_DIR)
        exp_results["exp2"] = {"status": "PASS", "result": r2}
        print(f"      Tests passed: {r2['summary']['passed']}/{r2['summary']['total_tests']}")
    except Exception as exc:
        exp_results["exp2"] = {"status": "ERROR", "error": str(exc)}
        traceback.print_exc()

    # ── Experiment 3 ──────────────────────────────────────────────────────
    print("\n[3/7] Experiment 3: Preprocessing Validation...")
    try:
        r3 = run_preprocessing_validation()
        save_exp3(r3, RESULTS_DIR)
        exp_results["exp3"] = {"status": "PASS", "result": r3}
        print(f"      Tests passed: {r3['summary']['passed']}/{r3['summary']['total_tests']}")
    except Exception as exc:
        exp_results["exp3"] = {"status": "ERROR", "error": str(exc)}
        traceback.print_exc()

    # ── Experiment 4 ──────────────────────────────────────────────────────
    print("\n[4/7] Experiment 4: Supervised Estimators...")
    try:
        r4 = run_supervised_estimators_validation()
        save_exp4(r4, RESULTS_DIR)
        exp_results["exp4"] = {"status": "PASS", "result": r4}
        print(f"      Blocks passed: {r4['summary']['passed']}/{r4['summary']['total_blocks']}")
    except Exception as exc:
        exp_results["exp4"] = {"status": "ERROR", "error": str(exc)}
        traceback.print_exc()

    # ── Experiment 5 ──────────────────────────────────────────────────────
    print("\n[5/7] Experiment 5: Unsupervised Estimators...")
    try:
        r5 = run_unsupervised_validation()
        save_exp5(r5, RESULTS_DIR)
        plot_exp5_pca_variance(r5, RESULTS_DIR)
        exp_results["exp5"] = {"status": "PASS", "result": r5}
        print(f"      Blocks passed: {r5['summary']['passed']}/{r5['summary']['total_blocks']}")
    except Exception as exc:
        exp_results["exp5"] = {"status": "ERROR", "error": str(exc)}
        traceback.print_exc()

    # ── Experiment 6 ──────────────────────────────────────────────────────
    print("\n[6/7] Experiment 6: Evaluation Metrics & Model Selection...")
    try:
        r6 = run_evaluation_validation()
        save_exp6(r6, RESULTS_DIR)
        plot_exp6_cv_scores(r6, RESULTS_DIR)
        exp_results["exp6"] = {"status": "PASS", "result": r6}
        print(f"      Blocks passed: {r6['summary']['passed']}/{r6['summary']['total_blocks']}")
    except Exception as exc:
        exp_results["exp6"] = {"status": "ERROR", "error": str(exc)}
        traceback.print_exc()

    # ── Experiment 7 ──────────────────────────────────────────────────────
    print("\n[7/7] Experiment 7: OCR Reconstruction Audit...")
    try:
        r7 = run_ocr_reconstruction_audit()
        save_exp7(r7, RESULTS_DIR)
        exp_results["exp7"] = {"status": "PASS", "result": r7}
        cs = r7["confidence_summary"]
        print(f"      Mappings: {cs['total_mappings']} total, {cs['high']} high-confidence")
    except Exception as exc:
        exp_results["exp7"] = {"status": "ERROR", "error": str(exc)}
        traceback.print_exc()

    # ── Write RESULTS.md ──────────────────────────────────────────────────
    print("\nWriting results/RESULTS.md...")
    write_results_md(exp_results, RESULTS_DIR, timestamp)

    # ── Final summary ─────────────────────────────────────────────────────
    n_pass = sum(1 for v in exp_results.values() if v.get("status") == "PASS")
    n_fail = sum(1 for v in exp_results.values() if v.get("status") == "ERROR")
    print("\n" + "=" * 60)
    print(f"Experiments completed: {n_pass} PASS, {n_fail} ERROR")
    print(f"Results saved to: {RESULTS_DIR.resolve()}")
    print("=" * 60)

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
