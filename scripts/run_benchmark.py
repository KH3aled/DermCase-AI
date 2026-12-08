"""Benchmark script for DermCase-AI: compares 4 triage policies and generates figures.

Usage:
    python scripts/run_benchmark.py

Outputs:
    results/benchmark_summary.csv
    results/fairness_audit.csv
    docs/assets/pareto_cost_sensitivity.png
    docs/assets/calibration_reliability.png
    docs/assets/fitzpatrick_subgroup_audit.png
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running directly without editable install
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dermcase.pipeline import DermCaseEngine, PolicyEvaluationResult
from dermcase.schemas import AUTHOR, DEFAULT_SEED, DISCLAIMER

POLICY_COLORS: Dict[str, str] = {
    "History-Only": "#64748b",
    "Static-Edge-Model": "#0284c7",
    "Always-Heavy-Model": "#dc2626",
    "DermCase-Adaptive-Policy": "#059669",
}

POLICY_MARKERS: Dict[str, str] = {
    "History-Only": "s",
    "Static-Edge-Model": "^",
    "Always-Heavy-Model": "D",
    "DermCase-Adaptive-Policy": "*",
}


def plot_pareto_cost_sensitivity(
    results: List[PolicyEvaluationResult], out_path: Path
) -> None:
    """Plot cost-efficiency vs clinical performance Pareto frontier."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Cost vs High-Risk Sensitivity @ 90% Specificity
    ax = axes[0]
    costs = [r.mean_cost_gbp for r in results]
    sens = [r.metrics["sens_at_90_spec"] for r in results]
    aurocs = [r.metrics["high_risk_auroc"] for r in results]

    for r in results:
        size = 280 if r.policy_name == "DermCase-Adaptive-Policy" else 130
        ax.scatter(
            r.mean_cost_gbp,
            r.metrics["sens_at_90_spec"],
            s=size,
            color=POLICY_COLORS[r.policy_name],
            marker=POLICY_MARKERS[r.policy_name],
            edgecolors="#0f172a",
            linewidths=1.0,
            zorder=5,
            label=r.policy_name,
        )
        offset_y = 0.025 if r.policy_name != "Always-Heavy-Model" else -0.055
        offset_x = 1.2 if r.mean_cost_gbp < 45 else -12.0
        ax.annotate(
            f"{r.policy_name}\n(£{r.mean_cost_gbp:.1f}, {r.mean_latency_ms:.1f} ms)",
            xy=(r.mean_cost_gbp, r.metrics["sens_at_90_spec"]),
            xytext=(r.mean_cost_gbp + offset_x, r.metrics["sens_at_90_spec"] + offset_y),
            fontsize=8.5,
            fontweight="bold" if r.policy_name == "DermCase-Adaptive-Policy" else "normal",
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        )

    # Connect sorted by cost to visualize Pareto envelope
    order = np.argsort(costs)
    ax.plot(
        [costs[i] for i in order],
        [sens[i] for i in order],
        linestyle="--",
        color="#94a3b8",
        alpha=0.75,
        linewidth=1.2,
        zorder=2,
    )
    ax.set_title("A. Cost vs High-Risk Sensitivity (@ 90% Specificity)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean Total Pathway Cost per Case (£ GBP)", fontsize=10)
    ax.set_ylabel("High-Risk Sensitivity at 90% Specificity", fontsize=10)
    ax.set_ylim(max(0.0, min(sens) - 0.12), min(1.04, max(sens) + 0.12))
    ax.set_xlim(0, max(costs) + 12)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Cost vs High-Risk AUROC with Compute Saved annotations
    ax2 = axes[1]
    for r in results:
        size = 280 if r.policy_name == "DermCase-Adaptive-Policy" else 130
        ax2.scatter(
            r.mean_cost_gbp,
            r.metrics["high_risk_auroc"],
            s=size,
            color=POLICY_COLORS[r.policy_name],
            marker=POLICY_MARKERS[r.policy_name],
            edgecolors="#0f172a",
            linewidths=1.0,
            zorder=5,
            label=r.policy_name,
        )
        offset_y = 0.012 if r.policy_name != "Always-Heavy-Model" else -0.028
        offset_x = 1.2 if r.mean_cost_gbp < 45 else -14.0
        ax2.annotate(
            f"{r.policy_name}\n(AUROC {r.metrics['high_risk_auroc']:.3f} | {r.compute_saved_pct:.0f}% FLOPs saved)",
            xy=(r.mean_cost_gbp, r.metrics["high_risk_auroc"]),
            xytext=(r.mean_cost_gbp + offset_x, r.metrics["high_risk_auroc"] + offset_y),
            fontsize=8.2,
            fontweight="bold" if r.policy_name == "DermCase-Adaptive-Policy" else "normal",
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
        )

    ax2.plot(
        [costs[i] for i in order],
        [aurocs[i] for i in order],
        linestyle="--",
        color="#94a3b8",
        alpha=0.75,
        linewidth=1.2,
        zorder=2,
    )
    ax2.set_title("B. Cost vs High-Risk AUROC & Compute Efficiency", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Mean Total Pathway Cost per Case (£ GBP)", fontsize=10)
    ax2.set_ylabel("High-Risk AUROC", fontsize=10)
    ax2.set_ylim(max(0.5, min(aurocs) - 0.06), min(1.02, max(aurocs) + 0.04))
    ax2.set_xlim(0, max(costs) + 12)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(
        "DermCase-AI: Resource-Aware Pareto Frontier Across Triage Policies",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        DISCLAIMER,
        ha="center",
        fontsize=8,
        color="#475569",
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_calibration_reliability(
    results: List[PolicyEvaluationResult], out_path: Path
) -> None:
    """Plot multi-policy calibration reliability diagram + confidence histogram."""
    fig, axes = plt.subplots(
        2, 1, figsize=(8.8, 7.6), dpi=300, gridspec_kw={"height_ratios": [2.4, 1.0]}
    )
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration", alpha=0.7)

    for r in results:
        rel = r.reliability
        mask = rel.bin_counts > 0
        lw = 2.6 if r.policy_name == "DermCase-Adaptive-Policy" else 1.7
        ax.plot(
            rel.bin_confidences[mask],
            rel.bin_accuracies[mask],
            marker=POLICY_MARKERS[r.policy_name],
            markersize=7 if r.policy_name == "DermCase-Adaptive-Policy" else 5.5,
            linewidth=lw,
            color=POLICY_COLORS[r.policy_name],
            label=(
                f"{r.policy_name} (ECE={r.metrics['ece']:.3f}, "
                f"Brier={r.metrics['brier_score']:.3f})"
            ),
        )

    ax.set_title("Reliability Diagram (Top-Label Calibration)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Predicted Confidence", fontsize=10)
    ax.set_ylabel("Empirical Accuracy", fontsize=10)
    ax.set_xlim(0.25, 1.02)
    ax.set_ylim(0.25, 1.02)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Bottom panel: confidence histogram for DermCase-Adaptive-Policy
    ax_hist = axes[1]
    adaptive = next(r for r in results if r.policy_name == "DermCase-Adaptive-Policy")
    confs = np.max(adaptive.probs, axis=1)
    ax_hist.hist(
        confs,
        bins=np.linspace(0.3, 1.0, 15),
        color=POLICY_COLORS["DermCase-Adaptive-Policy"],
        alpha=0.75,
        edgecolor="#0f172a",
    )
    ax_hist.set_title(
        "DermCase-Adaptive-Policy Predicted Confidence Distribution",
        fontsize=10,
        fontweight="bold",
    )
    ax_hist.set_xlabel("Top-Class Posterior Confidence", fontsize=9.5)
    ax_hist.set_ylabel("Case Count", fontsize=9.5)
    ax_hist.set_xlim(0.25, 1.02)
    ax_hist.grid(True, linestyle=":", alpha=0.5)

    fig.text(
        0.5,
        0.01,
        DISCLAIMER,
        ha="center",
        fontsize=8,
        color="#475569",
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fitzpatrick_subgroup_audit(
    results: List[PolicyEvaluationResult], out_path: Path
) -> None:
    """Plot Fitzpatrick I-III vs IV-VI fairness audit for DermCase-Adaptive-Policy."""
    adaptive = next(r for r in results if r.policy_name == "DermCase-Adaptive-Policy")
    fst_light = adaptive.fairness_audit["FST I-III"]
    fst_dark = adaptive.fairness_audit["FST IV-VI"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Grouped bar chart for DermCase-Adaptive-Policy
    metric_keys = [
        ("high_risk_auroc", "High-Risk\nAUROC"),
        ("high_risk_auprc", "High-Risk\nAUPRC"),
        ("sens_at_90_spec", "Sens @\n90% Spec"),
        ("conformal_coverage", "Conformal\nCoverage"),
        ("ece", "ECE\n(Lower Better)"),
    ]
    x = np.arange(len(metric_keys))
    width = 0.36

    vals_light = [fst_light[k] for k, _ in metric_keys]
    vals_dark = [fst_dark[k] for k, _ in metric_keys]

    ax = axes[0]
    bars1 = ax.bar(
        x - width / 2,
        vals_light,
        width,
        label=f"FST I-III (n={int(fst_light['n'])})",
        color="#0284c7",
        edgecolor="#0f172a",
    )
    bars2 = ax.bar(
        x + width / 2,
        vals_dark,
        width,
        label=f"FST IV-VI (n={int(fst_dark['n'])})",
        color="#d97706",
        edgecolor="#0f172a",
    )
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax.axhline(0.90, color="#059669", linestyle="--", linewidth=1.0, alpha=0.7, label="Target Coverage (0.90)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys], fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Metric Value", fontsize=10)
    ax.set_title("A. DermCase-Adaptive-Policy: FST I-III vs FST IV-VI", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel B: High-Risk AUROC Disparity Delta across all 4 policies
    ax2 = axes[1]
    policy_names = [r.policy_name for r in results]
    auroc_light = [r.fairness_audit["FST I-III"]["high_risk_auroc"] for r in results]
    auroc_dark = [r.fairness_audit["FST IV-VI"]["high_risk_auroc"] for r in results]
    px = np.arange(len(policy_names))

    b1 = ax2.bar(px - width / 2, auroc_light, width, label="FST I-III AUROC", color="#0284c7", edgecolor="#0f172a")
    b2 = ax2.bar(px + width / 2, auroc_dark, width, label="FST IV-VI AUROC", color="#d97706", edgecolor="#0f172a")
    for i, (bl, bd) in enumerate(zip(b1, b2)):
        ax2.annotate(
            f"{bl.get_height():.3f}",
            xy=(bl.get_x() + bl.get_width() / 2, bl.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
        )
        ax2.annotate(
            f"{bd.get_height():.3f}",
            xy=(bd.get_x() + bd.get_width() / 2, bd.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.8,
        )
        delta = abs(auroc_light[i] - auroc_dark[i])
        ax2.text(
            px[i],
            0.54,
            f"Δ={delta:.3f}",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f1f5f9", "edgecolor": "#cbd5e1"},
        )

    ax2.set_xticks(px)
    ax2.set_xticklabels(
        [p.replace("-", "\n") for p in policy_names],
        fontsize=8.5,
    )
    ax2.set_ylim(0.50, 1.05)
    ax2.set_ylabel("High-Risk AUROC", fontsize=10)
    ax2.set_title("B. Cross-Policy Fitzpatrick Subgroup AUROC Parity", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "DermCase-AI: Fitzpatrick Skin Type Fairness Audit (FST I-III vs FST IV-VI)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        DISCLAIMER,
        ha="center",
        fontsize=8,
        color="#475569",
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    print("=" * 80)
    print("DermCase-AI Benchmark Suite")
    print(f"Author: {AUTHOR}")
    print(f"DISCLAIMER: {DISCLAIMER}")
    print("=" * 80)

    results_dir = REPO_ROOT / "results"
    assets_dir = REPO_ROOT / "docs" / "assets"
    results_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[1/4] Training & calibrating DermCaseEngine (seed={DEFAULT_SEED}, n=900)...")
    engine = DermCaseEngine(
        red_flag_threshold=0.70,
        entropy_threshold=0.55,
        alpha=0.10,
        image_size=128,
        seed=DEFAULT_SEED,
    ).fit(n_samples=900)

    print(
        f"      Edge backbone (mobilenetv3_small_100): {engine.stage2.edge_params:,} params\n"
        f"      Heavy backbone (convnext_tiny):        {engine.stage2.heavy_params:,} params"
    )

    print("\n[2/4] Evaluating 4 triage policies on held-out test split (n=270)...")
    policy_results = engine.evaluate_all_policies()

    summary_rows = []
    fairness_rows = []
    for r in policy_results:
        summary_rows.append(
            {
                "Policy": r.policy_name,
                "High_Risk_AUROC": r.metrics["high_risk_auroc"],
                "High_Risk_AUPRC": r.metrics["high_risk_auprc"],
                "Macro_AUROC": r.metrics["macro_auroc"],
                "Sens_at_90_Spec": r.metrics["sens_at_90_spec"],
                "Sens_at_95_Spec": r.metrics["sens_at_95_spec"],
                "ECE": r.metrics["ece"],
                "Brier_Score": r.metrics["brier_score"],
                "Mean_Cost_GBP": r.mean_cost_gbp,
                "Mean_Latency_ms": r.mean_latency_ms,
                "Heavy_Escalation_Rate": r.heavy_escalation_rate,
                "Immediate_2WW_Rate": r.immediate_2ww_rate,
                "Dermoscopy_Rate": r.dermoscopy_rate,
                "Compute_Saved_Pct": r.compute_saved_pct,
                "Active_Params_Mean": int(r.active_params_mean),
                "Conformal_Coverage": r.conformal_coverage,
                "Avg_Set_Size": r.avg_set_size,
                "Abstention_Rate": r.abstention_rate,
            }
        )
        for grp in ("FST I-III", "FST IV-VI"):
            g = r.fairness_audit[grp]
            fairness_rows.append(
                {
                    "Policy": r.policy_name,
                    "Subgroup": grp,
                    "N": int(g["n"]),
                    "High_Risk_AUROC": g["high_risk_auroc"],
                    "High_Risk_AUPRC": g["high_risk_auprc"],
                    "Sens_at_90_Spec": g["sens_at_90_spec"],
                    "ECE": g["ece"],
                    "Brier_Score": g["brier_score"],
                    "Conformal_Coverage": g["conformal_coverage"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    fairness_df = pd.DataFrame(fairness_rows)

    summary_csv = results_dir / "benchmark_summary.csv"
    fairness_csv = results_dir / "fairness_audit.csv"
    summary_df.to_csv(summary_csv, index=False)
    fairness_df.to_csv(fairness_csv, index=False)

    print("\n[3/4] Generating high-DPI figures in docs/assets/...")
    plot_pareto_cost_sensitivity(
        policy_results, assets_dir / "pareto_cost_sensitivity.png"
    )
    plot_calibration_reliability(
        policy_results, assets_dir / "calibration_reliability.png"
    )
    plot_fitzpatrick_subgroup_audit(
        policy_results, assets_dir / "fitzpatrick_subgroup_audit.png"
    )

    print("\n[4/4] Benchmark Summary:")
    print(summary_df.to_string(index=False))
    print("\nFitzpatrick Subgroup Fairness Audit (DermCase-Adaptive-Policy):")
    print(
        fairness_df[fairness_df["Policy"] == "DermCase-Adaptive-Policy"].to_string(
            index=False
        )
    )
    print(f"\nSaved CSVs to: {summary_csv} and {fairness_csv}")
    print(f"Saved figures to: {assets_dir}")


if __name__ == "__main__":
    main()
