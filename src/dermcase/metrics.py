"""Clinical evaluation metrics, calibration analysis, and Fitzpatrick fairness audit.

Implements all AGENTS.md clinical evaluation standards:
  - Discrimination: High-Risk AUROC, AUPRC, and Macro 3-class AUROC/AUPRC
  - Operating Points: Sensitivity at 90% and 95% Specificity
  - Calibration: Expected Calibration Error (ECE), Brier score, reliability bin curves
  - Efficiency: Mean latency (ms), parameter footprint, modality/compute cost (£), compute saved
  - Fairness: Fitzpatrick Skin Type subgroup slices comparing FST I-III vs FST IV-VI
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


@dataclass
class ReliabilityBins:
    """Data required to plot a calibration reliability diagram."""

    bin_centers: np.ndarray
    bin_accuracies: np.ndarray
    bin_confidences: np.ndarray
    bin_counts: np.ndarray
    ece: float


def compute_sensitivity_at_specificity(
    y_true_binary: np.ndarray,
    y_score: np.ndarray,
    target_specificity: float = 0.90,
) -> float:
    """Compute highest sensitivity achievable at >= target_specificity."""
    y_true = np.asarray(y_true_binary, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    specificities = 1.0 - fpr
    valid = np.where(specificities >= target_specificity)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))


def compute_multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass Brier score (mean squared error of probability vector)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n_classes = p.shape[1]
    one_hot = np.eye(n_classes, dtype=np.float64)[y]
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_ece_and_reliability(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> ReliabilityBins:
    """Compute top-label Expected Calibration Error (ECE) and reliability bins."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    correct = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)

    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (confidences >= bin_edges[b]) & (confidences <= bin_edges[b + 1])
        else:
            mask = (confidences >= bin_edges[b]) & (confidences < bin_edges[b + 1])
        cnt = int(np.sum(mask))
        bin_counts[b] = cnt
        if cnt > 0:
            acc = float(np.mean(correct[mask]))
            conf = float(np.mean(confidences[mask]))
            bin_acc[b] = acc
            bin_conf[b] = conf
            ece += (cnt / max(1, n)) * abs(acc - conf)

    return ReliabilityBins(
        bin_centers=bin_centers,
        bin_accuracies=bin_acc,
        bin_confidences=bin_conf,
        bin_counts=bin_counts,
        ece=float(ece),
    )


def compute_clinical_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    high_risk_class: int = 2,
) -> Dict[str, float]:
    """Compute full clinical discrimination, operating-point, and calibration metrics."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    y_hr = (y == high_risk_class).astype(np.int64)
    p_hr = p[:, high_risk_class]

    hr_auroc = (
        float(roc_auc_score(y_hr, p_hr)) if len(np.unique(y_hr)) == 2 else float("nan")
    )
    hr_auprc = (
        float(average_precision_score(y_hr, p_hr))
        if len(np.unique(y_hr)) == 2
        else float("nan")
    )

    try:
        macro_auroc = float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auroc = float("nan")

    # Macro AUPRC across 3 classes
    ap_scores: List[float] = []
    for c in range(p.shape[1]):
        yc = (y == c).astype(np.int64)
        if len(np.unique(yc)) == 2:
            ap_scores.append(float(average_precision_score(yc, p[:, c])))
    macro_auprc = float(np.mean(ap_scores)) if ap_scores else float("nan")

    sens_90 = compute_sensitivity_at_specificity(y_hr, p_hr, target_specificity=0.90)
    sens_95 = compute_sensitivity_at_specificity(y_hr, p_hr, target_specificity=0.95)
    rel = compute_ece_and_reliability(y, p, n_bins=10)
    brier = compute_multiclass_brier_score(y, p)

    return {
        "high_risk_auroc": round(hr_auroc, 4),
        "high_risk_auprc": round(hr_auprc, 4),
        "macro_auroc": round(macro_auroc, 4),
        "macro_auprc": round(macro_auprc, 4),
        "sens_at_90_spec": round(sens_90, 4),
        "sens_at_95_spec": round(sens_95, 4),
        "ece": round(rel.ece, 4),
        "brier_score": round(brier, 4),
    }


def compute_fitzpatrick_fairness_audit(
    y_true: np.ndarray,
    probs: np.ndarray,
    fitzpatrick_values: np.ndarray,
    conformal_covered: np.ndarray | None = None,
) -> Dict[str, Dict[str, float]]:
    """Compare clinical performance between FST I-III and FST IV-VI subgroups."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    fst = np.asarray(fitzpatrick_values, dtype=np.int64)

    slices: Dict[str, np.ndarray] = {
        "FST I-III": fst <= 3,
        "FST IV-VI": fst >= 4,
    }
    audit: Dict[str, Dict[str, float]] = {}

    for name, mask in slices.items():
        n_sub = int(np.sum(mask))
        if n_sub == 0:
            audit[name] = {"n": 0.0}
            continue
        metrics = compute_clinical_metrics(y[mask], p[mask])
        metrics["n"] = float(n_sub)
        if conformal_covered is not None:
            metrics["conformal_coverage"] = round(
                float(np.mean(conformal_covered[mask])), 4
            )
        audit[name] = metrics

    # Compute absolute disparity deltas between FST I-III and FST IV-VI
    disparity: Dict[str, float] = {}
    if "FST I-III" in audit and "FST IV-VI" in audit:
        for key in (
            "high_risk_auroc",
            "high_risk_auprc",
            "sens_at_90_spec",
            "ece",
            "brier_score",
            "conformal_coverage",
        ):
            if key in audit["FST I-III"] and key in audit["FST IV-VI"]:
                disparity[key] = round(
                    abs(audit["FST I-III"][key] - audit["FST IV-VI"][key]), 4
                )
    audit["Disparity_Delta"] = disparity
    return audit
