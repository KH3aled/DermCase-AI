"""Unit tests for clinical evaluation metrics, calibration, and Fitzpatrick fairness audit."""

from __future__ import annotations

import numpy as np
import pytest

from dermcase.metrics import (
    compute_clinical_metrics,
    compute_ece_and_reliability,
    compute_fitzpatrick_fairness_audit,
    compute_multiclass_brier_score,
    compute_sensitivity_at_specificity,
)


def test_perfect_predictions_metrics() -> None:
    y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    probs = np.array(
        [
            [0.98, 0.01, 0.01],
            [0.96, 0.02, 0.02],
            [0.02, 0.96, 0.02],
            [0.01, 0.98, 0.01],
            [0.01, 0.01, 0.98],
            [0.02, 0.02, 0.96],
        ],
        dtype=np.float64,
    )
    metrics = compute_clinical_metrics(y, probs)
    assert metrics["high_risk_auroc"] == pytest.approx(1.0)
    assert metrics["high_risk_auprc"] == pytest.approx(1.0)
    assert metrics["macro_auroc"] == pytest.approx(1.0)
    assert metrics["sens_at_90_spec"] == pytest.approx(1.0)
    assert metrics["sens_at_95_spec"] == pytest.approx(1.0)
    assert metrics["ece"] < 0.05
    assert metrics["brier_score"] < 0.01


def test_sensitivity_at_high_specificity_ordering() -> None:
    rng = np.random.default_rng(42)
    y = np.array([0] * 100 + [1] * 50)
    scores = np.concatenate([rng.normal(0.3, 0.15, 100), rng.normal(0.7, 0.15, 50)])
    s90 = compute_sensitivity_at_specificity(y, scores, target_specificity=0.90)
    s95 = compute_sensitivity_at_specificity(y, scores, target_specificity=0.95)
    assert 0.0 <= s95 <= s90 <= 1.0


def test_reliability_bins_sum_to_total_samples() -> None:
    rng = np.random.default_rng(42)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=120)
    y = rng.integers(0, 3, size=120)
    rel = compute_ece_and_reliability(y, probs, n_bins=10)
    assert int(np.sum(rel.bin_counts)) == 120
    assert 0.0 <= rel.ece <= 1.0
    assert 0.0 <= compute_multiclass_brier_score(y, probs) <= 2.0


def test_fitzpatrick_fairness_audit_slices_and_deltas() -> None:
    rng = np.random.default_rng(42)
    n = 120
    y = rng.integers(0, 3, size=n)
    probs = np.eye(3)[y] * 0.75 + rng.dirichlet([1.0, 1.0, 1.0], size=n) * 0.25
    fst = np.array([1, 2, 3, 4, 5, 6] * (n // 6), dtype=np.int64)
    cov = np.ones(n, dtype=np.float64) * 0.9

    audit = compute_fitzpatrick_fairness_audit(y, probs, fst, conformal_covered=cov)
    assert "FST I-III" in audit
    assert "FST IV-VI" in audit
    assert "Disparity_Delta" in audit
    assert audit["FST I-III"]["n"] == 60.0
    assert audit["FST IV-VI"]["n"] == 60.0
    assert "high_risk_auroc" in audit["Disparity_Delta"]
    assert audit["Disparity_Delta"]["conformal_coverage"] == pytest.approx(0.0)
