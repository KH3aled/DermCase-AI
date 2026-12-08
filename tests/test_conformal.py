"""Unit tests for Stage 3 split-conformal prediction and safe abstention."""

from __future__ import annotations

import numpy as np
import pytest

from dermcase.conformal import SplitConformalClassifier


def test_conformal_empirical_coverage_meets_target() -> None:
    """Split-conformal APS must achieve >= (1 - alpha) marginal coverage on exchangeable data."""
    rng = np.random.default_rng(42)
    n_cal, n_test = 400, 400

    # Generate well-behaved calibrated probabilities & labels drawn from them
    raw_cal = rng.dirichlet([0.6, 0.6, 0.6], size=n_cal)
    y_cal = np.array([rng.choice(3, p=p) for p in raw_cal], dtype=np.int64)

    raw_test = rng.dirichlet([0.6, 0.6, 0.6], size=n_test)
    y_test = np.array([rng.choice(3, p=p) for p in raw_test], dtype=np.int64)

    conformal = SplitConformalClassifier(alpha=0.10)
    q_hat = conformal.calibrate(raw_cal, y_cal)
    assert 0.5 <= q_hat <= 1.0

    cov, avg_size, abstain_rate = conformal.evaluate_sets(raw_test, y_test)
    # Allow small finite-sample binomial tolerance around 0.90
    assert cov >= 0.86
    assert 1.0 <= avg_size <= 3.0
    assert 0.0 <= abstain_rate <= 1.0


def test_borderline_distribution_triggers_abstention() -> None:
    """Ambiguous [0.08, 0.47, 0.45] posterior must produce multi-class set and abstain."""
    rng = np.random.default_rng(42)
    raw_cal = rng.dirichlet([0.8, 0.8, 0.8], size=300)
    y_cal = np.array([rng.choice(3, p=p) for p in raw_cal], dtype=np.int64)

    conformal = SplitConformalClassifier(alpha=0.10)
    conformal.calibrate(raw_cal, y_cal)

    res = conformal.predict_set(np.array([0.08, 0.47, 0.45]))
    assert res.abstention_required is True
    assert res.set_size >= 2
    assert "Atypical" in res.prediction_set
    assert "High-Risk" in res.prediction_set
    assert "Clinician Review Required" in res.abstention_reason


def test_confident_distribution_no_abstention() -> None:
    """Highly confident benign prediction [0.97, 0.02, 0.01] yields singleton set."""
    rng = np.random.default_rng(42)
    raw_cal = rng.dirichlet([0.5, 0.5, 0.5], size=300)
    y_cal = np.array([rng.choice(3, p=p) for p in raw_cal], dtype=np.int64)

    conformal = SplitConformalClassifier(alpha=0.10)
    conformal.calibrate(raw_cal, y_cal)

    res = conformal.predict_set(np.array([0.97, 0.02, 0.01]))
    assert res.prediction_set == ["Benign"]
    assert res.set_size == 1
    assert res.abstention_required is False


def test_invalid_alpha_raises() -> None:
    with pytest.raises(ValueError):
        SplitConformalClassifier(alpha=1.2)
    with pytest.raises(ValueError):
        SplitConformalClassifier(alpha=0.0)
