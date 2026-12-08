"""Stage 3: Split-Conformal Prediction & Safe Clinical Abstention.

Implements Split-Conformal Least Ambiguous Classifier (LAC; Sadinle et al., 2019)
at target coverage (1 - alpha = 0.90 by default). Borderline lesions yield explicit
set-valued outputs (e.g., {'Atypical', 'High-Risk'}) and trigger
'Clinician Review Required' instead of overconfident single-label guesses.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from dermcase.schemas import ConformalPredictionResult, TriageClass


class SplitConformalClassifier:
    """Split-conformal predictor using LAC nonconformity scores s(x, y) = 1 - p_y(x)."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.q_hat: float = 0.95
        self._cal_scores: np.ndarray = np.array([], dtype=np.float64)
        self._calibrated: bool = False

    @staticmethod
    def _lac_nonconformity_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute LAC nonconformity score s_i = 1 - p(y_i | x_i)."""
        n_samples = probs.shape[0]
        return 1.0 - probs[np.arange(n_samples), y]

    def calibrate(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        alpha: float | None = None,
    ) -> float:
        """Calibrate conformal quantile q_hat on held-out calibration probabilities."""
        if alpha is not None:
            if not (0.0 < alpha < 1.0):
                raise ValueError(f"alpha must be in (0, 1), got {alpha}")
            self.alpha = alpha

        cal_probs = np.asarray(cal_probs, dtype=np.float64)
        cal_labels = np.asarray(cal_labels, dtype=np.int64)
        n = len(cal_labels)
        if n == 0:
            raise ValueError("Calibration set must be non-empty.")

        self._cal_scores = self._lac_nonconformity_scores(cal_probs, cal_labels)
        self.q_hat = self._quantile_for_alpha(self.alpha)
        self._calibrated = True
        return self.q_hat

    def _quantile_for_alpha(self, alpha: float) -> float:
        n = len(self._cal_scores)
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
        return float(np.quantile(self._cal_scores, level, method="higher"))

    def predict_set(
        self,
        probs: np.ndarray,
        alpha_override: float | None = None,
    ) -> ConformalPredictionResult:
        """Produce a split-conformal prediction set and safe abstention decision."""
        if not self._calibrated:
            raise RuntimeError("SplitConformalClassifier must be calibrated before prediction.")

        alpha = alpha_override if alpha_override is not None else self.alpha
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        q_hat = self._quantile_for_alpha(alpha)

        p = np.asarray(probs, dtype=np.float64)
        p = p / np.sum(p)

        classes = TriageClass.ordered()
        # Include all classes y with nonconformity score 1 - p_y <= q_hat
        included_indices = [
            idx for idx in range(len(classes)) if (1.0 - float(p[idx])) <= q_hat
        ]
        # Guarantee non-empty set by including top-1 if threshold is stricter than max(p)
        if not included_indices:
            included_indices = [int(np.argmax(p))]

        pred_set = [classes[idx].value for idx in included_indices]
        abstention_required = len(pred_set) != 1

        if abstention_required:
            reason = (
                f"Clinician Review Required: conformal set {{{', '.join(pred_set)}}} "
                f"at {1.0 - alpha:.0%} target coverage indicates diagnostic ambiguity."
            )
        else:
            reason = (
                f"Single-class conformal set {{{pred_set[0]}}} at {1.0 - alpha:.0%} "
                "target coverage (no safe-abstention trigger)."
            )

        return ConformalPredictionResult(
            alpha=round(alpha, 4),
            target_coverage=round(1.0 - alpha, 4),
            q_hat=round(q_hat, 4),
            prediction_set=pred_set,
            set_size=len(pred_set),
            abstention_required=abstention_required,
            abstention_reason=reason,
        )

    def evaluate_sets(
        self,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha_override: float | None = None,
    ) -> Tuple[float, float, float]:
        """Return (empirical_coverage, avg_set_size, abstention_rate) on test data."""
        classes = TriageClass.ordered()
        covered = 0
        total_size = 0
        abstained = 0
        for p, y in zip(test_probs, test_labels):
            res = self.predict_set(p, alpha_override=alpha_override)
            if classes[int(y)].value in res.prediction_set:
                covered += 1
            total_size += res.set_size
            if res.abstention_required:
                abstained += 1
        n = max(1, len(test_labels))
        return covered / n, total_size / n, abstained / n
