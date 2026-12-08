"""Stage 1: History Gate, Calibrated Clinical Prior, and EVOI Modality Selector.

Evaluates low-cost structured clinical metadata before acquiring any image:
  1. Computes calibrated 3-class clinical prior P(y | History).
  2. Applies the 2-Week-Wait (2WW) red-flag gate (red_flag_risk >= 0.70) to
     escalate high-risk presentations immediately without imaging delay.
  3. Otherwise computes Expected Value of Information (EVOI) to choose the
     minimum-cost imaging modality: Smartphone Macro Photo vs Polarized Dermoscopy.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dermcase.schemas import (
    DEFAULT_SEED,
    AnatomicalSite,
    ClinicalCaseInput,
    ImagingModality,
    ModalityCostConfig,
    Stage1Decision,
    TriageClass,
)
from dermcase.synthetic_cohort import SyntheticCaseRecord, case_to_feature_vector


def normalized_entropy(probs: np.ndarray) -> float:
    """Return Shannon entropy normalized to [0, 1] for a 3-class distribution."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    return float(-np.sum(p * np.log(p)) / np.log(len(p)))


class Stage1AcquisitionPolicy:
    """Calibrated clinical history prior model + EVOI modality acquisition policy."""

    def __init__(
        self,
        red_flag_threshold: float = 0.70,
        cost_config: Optional[ModalityCostConfig] = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.red_flag_threshold = red_flag_threshold
        self.cost_config = cost_config or ModalityCostConfig()
        self.seed = seed
        self._scaler = StandardScaler()
        self._clf = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=seed,
        )
        self._temperature: float = 1.0
        self._fitted: bool = False

    def fit(
        self,
        train_records: List[SyntheticCaseRecord],
        cal_records: Optional[List[SyntheticCaseRecord]] = None,
    ) -> "Stage1AcquisitionPolicy":
        """Fit calibrated clinical prior on structured history features."""
        X_train = np.vstack([case_to_feature_vector(r.case) for r in train_records])
        y_train = np.array([r.label for r in train_records], dtype=np.int64)

        X_train_scaled = self._scaler.fit_transform(X_train)
        self._clf.fit(X_train_scaled, y_train)

        # Temperature-scale on calibration split (or training split if unavailable)
        cal_src = cal_records if cal_records else train_records
        X_cal = self._scaler.transform(
            np.vstack([case_to_feature_vector(r.case) for r in cal_src])
        )
        y_cal = np.array([r.label for r in cal_src], dtype=np.int64)
        logits = self._clf.decision_function(X_cal)

        def nll(temp: float) -> float:
            probs = softmax(logits / temp, axis=1)
            probs = np.clip(probs, 1e-12, 1.0)
            return float(-np.mean(np.log(probs[np.arange(len(y_cal)), y_cal])))

        res = minimize_scalar(nll, bounds=(0.4, 3.0), method="bounded")
        self._temperature = float(res.x) if res.success else 1.0
        self._fitted = True
        return self

    def predict_prior_proba(self, case: ClinicalCaseInput) -> np.ndarray:
        """Return calibrated 3-class prior probabilities [Benign, Atypical, High-Risk]."""
        if not self._fitted:
            raise RuntimeError("Stage1AcquisitionPolicy must be fitted before prediction.")
        x = self._scaler.transform(case_to_feature_vector(case)[None, :])
        logits = self._clf.decision_function(x)
        probs = softmax(logits / self._temperature, axis=1)[0]
        return probs.astype(np.float64)

    def predict_prior_batch(self, cases: List[ClinicalCaseInput]) -> np.ndarray:
        """Batch calibrated prior probabilities (N, 3)."""
        if not self._fitted:
            raise RuntimeError("Stage1AcquisitionPolicy must be fitted before prediction.")
        X = self._scaler.transform(np.vstack([case_to_feature_vector(c) for c in cases]))
        logits = self._clf.decision_function(X)
        return softmax(logits / self._temperature, axis=1).astype(np.float64)

    def compute_red_flag_risk(
        self, case: ClinicalCaseInput, prior_probs: np.ndarray
    ) -> float:
        """Compute calibrated red-flag risk combining prior P(High-Risk) with clinical red flags."""
        p_high = float(prior_probs[2])
        # Clinical red-flag safety boost for acute bleeding/ulceration + nodular growth
        flag_boost = 0.0
        if case.spontaneous_bleeding_or_ulceration and case.nodular_firm_growing:
            flag_boost += 0.14
        elif case.spontaneous_bleeding_or_ulceration and case.evolving:
            flag_boost += 0.08
        if case.immunosuppressed and case.evolving and case.diameter_mm >= 8.0:
            flag_boost += 0.06
        return float(np.clip(p_high + flag_boost, 0.0, 0.995))

    def _expected_decision_loss(self, probs: np.ndarray) -> float:
        """Bayes minimum expected clinical loss (GBP equivalent) given posterior probs."""
        p_benign, p_atyp, p_high = float(probs[0]), float(probs[1]), float(probs[2])
        c = self.cost_config
        # Action 0: Reassure / Benign discharge
        loss_benign = (
            p_atyp * c.false_negative_atypical_cost
            + p_high * c.false_negative_high_risk_cost
        )
        # Action 1: Routine Teledermatology / Atypical follow-up
        loss_atypical = (
            p_benign * (0.35 * c.false_positive_2ww_cost)
            + p_high * (0.55 * c.false_negative_high_risk_cost)
        )
        # Action 2: Urgent 2WW Referral (scarce NHS 2WW pathway slot)
        loss_high = (
            p_benign * c.false_positive_2ww_cost
            + p_atyp * (0.60 * c.false_positive_2ww_cost)
        )
        return min(loss_benign, loss_atypical, loss_high)

    def compute_evoi(
        self, case: ClinicalCaseInput, prior_probs: np.ndarray
    ) -> Tuple[float, float]:
        """Compute net Expected Value of Information (GBP) for Macro vs Polarized Dermoscopy.

        EVOI(modality) = Expected Reduction in Clinical Decision Loss - Modality Cost.
        Polarized dermoscopy achieves higher diagnostic information gain on:
          - High-uncertainty cases (higher prior entropy)
          - Acral / nail-unit / scalp sites
          - Fitzpatrick IV-VI phototypes (cross-polarized contrast recovery)
        """
        current_loss = self._expected_decision_loss(prior_probs)
        ent = normalized_entropy(prior_probs)

        # Effective diagnostic information fraction (expected fractional reduction in Bayes loss)
        is_dark_fst = case.fitzpatrick_type.value >= 4
        is_difficult_site = case.anatomical_site in (
            AnatomicalSite.ACRAL,
            AnatomicalSite.NAIL_UNIT,
            AnatomicalSite.SCALP,
        )

        # Smartphone Macro information yield
        macro_yield = 0.52 * (0.55 + 0.45 * ent)
        if is_dark_fst:
            macro_yield *= 0.78  # surface glare & melanin reflectance limit macro contrast
        if is_difficult_site:
            macro_yield *= 0.62  # acral/nail/scalp structures require dermoscopic resolution

        # Polarized Dermoscopy information yield
        derm_yield = 0.84 * (0.60 + 0.40 * ent)
        if is_dark_fst:
            derm_yield *= 0.98  # cross-polarization preserves sub-surface pigment network
        if is_difficult_site:
            derm_yield *= 0.96

        macro_gain = current_loss * macro_yield
        derm_gain = current_loss * derm_yield

        evoi_macro = macro_gain - self.cost_config.smartphone_macro_cost_gbp
        evoi_derm = derm_gain - self.cost_config.polarized_dermoscopy_cost_gbp
        return float(evoi_macro), float(evoi_derm)

    def decide(self, case: ClinicalCaseInput) -> Stage1Decision:
        """Execute Stage 1 History Gate and EVOI modality selection."""
        prior = self.predict_prior_proba(case)
        red_flag_risk = self.compute_red_flag_risk(case, prior)
        evoi_macro, evoi_derm = self.compute_evoi(case, prior)

        prior_dict: Dict[str, float] = {
            cls.value: round(float(prior[cls.index]), 4)
            for cls in TriageClass.ordered()
        }

        if red_flag_risk >= self.red_flag_threshold:
            return Stage1Decision(
                prior_probs=prior_dict,
                red_flag_risk=round(red_flag_risk, 4),
                immediate_2ww_escalation=True,
                selected_modality=ImagingModality.NONE_DIRECT_2WW,
                evoi_macro_gbp=round(evoi_macro, 2),
                evoi_dermoscopy_gbp=round(evoi_derm, 2),
                rationale=(
                    f"Red-flag risk ({red_flag_risk:.2f}) >= {self.red_flag_threshold:.2f} "
                    "threshold: immediate Urgent 2-Week-Wait (2WW) Teledermatology escalation "
                    "without delaying for extra imaging."
                ),
            )

        # Select minimum-cost modality with highest net EVOI
        if evoi_derm > evoi_macro and evoi_derm > 0.0:
            selected = ImagingModality.POLARIZED_DERMOSCOPY
            rationale = (
                f"Polarized Dermoscopy selected (net EVOI £{evoi_derm:.1f} > "
                f"Macro £{evoi_macro:.1f}): high diagnostic uncertainty or challenging "
                f"site/phototype ({case.anatomical_site.value}, FST {case.fitzpatrick_type.name})."
            )
        else:
            selected = ImagingModality.SMARTPHONE_MACRO
            rationale = (
                f"Smartphone Macro Photo selected as minimum-cost imaging modality "
                f"(net EVOI £{evoi_macro:.1f} vs Dermoscopy £{evoi_derm:.1f})."
            )

        return Stage1Decision(
            prior_probs=prior_dict,
            red_flag_risk=round(red_flag_risk, 4),
            immediate_2ww_escalation=False,
            selected_modality=selected,
            evoi_macro_gbp=round(evoi_macro, 2),
            evoi_dermoscopy_gbp=round(evoi_derm, 2),
            rationale=rationale,
        )
