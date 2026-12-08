"""End-to-end 3-stage DermCase-AI sequential triage engine and policy evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from dermcase.acquisition_policy import Stage1AcquisitionPolicy
from dermcase.conformal import SplitConformalClassifier
from dermcase.metrics import (
    ReliabilityBins,
    compute_clinical_metrics,
    compute_ece_and_reliability,
    compute_fitzpatrick_fairness_audit,
)
from dermcase.schemas import (
    DEFAULT_SEED,
    DISCLAIMER,
    ClinicalCaseInput,
    ImagingModality,
    ModalityCostConfig,
    ModelTier,
    Stage1Decision,
    TriageClass,
    TriageDecision,
)
from dermcase.synthetic_cohort import (
    SyntheticCaseRecord,
    SyntheticCohort,
    generate_synthetic_cohort,
)
from dermcase.tiered_vision import TieredVisionRouter


@dataclass
class PolicyEvaluationResult:
    """Aggregated evaluation results for one triage policy on the test cohort."""

    policy_name: str
    metrics: Dict[str, float]
    reliability: ReliabilityBins
    fairness_audit: Dict[str, Dict[str, float]]
    mean_cost_gbp: float
    mean_latency_ms: float
    heavy_escalation_rate: float
    immediate_2ww_rate: float
    dermoscopy_rate: float
    macro_rate: float
    compute_saved_pct: float
    active_params_mean: float
    conformal_coverage: float
    avg_set_size: float
    abstention_rate: float
    probs: np.ndarray


class DermCaseEngine:
    """Unified 3-stage sequential dermatology triage system."""

    def __init__(
        self,
        red_flag_threshold: float = 0.70,
        entropy_threshold: float = 0.55,
        alpha: float = 0.10,
        cost_config: Optional[ModalityCostConfig] = None,
        image_size: int = 128,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.seed = seed
        self.cost_config = cost_config or ModalityCostConfig()
        self.stage1 = Stage1AcquisitionPolicy(
            red_flag_threshold=red_flag_threshold,
            cost_config=self.cost_config,
            seed=seed,
        )
        self.stage2 = TieredVisionRouter(
            entropy_threshold=entropy_threshold,
            image_size=image_size,
            seed=seed,
        )
        self.conformal_adaptive = SplitConformalClassifier(alpha=alpha)
        self.conformal_history = SplitConformalClassifier(alpha=alpha)
        self.conformal_edge = SplitConformalClassifier(alpha=alpha)
        self.conformal_heavy = SplitConformalClassifier(alpha=alpha)
        self.cohort: Optional[SyntheticCohort] = None
        self._fitted: bool = False

    def fit(
        self,
        cohort: Optional[SyntheticCohort] = None,
        n_samples: int = 900,
    ) -> "DermCaseEngine":
        """Train Stage 1 & Stage 2 models and calibrate Stage 3 conformal sets."""
        self.cohort = cohort or generate_synthetic_cohort(
            n_samples=n_samples, seed=self.seed
        )
        self.stage1.fit(self.cohort.train, self.cohort.calibration)
        self.stage2.fit(self.cohort.train, self.cohort.calibration, self.stage1)

        # Calibrate split-conformal predictors on the held-out calibration split
        cal_labels = np.array([r.label for r in self.cohort.calibration], dtype=np.int64)

        cal_hist_probs = self._collect_policy_probs(
            self.cohort.calibration, policy="History-Only"
        )
        cal_edge_probs = self._collect_policy_probs(
            self.cohort.calibration, policy="Static-Edge-Model"
        )
        cal_heavy_probs = self._collect_policy_probs(
            self.cohort.calibration, policy="Always-Heavy-Model"
        )
        cal_adapt_probs = self._collect_policy_probs(
            self.cohort.calibration, policy="DermCase-Adaptive-Policy"
        )

        self.conformal_history.calibrate(cal_hist_probs, cal_labels)
        self.conformal_edge.calibrate(cal_edge_probs, cal_labels)
        self.conformal_heavy.calibrate(cal_heavy_probs, cal_labels)
        self.conformal_adaptive.calibrate(cal_adapt_probs, cal_labels)
        self._fitted = True
        return self

    def _collect_policy_probs(
        self, records: List[SyntheticCaseRecord], policy: str
    ) -> np.ndarray:
        probs_list: List[np.ndarray] = []
        for rec in records:
            prior = self.stage1.predict_prior_proba(rec.case)
            if policy == "History-Only":
                probs_list.append(prior)
            elif policy == "Static-Edge-Model":
                s2, _ = self.stage2.route_single(
                    rec.case,
                    prior,
                    modality=ImagingModality.SMARTPHONE_MACRO,
                    latent_morphology=rec.latent_morphology,
                    case_seed=rec.case_seed,
                    force_tier=ModelTier.EDGE_MOBILENETV3,
                )
                probs_list.append(
                    np.array([s2.posterior_probs[c.value] for c in TriageClass.ordered()])
                )
            elif policy == "Always-Heavy-Model":
                s2, _ = self.stage2.route_single(
                    rec.case,
                    prior,
                    modality=ImagingModality.POLARIZED_DERMOSCOPY,
                    latent_morphology=rec.latent_morphology,
                    case_seed=rec.case_seed,
                    force_tier=ModelTier.HEAVY_CONVNEXT_TINY,
                )
                probs_list.append(
                    np.array([s2.posterior_probs[c.value] for c in TriageClass.ordered()])
                )
            else:
                s1 = self.stage1.decide(rec.case)
                s2, _ = self.stage2.route_single(
                    rec.case,
                    prior,
                    modality=s1.selected_modality,
                    latent_morphology=rec.latent_morphology,
                    case_seed=rec.case_seed,
                )
                probs_list.append(
                    np.array([s2.posterior_probs[c.value] for c in TriageClass.ordered()])
                )
        return np.vstack(probs_list)

    def predict_case(
        self,
        case: ClinicalCaseInput,
        latent_morphology: Optional[np.ndarray] = None,
        case_seed: int = DEFAULT_SEED,
        red_flag_threshold: Optional[float] = None,
        entropy_threshold: Optional[float] = None,
        alpha: Optional[float] = None,
        cost_config: Optional[ModalityCostConfig] = None,
    ) -> Tuple[TriageDecision, Optional[np.ndarray]]:
        """Run full 3-stage adaptive triage for a single clinical presentation."""
        if not self._fitted:
            raise RuntimeError("DermCaseEngine must be fitted before inference.")

        # Temporarily apply overrides if supplied (e.g., interactive UI sliders)
        orig_rf = self.stage1.red_flag_threshold
        orig_cc = self.stage1.cost_config
        if red_flag_threshold is not None:
            self.stage1.red_flag_threshold = red_flag_threshold
        if cost_config is not None:
            self.stage1.cost_config = cost_config

        try:
            s1: Stage1Decision = self.stage1.decide(case)
            prior = np.array([s1.prior_probs[c.value] for c in TriageClass.ordered()])
            s2, rgb_img = self.stage2.route_single(
                case=case,
                prior_probs=prior,
                modality=s1.selected_modality,
                latent_morphology=latent_morphology,
                case_seed=case_seed,
                entropy_threshold_override=entropy_threshold,
            )
            final_vec = np.array(
                [s2.posterior_probs[c.value] for c in TriageClass.ordered()],
                dtype=np.float64,
            )
            s3 = self.conformal_adaptive.predict_set(final_vec, alpha_override=alpha)

            active_cc = cost_config or self.cost_config
            total_cost = (
                active_cc.history_cost_gbp
                + active_cc.modality_cost(s1.selected_modality)
                + active_cc.compute_cost(s2.model_tier)
            )
        finally:
            self.stage1.red_flag_threshold = orig_rf
            self.stage1.cost_config = orig_cc

        pred_idx = int(np.argmax(final_vec))
        pred_label = TriageClass.ordered()[pred_idx].value

        if s1.immediate_2ww_escalation:
            action = "Urgent 2-Week-Wait (2WW) Teledermatology — Immediate Escalation"
        elif s3.abstention_required:
            if TriageClass.HIGH_RISK.value in s3.prediction_set:
                action = (
                    "Clinician Review Required (Expedited 2WW Safety Check) — "
                    f"Ambiguous set {{{', '.join(s3.prediction_set)}}}"
                )
            else:
                action = (
                    "Clinician Review Required (Routine Teledermatology) — "
                    f"Ambiguous set {{{', '.join(s3.prediction_set)}}}"
                )
        elif pred_label == TriageClass.HIGH_RISK.value:
            action = "Urgent 2-Week-Wait (2WW) Dermatology Referral"
        elif pred_label == TriageClass.ATYPICAL.value:
            action = "Routine Teledermatology / Short-Term Dermoscopic Monitoring"
        else:
            action = "Low-Risk Benign Pathway — Primary Care Reassurance & Safety-Netting"

        decision = TriageDecision(
            case_id=case.case_id,
            stage1=s1,
            stage2=s2,
            stage3=s3,
            final_probs=s2.posterior_probs,
            predicted_label=pred_label,
            clinical_action=action,
            total_cost_gbp=round(total_cost, 2),
            fitzpatrick_subgroup=case.fitzpatrick_type.subgroup,
            disclaimer=DISCLAIMER,
        )
        return decision, rgb_img

    def evaluate_policy(
        self,
        policy_name: str,
        records: Optional[List[SyntheticCaseRecord]] = None,
        red_flag_threshold: Optional[float] = None,
        entropy_threshold: Optional[float] = None,
        alpha: Optional[float] = None,
        cost_config: Optional[ModalityCostConfig] = None,
    ) -> PolicyEvaluationResult:
        """Evaluate one of the 4 benchmark policies on the test cohort."""
        if not self._fitted or self.cohort is None:
            raise RuntimeError("DermCaseEngine must be fitted before evaluation.")

        eval_records = records if records is not None else self.cohort.test
        cc = cost_config or self.cost_config
        classes = TriageClass.ordered()

        orig_rf = self.stage1.red_flag_threshold
        orig_cc = self.stage1.cost_config
        if red_flag_threshold is not None:
            self.stage1.red_flag_threshold = red_flag_threshold
        if cost_config is not None:
            self.stage1.cost_config = cost_config

        probs_rows: List[np.ndarray] = []
        y_true_list: List[int] = []
        fst_list: List[int] = []
        costs: List[float] = []
        latencies: List[float] = []
        params_list: List[int] = []
        saved_list: List[float] = []
        heavy_flags: List[int] = []
        imm_2ww_flags: List[int] = []
        derm_flags: List[int] = []
        macro_flags: List[int] = []
        covered_flags: List[int] = []
        set_sizes: List[int] = []
        abstain_flags: List[int] = []

        conformal_map = {
            "History-Only": self.conformal_history,
            "Static-Edge-Model": self.conformal_edge,
            "Always-Heavy-Model": self.conformal_heavy,
            "DermCase-Adaptive-Policy": self.conformal_adaptive,
        }
        conformal = conformal_map[policy_name]

        try:
            for rec in eval_records:
                prior = self.stage1.predict_prior_proba(rec.case)
                if policy_name == "History-Only":
                    modality = ImagingModality.NONE_HISTORY_ONLY
                    imm_2ww = False
                    s2, _ = self.stage2.route_single(
                        rec.case,
                        prior,
                        modality=modality,
                        force_tier=ModelTier.HISTORY_ONLY,
                    )
                elif policy_name == "Static-Edge-Model":
                    modality = ImagingModality.SMARTPHONE_MACRO
                    imm_2ww = False
                    s2, _ = self.stage2.route_single(
                        rec.case,
                        prior,
                        modality=modality,
                        latent_morphology=rec.latent_morphology,
                        case_seed=rec.case_seed,
                        force_tier=ModelTier.EDGE_MOBILENETV3,
                    )
                elif policy_name == "Always-Heavy-Model":
                    modality = ImagingModality.POLARIZED_DERMOSCOPY
                    imm_2ww = False
                    s2, _ = self.stage2.route_single(
                        rec.case,
                        prior,
                        modality=modality,
                        latent_morphology=rec.latent_morphology,
                        case_seed=rec.case_seed,
                        force_tier=ModelTier.HEAVY_CONVNEXT_TINY,
                    )
                else:
                    s1 = self.stage1.decide(rec.case)
                    modality = s1.selected_modality
                    imm_2ww = s1.immediate_2ww_escalation
                    s2, _ = self.stage2.route_single(
                        rec.case,
                        prior,
                        modality=modality,
                        latent_morphology=rec.latent_morphology,
                        case_seed=rec.case_seed,
                        entropy_threshold_override=entropy_threshold,
                    )

                p_vec = np.array(
                    [s2.posterior_probs[c.value] for c in classes], dtype=np.float64
                )
                c_res = conformal.predict_set(p_vec, alpha_override=alpha)

                total_cost = (
                    cc.history_cost_gbp
                    + cc.modality_cost(modality)
                    + cc.compute_cost(s2.model_tier)
                )

                probs_rows.append(p_vec)
                y_true_list.append(rec.label)
                fst_list.append(rec.case.fitzpatrick_type.value)
                costs.append(total_cost)
                latencies.append(s2.latency_ms)
                params_list.append(s2.active_params)
                saved_list.append(s2.compute_saved_pct)
                heavy_flags.append(int(s2.escalated_to_heavy))
                imm_2ww_flags.append(int(imm_2ww))
                derm_flags.append(int(modality == ImagingModality.POLARIZED_DERMOSCOPY))
                macro_flags.append(int(modality == ImagingModality.SMARTPHONE_MACRO))
                covered_flags.append(int(classes[rec.label].value in c_res.prediction_set))
                set_sizes.append(c_res.set_size)
                abstain_flags.append(int(c_res.abstention_required))
        finally:
            self.stage1.red_flag_threshold = orig_rf
            self.stage1.cost_config = orig_cc

        y_true = np.array(y_true_list, dtype=np.int64)
        probs = np.vstack(probs_rows)
        fst_arr = np.array(fst_list, dtype=np.int64)
        cov_arr = np.array(covered_flags, dtype=np.float64)

        metrics = compute_clinical_metrics(y_true, probs)
        rel = compute_ece_and_reliability(y_true, probs, n_bins=10)
        fairness = compute_fitzpatrick_fairness_audit(
            y_true, probs, fst_arr, conformal_covered=cov_arr
        )

        return PolicyEvaluationResult(
            policy_name=policy_name,
            metrics=metrics,
            reliability=rel,
            fairness_audit=fairness,
            mean_cost_gbp=round(float(np.mean(costs)), 2),
            mean_latency_ms=round(float(np.mean(latencies)), 2),
            heavy_escalation_rate=round(float(np.mean(heavy_flags)), 4),
            immediate_2ww_rate=round(float(np.mean(imm_2ww_flags)), 4),
            dermoscopy_rate=round(float(np.mean(derm_flags)), 4),
            macro_rate=round(float(np.mean(macro_flags)), 4),
            compute_saved_pct=round(float(np.mean(saved_list)), 2),
            active_params_mean=round(float(np.mean(params_list)), 0),
            conformal_coverage=round(float(np.mean(cov_arr)), 4),
            avg_set_size=round(float(np.mean(set_sizes)), 3),
            abstention_rate=round(float(np.mean(abstain_flags)), 4),
            probs=probs,
        )

    def evaluate_all_policies(
        self,
        red_flag_threshold: Optional[float] = None,
        entropy_threshold: Optional[float] = None,
        alpha: Optional[float] = None,
        cost_config: Optional[ModalityCostConfig] = None,
    ) -> List[PolicyEvaluationResult]:
        """Evaluate all 4 required benchmark policies on the held-out test split."""
        policy_names = [
            "History-Only",
            "Static-Edge-Model",
            "Always-Heavy-Model",
            "DermCase-Adaptive-Policy",
        ]
        return [
            self.evaluate_policy(
                name,
                red_flag_threshold=red_flag_threshold,
                entropy_threshold=entropy_threshold,
                alpha=alpha,
                cost_config=cost_config,
            )
            for name in policy_names
        ]
