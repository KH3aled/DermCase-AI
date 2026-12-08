"""Unit tests for Stage 1 acquisition policy, Stage 2 tiered vision routing, and pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from dermcase.acquisition_policy import Stage1AcquisitionPolicy, normalized_entropy
from dermcase.pipeline import DermCaseEngine
from dermcase.schemas import (
    DISCLAIMER,
    AnatomicalSite,
    ClinicalCaseInput,
    FitzpatrickType,
    ImagingModality,
    ModelTier,
)
from dermcase.synthetic_cohort import generate_synthetic_cohort


@pytest.fixture(scope="module")
def fitted_stage1() -> Stage1AcquisitionPolicy:
    cohort = generate_synthetic_cohort(n_samples=300, seed=42)
    policy = Stage1AcquisitionPolicy(red_flag_threshold=0.70, seed=42)
    policy.fit(cohort.train, cohort.calibration)
    return policy


def test_urgent_red_flag_immediate_2ww_escalation(
    fitted_stage1: Stage1AcquisitionPolicy,
) -> None:
    """Urgent bleeding nodular scalp lesion must bypass imaging and escalate to 2WW."""
    urgent_case = ClinicalCaseInput(
        case_id="TEST-URGENT",
        age=76,
        anatomical_site=AnatomicalSite.SCALP,
        fitzpatrick_type=FitzpatrickType.II,
        diameter_mm=14.0,
        asymmetry=True,
        border_irregularity=True,
        color_variegation=True,
        evolving=True,
        spontaneous_bleeding_or_ulceration=True,
        immunosuppressed=True,
        personal_or_family_history_skin_cancer=True,
        nodular_firm_growing=True,
        lesion_duration_months=2.0,
    )
    decision = fitted_stage1.decide(urgent_case)
    assert decision.red_flag_risk >= 0.70
    assert decision.immediate_2ww_escalation is True
    assert decision.selected_modality == ImagingModality.NONE_DIRECT_2WW


def test_low_risk_trunk_naevus_selects_low_cost_macro(
    fitted_stage1: Stage1AcquisitionPolicy,
) -> None:
    """Stable low-risk trunk naevus should not escalate to 2WW and should pick Macro."""
    benign_case = ClinicalCaseInput(
        case_id="TEST-BENIGN",
        age=30,
        anatomical_site=AnatomicalSite.TRUNK,
        fitzpatrick_type=FitzpatrickType.II,
        diameter_mm=3.5,
        asymmetry=False,
        border_irregularity=False,
        color_variegation=False,
        evolving=False,
        spontaneous_bleeding_or_ulceration=False,
        immunosuppressed=False,
        personal_or_family_history_skin_cancer=False,
        nodular_firm_growing=False,
        lesion_duration_months=60.0,
    )
    decision = fitted_stage1.decide(benign_case)
    assert decision.immediate_2ww_escalation is False
    assert decision.red_flag_risk < 0.30
    assert decision.selected_modality == ImagingModality.SMARTPHONE_MACRO


def test_ambiguous_acral_fst_v_prefers_dermoscopy(
    fitted_stage1: Stage1AcquisitionPolicy,
) -> None:
    """Ambiguous acral lesion in Fitzpatrick V skin should have high dermoscopy EVOI."""
    acral_case = ClinicalCaseInput(
        case_id="TEST-ACRAL",
        age=56,
        anatomical_site=AnatomicalSite.ACRAL,
        fitzpatrick_type=FitzpatrickType.V,
        diameter_mm=7.0,
        asymmetry=True,
        border_irregularity=True,
        color_variegation=True,
        evolving=False,
        spontaneous_bleeding_or_ulceration=False,
        immunosuppressed=False,
        personal_or_family_history_skin_cancer=False,
        nodular_firm_growing=False,
        lesion_duration_months=10.0,
    )
    decision = fitted_stage1.decide(acral_case)
    assert decision.immediate_2ww_escalation is False
    assert decision.selected_modality == ImagingModality.POLARIZED_DERMOSCOPY
    assert decision.evoi_dermoscopy_gbp > decision.evoi_macro_gbp


def test_normalized_entropy_bounds() -> None:
    assert normalized_entropy(np.array([1.0, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-6)
    assert normalized_entropy(np.array([1 / 3, 1 / 3, 1 / 3])) == pytest.approx(1.0, abs=1e-6)


def test_end_to_end_pipeline_reproducibility_and_disclaimer() -> None:
    """Full 3-stage engine produces deterministic decisions and carries governance disclaimer."""
    engine = DermCaseEngine(seed=42, image_size=64).fit(n_samples=180)
    assert engine.stage2.edge_params > 1_000_000
    assert engine.stage2.heavy_params > 25_000_000

    sample_case = engine.cohort.test[0].case
    dec1, _ = engine.predict_case(sample_case, case_seed=42)
    dec2, _ = engine.predict_case(sample_case, case_seed=42)

    assert dec1.final_probs == dec2.final_probs
    assert dec1.stage3.prediction_set == dec2.stage3.prediction_set
    assert dec1.disclaimer == DISCLAIMER
    assert dec1.stage2.model_tier in (
        ModelTier.HISTORY_ONLY,
        ModelTier.EDGE_MOBILENETV3,
        ModelTier.HEAVY_CONVNEXT_TINY,
    )


def test_gradio_app_three_clinical_scenarios() -> None:
    """Verify app.py builds cleanly and handles all 3 clinical vignette presets."""
    import importlib.util
    from pathlib import Path

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    spec = importlib.util.spec_from_file_location("dermcase_app", app_path)
    assert spec is not None and spec.loader is not None
    app_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app_mod)

    # Inject lightweight engine for fast unit-test execution
    app_mod._ENGINE = DermCaseEngine(seed=42, image_size=64).fit(n_samples=180)

    # Scenario 1: Urgent bleeding nodular scalp lesion -> Immediate 2WW
    s1_sum, s1_st1, _, _, s1_probs, s1_img = app_mod.run_interactive_triage(
        *app_mod.load_preset_urgent()
    )
    assert "URGENT 2WW ESCALATION" in s1_sum
    assert "Immediate 2WW Bypass:** `Yes`" in s1_st1
    assert s1_img is None
    assert sum(s1_probs.values()) == pytest.approx(1.0, abs=0.02)

    # Scenario 2: Low-risk stable trunk naevus -> Macro + Edge
    _, s2_st1, s2_st2, _, _, s2_img = app_mod.run_interactive_triage(
        *app_mod.load_preset_low_risk()
    )
    assert "Smartphone Macro Photo" in s2_st1
    assert "mobilenetv3_small_100" in s2_st2
    assert s2_img is not None and s2_img.ndim == 3

    # Scenario 3: Ambiguous acral lesion in Fitzpatrick V -> Polarized Dermoscopy
    _, s3_st1, _, s3_st3, _, s3_img = app_mod.run_interactive_triage(
        *app_mod.load_preset_acral_fst5()
    )
    assert "Selected Modality:** `Polarized Dermoscopy`" in s3_st1
    assert "Conformal Prediction Set" in s3_st3
    assert s3_img is not None and s3_img.ndim == 3

    # Verify Gradio Blocks UI compiles with all 3 tabs
    demo = app_mod.build_app()
    assert demo is not None
