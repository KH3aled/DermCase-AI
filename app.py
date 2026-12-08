"""DermCase-AI: Interactive Gradio 5 Clinical Triage & Resource-Aware Policy Dashboard.

Author: Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology],
MSc Cosmetic Medicine, PGDip AI in Health Care)

Research prototype using synthetic/public benchmark data only. Not a medical device
and not validated for clinical diagnosis.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dermcase.pipeline import DermCaseEngine
from dermcase.schemas import (
    AUTHOR,
    DEFAULT_SEED,
    DISCLAIMER,
    AnatomicalSite,
    ClinicalCaseInput,
    FitzpatrickType,
    ModalityCostConfig,
)

RESULTS_DIR = REPO_ROOT / "results"
ASSETS_DIR = REPO_ROOT / "docs" / "assets"

# Singleton fitted engine (seed=42) for responsive interactive triage & simulation
_ENGINE: Optional[DermCaseEngine] = None


def get_engine() -> DermCaseEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = DermCaseEngine(
            red_flag_threshold=0.70,
            entropy_threshold=0.55,
            alpha=0.10,
            image_size=128,
            seed=DEFAULT_SEED,
        ).fit(n_samples=600)
    return _ENGINE


SITE_CHOICES: List[Tuple[str, str]] = [
    ("Head / Neck", AnatomicalSite.HEAD_NECK.value),
    ("Scalp", AnatomicalSite.SCALP.value),
    ("Trunk", AnatomicalSite.TRUNK.value),
    ("Upper Limb", AnatomicalSite.UPPER_LIMB.value),
    ("Lower Limb", AnatomicalSite.LOWER_LIMB.value),
    ("Acral (Palm / Sole)", AnatomicalSite.ACRAL.value),
    ("Nail Unit", AnatomicalSite.NAIL_UNIT.value),
]

FST_CHOICES: List[Tuple[str, int]] = [
    ("Fitzpatrick I (Very Fair)", 1),
    ("Fitzpatrick II (Fair)", 2),
    ("Fitzpatrick III (Medium)", 3),
    ("Fitzpatrick IV (Olive / Moderate Brown)", 4),
    ("Fitzpatrick V (Dark Brown)", 5),
    ("Fitzpatrick VI (Deeply Pigmented)", 6),
]


def load_preset_urgent() -> Tuple[Any, ...]:
    """Preset 1: Urgent bleeding nodular lesion on scalp."""
    return (
        76,
        AnatomicalSite.SCALP.value,
        2,
        14.0,
        2.0,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        0.90,
    )


def load_preset_low_risk() -> Tuple[Any, ...]:
    """Preset 2: Low-risk stable trunk naevus."""
    return (
        30,
        AnatomicalSite.TRUNK.value,
        2,
        3.5,
        60.0,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        0.90,
    )


def load_preset_acral_fst5() -> Tuple[Any, ...]:
    """Preset 3: Ambiguous acral lesion in Fitzpatrick V skin."""
    return (
        50,
        AnatomicalSite.ACRAL.value,
        5,
        6.5,
        10.0,
        True,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
        0.90,
    )


def run_interactive_triage(
    age: int,
    site: str,
    fst: int,
    diameter_mm: float,
    duration_months: float,
    asymmetry: bool,
    border_irregularity: bool,
    color_variegation: bool,
    evolving: bool,
    bleeding_ulceration: bool,
    immunosuppressed: bool,
    history_skin_cancer: bool,
    nodular_firm_growing: bool,
    target_coverage: float,
) -> Tuple[str, str, str, str, Dict[str, float], Optional[np.ndarray]]:
    engine = get_engine()
    case = ClinicalCaseInput(
        case_id="LIVE-CASE",
        age=int(age),
        anatomical_site=AnatomicalSite(site),
        fitzpatrick_type=FitzpatrickType(int(fst)),
        diameter_mm=float(diameter_mm),
        lesion_duration_months=float(duration_months),
        asymmetry=bool(asymmetry),
        border_irregularity=bool(border_irregularity),
        color_variegation=bool(color_variegation),
        evolving=bool(evolving),
        spontaneous_bleeding_or_ulceration=bool(bleeding_ulceration),
        immunosuppressed=bool(immunosuppressed),
        personal_or_family_history_skin_cancer=bool(history_skin_cancer),
        nodular_firm_growing=bool(nodular_firm_growing),
    )

    alpha = round(1.0 - float(target_coverage), 4)
    decision, rgb_img = engine.predict_case(case, case_seed=DEFAULT_SEED, alpha=alpha)

    s1 = decision.stage1
    s2 = decision.stage2
    s3 = decision.stage3

    # Top-level clinical action banner
    if s1.immediate_2ww_escalation:
        badge = "URGENT 2WW ESCALATION (IMMEDIATE)"
    elif s3.abstention_required:
        badge = "CLINICIAN REVIEW REQUIRED (SAFE ABSTENTION)"
    else:
        badge = f"AUTOMATED TRIAGE: {decision.predicted_label.upper()}"

    summary_md = (
        f"### {badge}\n\n"
        f"**Recommended Pathway:** {decision.clinical_action}  \n"
        f"**Total Resource Cost:** £{decision.total_cost_gbp:.2f} | "
        f"**Fitzpatrick Slice:** `{decision.fitzpatrick_subgroup}` (FST {case.fitzpatrick_type.name}) | "
        f"**ABCDE Score:** `{case.abcde_score}/5`"
    )

    stage1_md = (
        f"#### Stage 1 — History Gate & EVOI Modality Acquisition\n"
        f"- **Red-Flag Risk:** `{s1.red_flag_risk:.3f}` (2WW Gate Threshold: `0.70`)\n"
        f"- **Immediate 2WW Bypass:** `{'Yes' if s1.immediate_2ww_escalation else 'No'}`\n"
        f"- **Selected Modality:** `{s1.selected_modality.value}`\n"
        f"- **Net EVOI (Smartphone Macro):** `£{s1.evoi_macro_gbp:.2f}`\n"
        f"- **Net EVOI (Polarized Dermoscopy):** `£{s1.evoi_dermoscopy_gbp:.2f}`\n"
        f"- **Rationale:** {s1.rationale}"
    )

    stage2_md = (
        f"#### Stage 2 — Resource-Aware Tiered Vision Routing\n"
        f"- **Executed Model Tier:** `{s2.model_tier.value}`\n"
        f"- **Edge Posterior Entropy:** `{s2.edge_entropy:.3f}` (Escalation Threshold: `0.55`)\n"
        f"- **Escalated to ConvNeXt-Tiny:** `{'Yes' if s2.escalated_to_heavy else 'No'}`\n"
        f"- **Measured Inference Latency:** `{s2.latency_ms:.2f} ms`\n"
        f"- **Active Parameters:** `{s2.active_params:,}` (`{s2.estimated_mflops:.1f} MFLOPs`)\n"
        f"- **Compute Saved vs Always-Heavy:** `{s2.compute_saved_pct:.1f}%`"
    )

    set_str = "{" + ", ".join(s3.prediction_set) + "}"
    stage3_md = (
        f"#### Stage 3 — Split-Conformal Prediction & Safe Abstention\n"
        f"- **Conformal Prediction Set ({s3.target_coverage:.0%} Coverage):** `{set_str}` (size = `{s3.set_size}`)\n"
        f"- **Calibrated Quantile (q̂):** `{s3.q_hat:.4f}` (α = `{s3.alpha:.2f}`)\n"
        f"- **Safe Abstention Triggered:** `{'YES — Clinician Review Required' if s3.abstention_required else 'No'}`\n"
        f"- **Explanation:** {s3.abstention_reason}"
    )

    return summary_md, stage1_md, stage2_md, stage3_md, decision.final_probs, rgb_img


def run_policy_simulation(
    red_flag_threshold: float,
    entropy_threshold: float,
    target_coverage: float,
    macro_cost: float,
    derm_cost: float,
) -> Tuple[str, pd.DataFrame]:
    engine = get_engine()
    cc = ModalityCostConfig(
        smartphone_macro_cost_gbp=float(macro_cost),
        polarized_dermoscopy_cost_gbp=float(derm_cost),
    )
    alpha = round(1.0 - float(target_coverage), 4)
    # Use deterministic 100-case test slice for snappy interactive simulation
    test_slice = engine.cohort.test[:100]
    results = [
        engine.evaluate_policy(
            name,
            records=test_slice,
            red_flag_threshold=float(red_flag_threshold),
            entropy_threshold=float(entropy_threshold),
            alpha=alpha,
            cost_config=cc,
        )
        for name in (
            "History-Only",
            "Static-Edge-Model",
            "Always-Heavy-Model",
            "DermCase-Adaptive-Policy",
        )
    ]

    rows = []
    for r in results:
        rows.append(
            {
                "Policy": r.policy_name,
                "High-Risk AUROC": r.metrics["high_risk_auroc"],
                "Sens @ 90% Spec": r.metrics["sens_at_90_spec"],
                "ECE": r.metrics["ece"],
                "Mean Cost (£)": r.mean_cost_gbp,
                "Latency (ms)": r.mean_latency_ms,
                "Heavy Escalation (%)": round(r.heavy_escalation_rate * 100.0, 1),
                "Compute Saved (%)": r.compute_saved_pct,
                "Conformal Coverage": r.conformal_coverage,
                "Abstention (%)": round(r.abstention_rate * 100.0, 1),
            }
        )
    df = pd.DataFrame(rows)

    heavy = next(r for r in results if r.policy_name == "Always-Heavy-Model")
    adapt = next(r for r in results if r.policy_name == "DermCase-Adaptive-Policy")
    cost_saving_pct = (
        100.0 * (heavy.mean_cost_gbp - adapt.mean_cost_gbp) / max(1e-6, heavy.mean_cost_gbp)
    )
    callout = (
        f"### Simulation Summary (n={len(test_slice)} held-out test cases)\n"
        f"- **Cost Reduction vs Always-Heavy:** `{cost_saving_pct:.1f}%` "
        f"(£{adapt.mean_cost_gbp:.2f} vs £{heavy.mean_cost_gbp:.2f} per case)\n"
        f"- **Compute Saved (FLOPs):** `{adapt.compute_saved_pct:.1f}%` | "
        f"**Heavy-Model Escalation:** `{adapt.heavy_escalation_rate * 100:.1f}%` | "
        f"**Immediate 2WW Bypass:** `{adapt.immediate_2ww_rate * 100:.1f}%`\n"
        f"- **Clinical Safety:** High-Risk AUROC `{adapt.metrics['high_risk_auroc']:.3f}`, "
        f"Conformal Coverage `{adapt.conformal_coverage:.3f}` (target `{target_coverage:.2f}`)"
    )
    return callout, df


def _load_csv_or_empty(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame({"Status": [f"Run `python scripts/run_benchmark.py` to generate {path.name}."]})


def _asset_path_or_none(filename: str) -> Optional[str]:
    p = ASSETS_DIR / filename
    return str(p) if p.exists() else None


def build_app() -> gr.Blocks:
    with gr.Blocks(title="DermCase-AI — Resource-Aware Dermatology Triage") as demo:
        gr.Markdown(
            f"# DermCase-AI: Resource-Aware Sequential Dermatology Triage & Modality Acquisition\n"
            f"**Author:** {AUTHOR}\n\n"
            f"> **MANDATORY DISCLAIMER:** {DISCLAIMER}"
        )

        with gr.Tabs():
            # ---------------- TAB 1: Interactive Clinical Triage ----------------
            with gr.Tab("1. Interactive Clinical Triage"):
                gr.Markdown(
                    "Enter structured NHS primary care clinical metadata or select a "
                    "clinical vignette preset to trace Stage 1 (History Gate & EVOI), "
                    "Stage 2 (MobileNetV3-Small -> ConvNeXt-Tiny routing), and Stage 3 "
                    "(Split-Conformal Prediction & Safe Abstention)."
                )
                with gr.Row():
                    btn_urgent = gr.Button("Preset 1: Urgent Bleeding Nodular Scalp Lesion", variant="stop")
                    btn_benign = gr.Button("Preset 2: Low-Risk Stable Trunk Naevus", variant="secondary")
                    btn_acral = gr.Button("Preset 3: Ambiguous Acral Lesion (Fitzpatrick V)", variant="primary")

                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Row():
                            age_in = gr.Slider(18, 98, value=56, step=1, label="Patient Age (years)")
                            site_in = gr.Dropdown(
                                choices=SITE_CHOICES,
                                value=AnatomicalSite.ACRAL.value,
                                label="Anatomical Site",
                            )
                        with gr.Row():
                            fst_in = gr.Dropdown(
                                choices=FST_CHOICES,
                                value=5,
                                label="Fitzpatrick Phototype (I–VI)",
                            )
                            diam_in = gr.Slider(1.0, 35.0, value=7.0, step=0.5, label="Diameter (mm)")
                            dur_in = gr.Slider(0.5, 120.0, value=10.0, step=0.5, label="Duration (months)")

                        gr.Markdown("**ABCDE & Clinical Red-Flag Features**")
                        with gr.Row():
                            asym_in = gr.Checkbox(value=True, label="Asymmetry (A)")
                            border_in = gr.Checkbox(value=True, label="Border Irregularity (B)")
                            color_in = gr.Checkbox(value=False, label="Color Variegation (C)")
                            evol_in = gr.Checkbox(value=False, label="Evolving (E)")
                        with gr.Row():
                            bleed_in = gr.Checkbox(value=False, label="Spontaneous Bleeding / Ulceration")
                            nodular_in = gr.Checkbox(value=False, label="Nodular / Firm / Growing")
                            immuno_in = gr.Checkbox(value=False, label="Immunosuppressed")
                            hx_in = gr.Checkbox(value=False, label="Personal / Family Skin Cancer History")

                        cov_in = gr.Slider(
                            0.80,
                            0.98,
                            value=0.90,
                            step=0.01,
                            label="Conformal Target Coverage (1 - α)",
                        )
                        run_btn = gr.Button("Run 3-Stage Sequential Triage", variant="primary")

                    with gr.Column(scale=7):
                        summary_out = gr.Markdown("### Click 'Run 3-Stage Sequential Triage' to evaluate case.")
                        with gr.Row():
                            probs_out = gr.Label(num_top_classes=3, label="Calibrated Posterior Probabilities")
                            img_out = gr.Image(
                                label="Acquired Synthetic Modality Image (None if Direct 2WW)",
                                type="numpy",
                                height=220,
                            )
                        stage1_out = gr.Markdown()
                        stage2_out = gr.Markdown()
                        stage3_out = gr.Markdown()

                all_inputs = [
                    age_in,
                    site_in,
                    fst_in,
                    diam_in,
                    dur_in,
                    asym_in,
                    border_in,
                    color_in,
                    evol_in,
                    bleed_in,
                    immuno_in,
                    hx_in,
                    nodular_in,
                    cov_in,
                ]
                all_outputs = [
                    summary_out,
                    stage1_out,
                    stage2_out,
                    stage3_out,
                    probs_out,
                    img_out,
                ]

                btn_urgent.click(load_preset_urgent, outputs=all_inputs).then(
                    run_interactive_triage, inputs=all_inputs, outputs=all_outputs
                )
                btn_benign.click(load_preset_low_risk, outputs=all_inputs).then(
                    run_interactive_triage, inputs=all_inputs, outputs=all_outputs
                )
                btn_acral.click(load_preset_acral_fst5, outputs=all_inputs).then(
                    run_interactive_triage, inputs=all_inputs, outputs=all_outputs
                )
                run_btn.click(run_interactive_triage, inputs=all_inputs, outputs=all_outputs)

            # ---------------- TAB 2: Policy & Cost Simulator ----------------
            with gr.Tab("2. Policy & Cost Simulator"):
                gr.Markdown(
                    "Adjust Stage 1 red-flag threshold, Stage 2 entropy escalation threshold, "
                    "conformal target coverage, and NHS modality acquisition costs to explore "
                    "the cost-sensitivity-latency Pareto frontier."
                )
                with gr.Row():
                    sim_rf = gr.Slider(0.50, 0.90, value=0.70, step=0.05, label="Red-Flag 2WW Gate Threshold")
                    sim_ent = gr.Slider(0.25, 0.85, value=0.55, step=0.05, label="Vision Entropy Escalation Threshold")
                    sim_cov = gr.Slider(0.80, 0.98, value=0.90, step=0.02, label="Conformal Coverage (1 - α)")
                with gr.Row():
                    sim_macro = gr.Slider(4.0, 30.0, value=12.0, step=1.0, label="Smartphone Macro Cost (£)")
                    sim_derm = gr.Slider(20.0, 90.0, value=45.0, step=5.0, label="Polarized Dermoscopy Cost (£)")
                sim_btn = gr.Button("Run Policy & Cost Simulation", variant="primary")
                sim_callout = gr.Markdown("Adjust parameters and click **Run Policy & Cost Simulation**.")
                sim_table = gr.Dataframe(label="4-Policy Cohort Comparison", interactive=False)
                gr.Image(
                    value=_asset_path_or_none("pareto_cost_sensitivity.png"),
                    label="Benchmark Cost vs Sensitivity & AUROC Pareto Frontier",
                    interactive=False,
                )

                sim_btn.click(
                    run_policy_simulation,
                    inputs=[sim_rf, sim_ent, sim_cov, sim_macro, sim_derm],
                    outputs=[sim_callout, sim_table],
                )

            # ---------------- TAB 3: Calibration & Fairness Audit ----------------
            with gr.Tab("3. Calibration & Fairness Audit"):
                gr.Markdown(
                    "Publication-grade clinical evaluation on the held-out synthetic benchmark "
                    "cohort (`seed=42`), including AUROC, AUPRC, Sensitivity at 90%/95% Specificity, "
                    "ECE, Brier score, and **Fitzpatrick Skin Type subgroup parity (FST I–III vs FST IV–VI)**."
                )
                gr.Dataframe(
                    value=_load_csv_or_empty(RESULTS_DIR / "benchmark_summary.csv"),
                    label="Held-Out Benchmark Summary (4 Policies)",
                    interactive=False,
                )
                gr.Dataframe(
                    value=_load_csv_or_empty(RESULTS_DIR / "fairness_audit.csv"),
                    label="Fitzpatrick Subgroup Fairness Audit (FST I-III vs FST IV-VI)",
                    interactive=False,
                )
                with gr.Row():
                    gr.Image(
                        value=_asset_path_or_none("calibration_reliability.png"),
                        label="Multi-Policy Calibration Reliability Diagram",
                        interactive=False,
                    )
                    gr.Image(
                        value=_asset_path_or_none("fitzpatrick_subgroup_audit.png"),
                        label="Fitzpatrick Subgroup Fairness Audit (FST I-III vs FST IV-VI)",
                        interactive=False,
                    )

        gr.Markdown(f"---\n*{DISCLAIMER}*  \n*Author: {AUTHOR}*")
    return demo


if __name__ == "__main__":
    print(DISCLAIMER)
    app = build_app()
    is_hf_space = bool(os.environ.get("SPACE_ID"))
    server_name = os.environ.get(
        "GRADIO_SERVER_NAME", "0.0.0.0" if is_hf_space else "127.0.0.1"
    )
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    app.launch(server_name=server_name, server_port=server_port, show_error=True)
