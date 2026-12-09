# DermCase-AI: Resource-Aware Sequential Dermatology Triage & Modality Acquisition

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Try%20in%20Browser-0f766e?style=for-the-badge&logo=googlechrome&logoColor=white)](https://kh3aled.github.io/DermCase-AI/)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face-Space-ffd21e?style=for-the-badge)](https://huggingface.co/spaces/KH3al3d3/DermCase-AI)

[![CI](https://github.com/KH3aled/DermCase-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/KH3aled/DermCase-AI/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch + timm](https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gradio 5](https://img.shields.io/badge/UI-Gradio%205-F97316)](https://www.gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669.svg)](LICENSE)
[![Seed 42](https://img.shields.io/badge/Reproducible-seed%3D42-0284c7)](scripts/run_benchmark.py)

**Live Interactive Demo (No Install Required):** https://kh3aled.github.io/DermCase-AI/  
**Hugging Face Space Mirror:** https://huggingface.co/spaces/KH3al3d3/DermCase-AI  
**Author:** Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology], MSc Cosmetic Medicine, PGDip AI in Health Care)  
**Clinical Governance & Limitations:** See the full [Clinical AI Model Card](docs/MODEL_CARD.md) (TRIPOD+AI / DECIDE-AI aligned).

> Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

---

## Clinical Rationale

Most dermatology AI prototypes assume a high-resolution polarized dermoscopic image is always available upfront and execute a single heavy neural network on every presentation. In real NHS primary care and teledermatology pathways, clinicians make **sequential decisions under strict resource, time, and imaging constraints**:

1. **Red-Flag Safety First:** A bleeding, nodular, rapidly growing lesion on an older or immunosuppressed patient should escalate immediately to an **Urgent 2-Week-Wait (2WW)** pathway rather than waiting for specialist dermoscopy clinics.
2. **Value-of-Information Modality Selection:** Routine benign trunk naevi do not require expensive polarized dermoscopy (£45) when low-cost smartphone macro imaging (£12) suffices, whereas ambiguous **acral or Fitzpatrick IV–VI** lesions benefit substantially from cross-polarized dermoscopy to resolve sub-surface pigment structures.
3. **Compute-Aware Tiered Vision Routing:** Edge hardware (`mobilenetv3_small_100`) can triage low-entropy presentations in ~11 ms, escalating only genuinely uncertain cases (normalized posterior entropy > `0.55`) to a higher-capacity backbone (`convnext_tiny`).
4. **Conformal Safe Abstention:** Instead of overconfident single-label guesses on borderline lesions, **split-conformal prediction** at target coverage $1 - \alpha = 0.90$ produces explicit set-valued outputs (e.g., `{"Atypical", "High-Risk"}`) and triggers **"Clinician Review Required"**.

---

## System Architecture

```text
                    +---------------------------------------------------+
                    |  Structured NHS Primary Care Clinical Metadata    |
                    |  (Age, Site, FST I-VI, ABCDE, Bleeding, Immuno)   |
                    +-------------------------+-------------------------+
                                              |
                                              v
                    +---------------------------------------------------+
                    |  STAGE 1: History Gate & EVOI Modality Selector   |
                    |  Calibrated Prior P(y | H) + Red-Flag Risk Score  |
                    +------------+-------------------------+------------+
                                 |                         |
                  Red-Flag >= 0.70                  Red-Flag < 0.70
                                 |                         |
                                 v                         v
              +-----------------------------+   +-----------------------+
              | Immediate Urgent 2WW Bypass |   | EVOI Modality Choice: |
              | (Zero Imaging Delay, £5.00) |   | Macro (£12) vs        |
              +--------------+--------------+   | Polarized Derm (£45)  |
                             |                  +-----------+-----------+
                             |                              |
                             |                              v
                             |          +---------------------------------------+
                             |          | STAGE 2: Tiered Vision Router (timm)  |
                             |          |   Edge: mobilenetv3_small_100 (1.52M) |
                             |          |   Entropy > 0.55?                     |
                             |          |     No  -> Return Edge Posterior      |
                             |          |     Yes -> convnext_tiny (27.82M)     |
                             |          +-------------------+-------------------+
                             |                              |
                             +--------------+---------------+
                                            |
                                            v
                    +---------------------------------------------------+
                    |  STAGE 3: Split-Conformal Prediction (1-α = 0.90) |
                    |  Singleton Set  -> Automated Pathway Routing      |
                    |  Multi-Class Set -> "Clinician Review Required"   |
                    +---------------------------------------------------+
```

---

## Benchmark Results (Held-Out Synthetic Cohort, `seed=42`, `n=270`)

Evaluated across 4 policies using `mobilenetv3_small_100` (**1,517,856** parameters, ~19.4 MFLOPs @ 128×128) and `convnext_tiny` (**27,820,128** parameters, ~1,460.0 MFLOPs @ 128×128):

| Policy | High-Risk AUROC | High-Risk AUPRC | Macro AUROC | Sens @ 90% Spec | Sens @ 95% Spec | ECE | Brier Score | Mean Cost (£) | Mean Latency (ms) | Heavy Escalation | Compute Saved | Conformal Coverage | Avg Set Size | Abstention Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **History-Only** | 0.9574 | 0.8441 | 0.8539 | 0.8600 | 0.7000 | 0.0562 | 0.3816 | £5.00 | 0.25 | 0.0% | 100.0% | 94.8% | 1.759 | 66.7% |
| **Static-Edge-Model** | 0.9823 | 0.9185 | 0.9086 | 1.0000 | 0.9200 | 0.0522 | 0.2969 | £17.50 | 11.05 | 0.0% | 98.7% | 93.3% | 1.456 | 44.8% |
| **Always-Heavy-Model** | 0.9925 | 0.9675 | 0.9677 | 1.0000 | 0.9800 | 0.0265 | 0.1558 | £54.50 | 33.81 | 100.0% | 0.0% | 92.6% | 1.041 | 4.1% |
| **DermCase-Adaptive-Policy** | **0.9826** | **0.8931** | **0.9469** | **0.9800** | **0.9400** | **0.0484** | **0.2037** | **£33.42** | **18.89** | **25.6%** | **73.6%** | **91.1%** | **1.137** | **13.7%** |

- **Resource Efficiency:** `DermCase-Adaptive-Policy` cuts total pathway cost by **38.7%** (£33.42 vs £54.50), reduces mean vision latency by **44.1%** (18.89 ms vs 33.81 ms), saves **73.6%** of heavy vision FLOPs, escalates only **25.6%** of cases to `convnext_tiny`, and bypasses imaging entirely on **8.9%** of red-flag 2WW cases.
- **Safe Abstention:** Achieves **91.1%** empirical marginal coverage (meeting the 90% target) with a tight average set size of **1.137**, deferring only the **13.7%** most ambiguous cases for clinician review.

### Fitzpatrick Skin Type Fairness Audit (`DermCase-Adaptive-Policy`)

| Subgroup | N | High-Risk AUROC | High-Risk AUPRC | Sens @ 90% Spec | ECE | Brier Score | Conformal Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FST I–III** | 147 | 0.9761 | 0.8580 | 0.9697 | 0.0485 | 0.2175 | 90.48% |
| **FST IV–VI** | 123 | 0.9922 | 0.9610 | 1.0000 | 0.0984 | 0.1873 | 91.87% |

---

## Benchmark Figures

### 1. Cost-Efficiency vs Clinical Performance Pareto Frontier
![Pareto Cost vs Sensitivity](docs/assets/pareto_cost_sensitivity.png)

### 2. Multi-Policy Calibration Reliability Diagram
![Calibration Reliability Diagram](docs/assets/calibration_reliability.png)

### 3. Fitzpatrick Skin Type Subgroup Fairness Audit (FST I–III vs FST IV–VI)
![Fitzpatrick Subgroup Fairness Audit](docs/assets/fitzpatrick_subgroup_audit.png)

---

## Interactive Gradio 5 Dashboard Verification

Verified live across all 3 clinical triage scenarios and all 3 dashboard tabs:

### Case 1: Urgent Bleeding Nodular Scalp Lesion (Immediate 2WW Bypass — £5.00, 0.25 ms)
Red-flag risk `0.995` (>= `0.70`) triggers immediate Urgent 2-Week-Wait escalation without imaging delay (`History-Only Prior`, 100% compute saved, conformal set `{"High-Risk"}`).
![Case 1: Urgent Bleeding Nodular Scalp Lesion](docs/assets/ui_case1_urgent_scalp.png)

### Case 2: Low-Risk Stable Trunk Naevus (Smartphone Macro + Edge MobileNetV3 — £17.50)
Selects low-cost `Smartphone Macro Photo` and routes via edge `mobilenetv3_small_100` (entropy `0.064 < 0.55`, 98.7% compute saved, singleton conformal set `{"Benign"}`).
![Case 2: Low-Risk Stable Trunk Naevus](docs/assets/ui_case2_low_risk_trunk.png)

### Case 3: Ambiguous Acral Lesion in Fitzpatrick V Skin (Polarized Dermoscopy + ConvNeXt-Tiny + Safe Abstention)
EVOI selects `Polarized Dermoscopy` (£20.58 vs Macro £8.66), Stage 2 escalates high-entropy (`0.614 > 0.55`) image to `convnext_tiny`, and Stage 3 outputs set `{"Benign", "Atypical"}` triggering **Clinician Review Required**.
![Case 3: Ambiguous Acral Lesion in Fitzpatrick V](docs/assets/ui_case3_acral_fst5.png)

### Tab 2: Live Policy & Cost Simulator
![Tab 2: Policy and Cost Simulator](docs/assets/ui_tab2_policy_simulator.png)

### Tab 3: Calibration & Fairness Audit
![Tab 3: Calibration and Fairness Audit](docs/assets/ui_tab3_calibration_fairness.png)

---

## Repository Structure

```text
DermCase-AI/
├── README.md
├── LICENSE                             # MIT License
├── CITATION.cff                        # GitHub native academic citation metadata
├── requirements.txt
├── pyproject.toml
├── app.py                              # Gradio 5 interactive 3-tab dashboard (local & HF Spaces ready)
├── .github/workflows/
│   └── ci.yml                          # GitHub Actions pytest CI (Python 3.11 & 3.12)
├── src/dermcase/
│   ├── __init__.py
│   ├── schemas.py                      # Pydantic v2 schemas, modality costs & governance constants
│   ├── synthetic_cohort.py             # Seed-42 clinically grounded cohort & RGB image generator
│   ├── acquisition_policy.py           # Stage 1: calibrated clinical prior, 2WW gate & EVOI selector
│   ├── tiered_vision.py                # Stage 2: MobileNetV3-Small -> ConvNeXt-Tiny entropy router
│   ├── conformal.py                    # Stage 3: Split-conformal LAC calibration & safe abstention
│   ├── metrics.py                      # AUROC, AUPRC, Sens@HighSpec, ECE, Brier & FST fairness
│   └── pipeline.py                     # End-to-end 3-stage engine & 4-policy evaluator
├── scripts/
│   └── run_benchmark.py                # Offline 4-policy benchmark & 300-DPI figure generator
├── results/
│   ├── benchmark_summary.csv
│   └── fairness_audit.csv
├── docs/
│   ├── MODEL_CARD.md                   # Clinical AI Model Card (governance, limitations & roadmap)
│   └── assets/
│       ├── pareto_cost_sensitivity.png
│       ├── calibration_reliability.png
│       ├── fitzpatrick_subgroup_audit.png
│       ├── ui_case1_urgent_scalp.png
│       ├── ui_case2_low_risk_trunk.png
│       ├── ui_case3_acral_fst5.png
│       ├── ui_tab2_policy_simulator.png
│       └── ui_tab3_calibration_fairness.png
└── tests/
    ├── test_policy.py
    ├── test_conformal.py
    ├── test_metrics.py
    └── test_governance.py              # Automated disclaimer, docs & reproducibility checks
```

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Run the full unit test suite
pytest -q

# 3. Reproduce the 4-policy benchmark and high-DPI figures (seed=42)
python scripts/run_benchmark.py

# 4. Launch the interactive Gradio 5 clinical dashboard
python app.py
```

---

## Research Roadmap (Towards External Clinical Validation)

While `DermCase-AI` currently benchmarks on a fully reproducible synthetic NHS referral cohort (`seed=42`) to enable deterministic offline verification, the modular pipeline is structured for direct extension to peer-reviewed clinical AI studies:

1. **Multimodal External Validation:** Evaluate Stage 1–3 on public multimodal cohorts — **PAD-UFES-20** (smartphone macro + clinical metadata), **ISIC 2024 / SLICE-3D**, **Fitzpatrick17k**, and **Diverse Dermatology Images (DDI)** (biopsy-proven dark-skin external validation).
2. **Mondrian (Subgroup-Conditional) Conformal Prediction:** Upgrade marginal split-conformal sets to Fitzpatrick-stratified Mondrian conformal calibration to guarantee exact finite-sample coverage *within* every phototype slice, paired with per-subgroup temperature recalibration.
3. **Learned Sequential Acquisition:** Replace analytical EVOI modality yield parameters with offline contextual bandits / RL acquisition policies trained under real NHS 2WW pathway tariffs and biopsy capacity constraints.

---

## Citation

If you use `DermCase-AI` in your research or teaching, please cite it using the **Cite this repository** button on GitHub, the Zenodo DOI below, or the BibTeX entry:

**DOI:** [10.5281/zenodo.24998167](https://doi.org/10.5281/zenodo.24998167)

```bibtex
@software{alazab2026dermcase,
  author       = {Alazab, Khaled Isa'f Abdalla},
  title        = {{DermCase-AI: Resource-Aware Sequential Dermatology Triage \& Modality Acquisition}},
  year         = {2026},
  version      = {0.1.0},
  doi          = {10.5281/zenodo.24998167},
  url          = {https://github.com/KH3aled/DermCase-AI},
  license      = {MIT}
}
```

---

## Disclaimer

> Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.
