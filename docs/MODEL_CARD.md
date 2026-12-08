# Clinical AI Model Card — DermCase-AI (`v0.1.0`)

**Author:** Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology], MSc Cosmetic Medicine, PGDip AI in Health Care)  
**Repository:** https://github.com/KH3aled/DermCase-AI  
**Reporting Alignment:** Mitchell et al. (2019) Model Cards; TRIPOD+AI & DECIDE-AI principles for transparent research prototyping.

> Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

---

## 1. Model Details & Intended Use

- **Task:** Three-tier sequential dermatology triage (`Benign`, `Atypical`, `High-Risk`) with resource-aware diagnostic modality selection (`None / Immediate 2WW`, `Smartphone Macro Photo`, `Polarized Dermoscopy`) and split-conformal safe abstention.
- **Intended Use:** Academic research, clinical AI methodological prototyping, health-economic triage simulation (NHS primary care / 2-Week-Wait teledermatology pathways), and reproducible teaching of uncertainty quantification and skin-tone fairness auditing.
- **Out-of-Scope / Prohibited Uses:** Clinical diagnosis, patient management, autonomous screening, or deployment as Software as a Medical Device (SaMD). Not UKCA/CE-marked or FDA-cleared.

---

## 2. Three-Stage Architecture & Compute Footprint

| Stage | Component | Implementation | Footprint / Operating Point |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Clinical Prior, Red-Flag Gate & EVOI | Temperature-scaled `LogisticRegression` on structured clinical metadata + Bayes expected-loss EVOI | 0 vision params; 0.25 ms; immediate 2WW bypass at red-flag risk `>= 0.70` |
| **Stage 2a** | Edge Vision Tier | `timm` `mobilenetv3_small_100` + calibrated morphological/prior fusion head | **1,517,856** params (~19.4 MFLOPs @ 128×128); ~11.1 ms CPU |
| **Stage 2b** | Heavy Vision Escalation Tier | `timm` `convnext_tiny` + calibrated interaction/prior MLP head (triggered if normalized edge entropy `> 0.55`) | **27,820,128** params (~1,460.0 MFLOPs @ 128×128); ~33.8 ms CPU |
| **Stage 3** | Safe Abstention | Split-conformal Least Ambiguous Classifier (LAC) calibrated on held-out calibration split (`n=180`) | Target coverage `1 - α = 0.90`; triggers `"Clinician Review Required"` if `|C(x)| != 1` |

---

## 3. Data & Synthetic-to-Real Validity Gap

- **Benchmark Cohort (`seed=42`, `n=900` total; `450` train / `180` calibration / `270` test):** Clinically grounded synthetic NHS primary care referral cohort spanning Fitzpatrick phototypes I–VI (~60% FST I–III, ~40% FST IV–VI), realistic ABCDE/red-flag overlap (e.g., irritated benign mimics and subtle early high-risk presentations), acral/nail enrichment in FST IV–VI, and deterministic paired RGB images modeling macro glare vs cross-polarized dermoscopy contrast recovery.
- **Critical Limitation:** Because the offline benchmark uses synthetic clinical metadata and synthetic RGB lesion images with offline `pretrained=False` backbones for strict zero-network reproducibility, **absolute AUROC/sensitivity values reflect the synthetic data-generating process and must not be extrapolated to clinical performance on real patients**.

---

## 4. Quantitative Evaluation (`n=270` Held-Out Test Split)

### Overall 4-Policy Comparison

| Policy | High-Risk AUROC | High-Risk AUPRC | Macro AUROC | Sens @ 90% Spec | Sens @ 95% Spec | ECE | Brier | Mean Cost (£) | Latency (ms) | Compute Saved | Coverage | Abstention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| History-Only | 0.9574 | 0.8441 | 0.8539 | 0.8600 | 0.7000 | 0.0562 | 0.3816 | £5.00 | 0.25 | 100.0% | 94.8% | 66.7% |
| Static-Edge-Model | 0.9823 | 0.9185 | 0.9086 | 1.0000 | 0.9200 | 0.0522 | 0.2969 | £17.50 | 11.05 | 98.7% | 93.3% | 44.8% |
| Always-Heavy-Model | 0.9925 | 0.9675 | 0.9677 | 1.0000 | 0.9800 | 0.0265 | 0.1558 | £54.50 | 33.81 | 0.0% | 92.6% | 4.1% |
| **DermCase-Adaptive** | **0.9826** | **0.8931** | **0.9469** | **0.9800** | **0.9400** | **0.0484** | **0.2037** | **£33.42** | **18.89** | **73.6%** | **91.1%** | **13.7%** |

### Fitzpatrick Subgroup Fairness Audit (`DermCase-Adaptive-Policy`)

| Subgroup | N | High-Risk AUROC | High-Risk AUPRC | Sens @ 90% Spec | ECE | Brier Score | Conformal Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FST I–III** | 147 | 0.9761 | 0.8580 | 0.9697 | 0.0485 | 0.2175 | 90.48% |
| **FST IV–VI** | 123 | 0.9922 | 0.9610 | 1.0000 | 0.0984 | 0.1873 | 91.87% |

---

## 5. Known Failure Modes & Methodological Caveats

1. **Calibration Drift in Darker Phototypes:** While discrimination (`AUROC 0.9922`) and coverage (`91.87%`) remain strong in FST IV–VI, ECE is higher in FST IV–VI (`0.0984`) than FST I–III (`0.0485`), highlighting the need for subgroup-aware post-hoc recalibration (e.g., per-phototype temperature scaling).
2. **Marginal vs Subgroup-Conditional Conformal Guarantees:** Standard split-conformal prediction guarantees marginal coverage $\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$ under exchangeability, not conditional coverage within every phototype or anatomical site. Future work should adopt **Mondrian conformal prediction** stratified by Fitzpatrick group and site.
3. **Distribution Shift & Acquisition Artifacts:** Real teledermatology images exhibit hair occlusion, pen markings, ruler artifacts, lighting white-balance shifts, and out-of-distribution inflammatory dermatoses not represented in a 3-class pigmented-lesion taxonomy.

---

## 6. External Validation Roadmap

To transition this methodology toward a peer-reviewed clinical AI publication:
1. **Multimodal Real-World Datasets:** Benchmark Stage 1–3 on **PAD-UFES-20** (clinical metadata + smartphone images), **ISIC 2024 / SLICE-3D** (3D-TBP tiles + metadata), **Fitzpatrick17k**, and **Diverse Dermatology Images (DDI)** (biopsy-proven dark-skin external validation).
2. **Learned Acquisition Policies:** Replace hand-specified EVOI yield factors with offline contextual bandits or active feature acquisition trained under empirical NHS 2WW pathway tariffs.
3. **Prospective Silent-Mode Evaluation:** Evaluate shadow-mode clinician agreement, deferral burden, and health-economic QALY/cost-per-melanoma-detected prior to any regulated clinical investigation.
