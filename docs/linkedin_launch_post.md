# Final LinkedIn Launch Post — DermCase AI — Educational Dermatology Case Prototype, v0.1.0

## Attachments (Upload as Carousel in This Exact Order)
1. `docs/assets/pareto_cost_sensitivity.png`
2. `docs/assets/ui_case3_acral_fst5.png`
3. `docs/assets/fitzpatrick_subgroup_audit.png`

---

## Copy-Paste Post Text

Live Interactive Demo (No Install): https://kh3aled.github.io/DermCase-AI/
Hugging Face Space: https://huggingface.co/spaces/KH3al3d3/DermCase-AI
GitHub Repository & Clinical AI Model Card: https://github.com/KH3aled/DermCase-AI
Citable Zenodo DOI: https://doi.org/10.5281/zenodo.24998167 (10.5281/zenodo.24998167)

Why most dermatology AI demos fail NHS primary care reality — and how I built a resource-aware educational research prototype (DermCase AI — Educational Dermatology Case Prototype, v0.1.0).

Most dermatology AI prototypes assume a high-resolution polarized dermoscopic image is always available upfront and run a single heavy neural network on every lesion.

In real primary care and teledermatology, clinicians make sequential decisions under strict time, cost, and equipment constraints:
- A bleeding, nodular, rapidly growing scalp lesion should not wait for specialist imaging — it needs immediate Urgent 2-Week-Wait (2WW) escalation.
- A stable low-risk trunk naevus should not consume a £45 polarized dermoscopy slot when a smartphone macro photo + lightweight edge model suffices.
- An ambiguous acral lesion in Fitzpatrick V skin needs cross-polarized dermoscopy, higher-capacity vision inference, and honest uncertainty quantification rather than an overconfident single-label guess.

I built DermCase-AI (v0.1.0), an open-source, CI-tested, reproducible (seed=42) 3-stage clinical AI research prototype:
1. Stage 1 (History Gate & EVOI): Calibrated clinical prior + Red-Flag 2WW bypass (>= 0.70) + decision-theoretic Expected Value of Information (EVOI) selecting between Smartphone Macro and Polarized Dermoscopy.
2. Stage 2 (Tiered Vision Routing): Entropy-gated routing from mobilenetv3_small_100 (1.52M params) -> convnext_tiny (27.82M params) via timm.
3. Stage 3 (Conformal Safe Abstention): Split-conformal prediction sets (1 - α = 0.90) that flag borderline lesions (e.g., {"Benign", "Atypical"}) for "Clinician Review Required".

Held-out synthetic benchmark highlights (seed=42, n=270):
- 38.7% lower pathway cost (£33.42 vs £54.50) and 44.1% lower vision latency (18.89 ms vs 33.81 ms) vs Always-Heavy Dermoscopy
- 73.6% heavy-model FLOPs saved (only 25.6% escalated to convnext_tiny; 8.9% immediate 2WW bypass)
- 0.9826 High-Risk AUROC | 98.0% Sensitivity at 90% Specificity | 91.1% Empirical Conformal Coverage (13.7% safe abstention)
- Fitzpatrick Skin Type Fairness Audit: FST I–III (AUROC 0.9761, Coverage 90.5%) vs FST IV–VI (AUROC 0.9922, Coverage 91.9%), with full TRIPOD+AI / DECIDE-AI aligned Clinical AI Model Card.

Research prototype using synthetic/public benchmark data only. Not a medical device and not validated for clinical diagnosis.

I am actively exploring PhD studentships and clinical AI research collaborations at the intersection of dermatology, uncertainty quantification, and resource-aware medical ML — feel free to try the live browser demo and connect!

#ClinicalAI #Dermatology #Teledermatology #ConformalPrediction #MedicalAI #FairnessInAI #NHS #PhD #PyTorch #OpenScience
