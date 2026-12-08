"""Typed data schemas and governance constants for DermCase-AI."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

AUTHOR: str = (
    "Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology], "
    "MSc Cosmetic Medicine, PGDip AI in Health Care)"
)

DISCLAIMER: str = (
    "Research prototype using synthetic/public benchmark data only. "
    "Not a medical device and not validated for clinical diagnosis."
)

DEFAULT_SEED: int = 42


class TriageClass(str, Enum):
    """Three-tier dermatology triage taxonomy."""

    BENIGN = "Benign"
    ATYPICAL = "Atypical"
    HIGH_RISK = "High-Risk"

    @classmethod
    def ordered(cls) -> List["TriageClass"]:
        return [cls.BENIGN, cls.ATYPICAL, cls.HIGH_RISK]

    @property
    def index(self) -> int:
        return {
            TriageClass.BENIGN: 0,
            TriageClass.ATYPICAL: 1,
            TriageClass.HIGH_RISK: 2,
        }[self]


class ImagingModality(str, Enum):
    """Sequential diagnostic imaging acquisition actions."""

    NONE_DIRECT_2WW = "None (Immediate 2WW Escalation)"
    NONE_HISTORY_ONLY = "None (History-Only)"
    SMARTPHONE_MACRO = "Smartphone Macro Photo"
    POLARIZED_DERMOSCOPY = "Polarized Dermoscopy"


class ModelTier(str, Enum):
    """Compute tier selected during Stage 2 vision routing."""

    HISTORY_ONLY = "History-Only Prior"
    EDGE_MOBILENETV3 = "Edge (mobilenetv3_small_100)"
    HEAVY_CONVNEXT_TINY = "Heavy (convnext_tiny)"


class AnatomicalSite(str, Enum):
    """Clinically relevant anatomical lesion sites."""

    HEAD_NECK = "head_neck"
    SCALP = "scalp"
    TRUNK = "trunk"
    UPPER_LIMB = "upper_limb"
    LOWER_LIMB = "lower_limb"
    ACRAL = "acral"
    NAIL_UNIT = "nail_unit"


class FitzpatrickType(int, Enum):
    """Fitzpatrick Skin Phototype I-VI."""

    I = 1
    II = 2
    III = 3
    IV = 4
    V = 5
    VI = 6

    @property
    def subgroup(self) -> str:
        """Return governance fairness slice: FST I-III vs FST IV-VI."""
        return "FST I-III" if self.value <= 3 else "FST IV-VI"


class ModalityCostConfig(BaseModel):
    """Resource cost configuration (GBP equivalent & clinical time in minutes)."""

    history_cost_gbp: float = Field(default=5.0, ge=0.0)
    smartphone_macro_cost_gbp: float = Field(default=12.0, ge=0.0)
    polarized_dermoscopy_cost_gbp: float = Field(default=45.0, ge=0.0)
    edge_compute_cost_gbp: float = Field(default=0.5, ge=0.0)
    heavy_compute_cost_gbp: float = Field(default=4.0, ge=0.0)

    # Decision-theoretic utility penalties (GBP equivalent NHS pathway & clinical harm)
    false_negative_high_risk_cost: float = Field(default=1200.0, gt=0.0)
    false_negative_atypical_cost: float = Field(default=220.0, gt=0.0)
    false_positive_2ww_cost: float = Field(default=260.0, gt=0.0)

    def modality_cost(self, modality: ImagingModality) -> float:
        if modality in (
            ImagingModality.NONE_DIRECT_2WW,
            ImagingModality.NONE_HISTORY_ONLY,
        ):
            return 0.0
        if modality == ImagingModality.SMARTPHONE_MACRO:
            return self.smartphone_macro_cost_gbp
        return self.polarized_dermoscopy_cost_gbp

    def compute_cost(self, tier: ModelTier) -> float:
        if tier == ModelTier.HISTORY_ONLY:
            return 0.0
        if tier == ModelTier.EDGE_MOBILENETV3:
            return self.edge_compute_cost_gbp
        return self.edge_compute_cost_gbp + self.heavy_compute_cost_gbp


class ClinicalCaseInput(BaseModel):
    """Structured Stage 1 clinical presentation metadata."""

    case_id: str = Field(default="CASE-0001")
    age: int = Field(ge=18, le=100, default=52)
    anatomical_site: AnatomicalSite = Field(default=AnatomicalSite.TRUNK)
    fitzpatrick_type: FitzpatrickType = Field(default=FitzpatrickType.II)
    diameter_mm: float = Field(ge=1.0, le=60.0, default=6.0)
    asymmetry: bool = Field(default=False)
    border_irregularity: bool = Field(default=False)
    color_variegation: bool = Field(default=False)
    evolving: bool = Field(default=False)
    spontaneous_bleeding_or_ulceration: bool = Field(default=False)
    immunosuppressed: bool = Field(default=False)
    personal_or_family_history_skin_cancer: bool = Field(default=False)
    nodular_firm_growing: bool = Field(default=False)
    lesion_duration_months: float = Field(ge=0.25, le=240.0, default=12.0)

    @property
    def abcde_score(self) -> int:
        return (
            int(self.asymmetry)
            + int(self.border_irregularity)
            + int(self.color_variegation)
            + int(self.diameter_mm >= 6.0)
            + int(self.evolving)
        )


class Stage1Decision(BaseModel):
    """Output of Stage 1 History Gate and EVOI modality selector."""

    prior_probs: Dict[str, float]
    red_flag_risk: float = Field(ge=0.0, le=1.0)
    immediate_2ww_escalation: bool
    selected_modality: ImagingModality
    evoi_macro_gbp: float
    evoi_dermoscopy_gbp: float
    rationale: str


class Stage2VisionOutput(BaseModel):
    """Output of Stage 2 entropy-gated tiered vision routing."""

    model_tier: ModelTier
    posterior_probs: Dict[str, float]
    edge_entropy: float = Field(ge=0.0, le=1.0)
    escalated_to_heavy: bool
    latency_ms: float = Field(ge=0.0)
    active_params: int = Field(ge=0)
    estimated_mflops: float = Field(ge=0.0)
    compute_saved_pct: float = Field(ge=0.0, le=100.0)


class ConformalPredictionResult(BaseModel):
    """Output of Stage 3 split-conformal prediction and safe abstention."""

    alpha: float = Field(gt=0.0, lt=1.0)
    target_coverage: float = Field(gt=0.0, lt=1.0)
    q_hat: float
    prediction_set: List[str]
    set_size: int = Field(ge=0)
    abstention_required: bool
    abstention_reason: str


class TriageDecision(BaseModel):
    """Complete end-to-end sequential triage output for a clinical case."""

    case_id: str
    stage1: Stage1Decision
    stage2: Stage2VisionOutput
    stage3: ConformalPredictionResult
    final_probs: Dict[str, float]
    predicted_label: str
    clinical_action: str
    total_cost_gbp: float
    fitzpatrick_subgroup: str
    disclaimer: str = Field(default=DISCLAIMER)
