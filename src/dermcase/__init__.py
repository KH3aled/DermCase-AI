"""DermCase-AI: Resource-Aware Sequential Dermatology Triage & Modality Acquisition.

Author: Dr Khaled Isa'f Abdalla Alazab (MBChB, MRes Experimental Medicine [Dermatology],
MSc Cosmetic Medicine, PGDip AI in Health Care)

Research prototype using synthetic/public benchmark data only. Not a medical device
and not validated for clinical diagnosis.
"""

from dermcase.schemas import (
    AUTHOR,
    DISCLAIMER,
    AnatomicalSite,
    ClinicalCaseInput,
    ConformalPredictionResult,
    FitzpatrickType,
    ImagingModality,
    ModalityCostConfig,
    ModelTier,
    Stage1Decision,
    Stage2VisionOutput,
    TriageClass,
    TriageDecision,
)

__all__ = [
    "AUTHOR",
    "DISCLAIMER",
    "AnatomicalSite",
    "ClinicalCaseInput",
    "ConformalPredictionResult",
    "FitzpatrickType",
    "ImagingModality",
    "ModalityCostConfig",
    "ModelTier",
    "Stage1Decision",
    "Stage2VisionOutput",
    "TriageClass",
    "TriageDecision",
]

__version__ = "0.1.0"
