"""Clinically grounded synthetic dermatology cohort & multimodal image generator.

Generates deterministic (seed=42) NHS primary care teledermatology presentations
spanning Fitzpatrick Skin Types I-VI, anatomical sites, ABCDE morphology, and
paired synthetic Smartphone Macro vs Polarized Dermoscopy RGB images.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from dermcase.schemas import (
    DEFAULT_SEED,
    AnatomicalSite,
    ClinicalCaseInput,
    FitzpatrickType,
    ImagingModality,
    TriageClass,
)

# Skin tone RGB base values (0-1) approximating Fitzpatrick phototypes I-VI
FITZPATRICK_SKIN_RGB: Dict[int, Tuple[float, float, float]] = {
    1: (0.94, 0.84, 0.78),
    2: (0.89, 0.76, 0.67),
    3: (0.80, 0.65, 0.53),
    4: (0.65, 0.49, 0.37),
    5: (0.48, 0.33, 0.23),
    6: (0.31, 0.20, 0.14),
}

SITE_LIST: List[AnatomicalSite] = list(AnatomicalSite)


@dataclass
class SyntheticCaseRecord:
    """Single cohort sample pairing clinical metadata, latent pathology, and label."""

    case: ClinicalCaseInput
    label: int  # 0=Benign, 1=Atypical, 2=High-Risk
    latent_morphology: np.ndarray  # 6-dim latent visual pathology vector
    case_seed: int

    @property
    def label_enum(self) -> TriageClass:
        return TriageClass.ordered()[self.label]


@dataclass
class SyntheticCohort:
    """Split dataset for reproducible offline training, calibration, and benchmarking."""

    train: List[SyntheticCaseRecord]
    calibration: List[SyntheticCaseRecord]
    test: List[SyntheticCaseRecord]

    @property
    def all_records(self) -> List[SyntheticCaseRecord]:
        return self.train + self.calibration + self.test


def case_to_feature_vector(case: ClinicalCaseInput) -> np.ndarray:
    """Convert structured clinical metadata into a fixed-length numeric feature vector."""
    site_one_hot = [1.0 if case.anatomical_site == s else 0.0 for s in SITE_LIST]
    return np.array(
        [
            (case.age - 50.0) / 20.0,
            (case.fitzpatrick_type.value - 3.5) / 1.7,
            1.0 if case.fitzpatrick_type.value >= 4 else 0.0,
            np.log1p(case.diameter_mm) / 3.0,
            float(case.asymmetry),
            float(case.border_irregularity),
            float(case.color_variegation),
            float(case.evolving),
            float(case.spontaneous_bleeding_or_ulceration),
            float(case.immunosuppressed),
            float(case.personal_or_family_history_skin_cancer),
            float(case.nodular_firm_growing),
            np.log1p(case.lesion_duration_months) / 4.0,
            case.abcde_score / 5.0,
            *site_one_hot,
        ],
        dtype=np.float32,
    )


def estimate_latent_morphology_from_case(
    case: ClinicalCaseInput,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Infer a plausible latent visual morphology vector from clinical inputs.

    Dimensions:
      0: pigment_network_atypia (0..1)
      1: border_irregularity_score (0..1)
      2: color_variegation_score (0..1)
      3: hemorrhage_ulceration_score (0..1)
      4: atypical_vascular_score (0..1)
      5: architectural_asymmetry (0..1)
    """
    noise = (
        rng.normal(0.0, 0.06, size=6) if rng is not None else np.zeros(6, dtype=np.float64)
    )
    acral_boost = 0.12 if case.anatomical_site in (AnatomicalSite.ACRAL, AnatomicalSite.NAIL_UNIT) else 0.0
    base = np.array(
        [
            0.18 + 0.35 * float(case.evolving) + 0.25 * float(case.color_variegation) + acral_boost,
            0.15 + 0.50 * float(case.border_irregularity) + 0.15 * float(case.asymmetry),
            0.15 + 0.52 * float(case.color_variegation) + 0.15 * float(case.evolving),
            0.05 + 0.72 * float(case.spontaneous_bleeding_or_ulceration) + 0.12 * float(case.nodular_firm_growing),
            0.10 + 0.45 * float(case.nodular_firm_growing) + 0.25 * float(case.spontaneous_bleeding_or_ulceration),
            0.15 + 0.50 * float(case.asymmetry) + 0.12 * float(case.diameter_mm >= 6.0),
        ],
        dtype=np.float64,
    )
    return np.clip(base + noise, 0.02, 0.98).astype(np.float32)


def render_synthetic_lesion_rgb(
    case: ClinicalCaseInput,
    modality: ImagingModality,
    latent_morphology: Optional[np.ndarray] = None,
    image_size: int = 128,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Render a deterministic synthetic RGB skin lesion image (H, W, 3) uint8.

    Polarized Dermoscopy yields higher magnification, sharper pigment-network
    frequency structure, cross-polarized contrast preservation in FST IV-VI,
    and a circular dermoscope field vignette. Smartphone Macro has lower SNR,
    ambient glare, and reduced contrast on darker skin tones.
    """
    rng = np.random.default_rng(seed)
    morph = (
        latent_morphology
        if latent_morphology is not None
        else estimate_latent_morphology_from_case(case, rng=rng)
    )
    pigment_atypia, border_irreg, color_var, hemorrhage, vascular, asym = morph

    yy, xx = np.mgrid[-1.0:1.0:complex(0, image_size), -1.0:1.0:complex(0, image_size)]
    theta = np.arctan2(yy, xx)
    radius = np.sqrt(xx**2 + yy**2)

    is_derm = modality == ImagingModality.POLARIZED_DERMOSCOPY
    fst = case.fitzpatrick_type.value
    skin_rgb = np.array(FITZPATRICK_SKIN_RGB[fst], dtype=np.float32)

    # Background skin texture with subtle illumination gradient
    illum = 1.0 - 0.10 * (xx * 0.4 + yy * 0.3)
    noise_sigma = 0.015 if is_derm else 0.032
    img = np.clip(
        skin_rgb[None, None, :] * illum[:, :, None]
        + rng.normal(0.0, noise_sigma, size=(image_size, image_size, 3)),
        0.0,
        1.0,
    ).astype(np.float32)

    # Lesion contour: radius modulated by diameter, modality magnification, and border irregularity
    base_r = np.clip(0.20 + 0.018 * min(case.diameter_mm, 20.0), 0.22, 0.52)
    if not is_derm:
        base_r *= 0.72  # wider FOV in smartphone macro

    # Asymmetry & scalloped/irregular border harmonics
    phase1, phase2, phase3 = rng.uniform(0.0, 2.0 * np.pi, size=3)
    radial_mod = (
        1.0
        + 0.22 * asym * np.cos(theta + phase1)
        + 0.18 * border_irreg * np.sin(3.0 * theta + phase2)
        + 0.12 * border_irreg * np.cos(5.0 * theta + phase3)
    )
    lesion_boundary = base_r * radial_mod
    edge_softness = 0.035 if is_derm else 0.075
    lesion_mask = 1.0 / (1.0 + np.exp((radius - lesion_boundary) / edge_softness))

    # Lesion pigment tone (darker relative to skin, modulated by color variegation)
    melanin_depth = 0.42 if is_derm else (0.34 if fst <= 3 else 0.24)
    lesion_base = np.clip(skin_rgb * (1.0 - melanin_depth) - np.array([0.08, 0.12, 0.14]), 0.04, 0.65)

    # Multi-chromatic variegation (dark brown/blue-grey veil/pink-red regions)
    var_wave_1 = 0.5 + 0.5 * np.sin(4.5 * xx + 3.2 * yy + phase1)
    var_wave_2 = 0.5 + 0.5 * np.cos(6.0 * xx - 5.0 * yy + phase2)
    # Pigment network high-frequency structure (clearly resolved under polarized dermoscopy)
    net_freq = 28.0 if is_derm else 14.0
    net_amp = (0.14 if is_derm else 0.04) * pigment_atypia
    pigment_net = net_amp * (np.sin(net_freq * xx) * np.cos(net_freq * yy))

    lesion_rgb = np.zeros_like(img)
    lesion_rgb[:, :, 0] = lesion_base[0] + 0.18 * color_var * (var_wave_1 - 0.5) - pigment_net
    lesion_rgb[:, :, 1] = lesion_base[1] - 0.14 * color_var * var_wave_2 - pigment_net
    lesion_rgb[:, :, 2] = lesion_base[2] + 0.16 * color_var * (var_wave_2 - 0.4) - 0.6 * pigment_net

    # Vascularity & ulceration/hemorrhage core
    if hemorrhage > 0.30 or vascular > 0.35:
        ulcer_r = np.sqrt((xx - 0.06) ** 2 + (yy + 0.04) ** 2)
        ulcer_mask = np.exp(-((ulcer_r / (0.14 + 0.12 * hemorrhage)) ** 2))
        red_boost = (0.42 * hemorrhage + 0.22 * vascular) * (1.0 if is_derm else 0.72)
        lesion_rgb[:, :, 0] += red_boost * ulcer_mask
        lesion_rgb[:, :, 1] -= 0.20 * hemorrhage * ulcer_mask
        lesion_rgb[:, :, 2] -= 0.22 * hemorrhage * ulcer_mask

    # Blend lesion onto skin background
    mask_3 = lesion_mask[:, :, None]
    img = img * (1.0 - mask_3) + np.clip(lesion_rgb, 0.0, 1.0) * mask_3

    if is_derm:
        # Circular dermoscope vignette
        vignette = 1.0 / (1.0 + np.exp((radius - 0.92) / 0.03))
        img = img * (0.12 + 0.88 * vignette[:, :, None])
    else:
        # Smartphone macro specular reflection & slight contrast haze
        glare_r = np.sqrt((xx + 0.15) ** 2 + (yy + 0.18) ** 2)
        glare = (0.14 if fst <= 3 else 0.20) * np.exp(-((glare_r / 0.26) ** 2))
        img = np.clip(img + glare[:, :, None], 0.0, 1.0)

    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def extract_image_morphology_descriptors(
    rgb_uint8: np.ndarray,
    modality: ImagingModality,
    fitzpatrick_type: FitzpatrickType,
) -> np.ndarray:
    """Extract deterministic, interpretable visual descriptors from an RGB lesion image.

    Returns a 12-dim float32 vector capturing contrast, asymmetry, border gradient,
    color entropy/variance, high-frequency pigment network energy, redness/hemorrhage,
    and modality/phototype SNR cues.
    """
    img = rgb_uint8.astype(np.float32) / 255.0
    h, w, _ = img.shape
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]

    # Central region vs border ring
    cy, cx = h // 2, w // 2
    r_inner = h // 4
    center = img[cy - r_inner : cy + r_inner, cx - r_inner : cx + r_inner]
    ring_top = img[: h // 8, :]
    ring_bot = img[-h // 8 :, :]
    bg_mean = 0.5 * (ring_top.mean(axis=(0, 1)) + ring_bot.mean(axis=(0, 1)))
    center_mean = center.mean(axis=(0, 1))

    # 1. Lesion-to-background contrast
    contrast = float(np.linalg.norm(bg_mean - center_mean))

    # 2. Spatial asymmetry (left-right and top-bottom flip L1 diff)
    lr_asym = float(np.mean(np.abs(center - np.flip(center, axis=1))))
    tb_asym = float(np.mean(np.abs(center - np.flip(center, axis=0))))

    # 3. Border gradient energy
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    grad_energy = float(np.mean(np.abs(gx)) + np.mean(np.abs(gy)))

    # 4. Color variegation (std across RGB channels in center)
    color_std = center.std(axis=(0, 1))

    # 5. Hemorrhage / erythema index (R - 0.5*(G+B) in center)
    redness = float(
        np.mean(center[:, :, 0] - 0.5 * (center[:, :, 1] + center[:, :, 2]))
    )
    max_redness = float(
        np.percentile(center[:, :, 0] - 0.5 * (center[:, :, 1] + center[:, :, 2]), 95)
    )

    # 6. High-frequency pigment network energy (Laplacian variance)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    hf_energy = float(np.std(lap))

    return np.array(
        [
            contrast,
            lr_asym,
            tb_asym,
            grad_energy,
            float(color_std[0]),
            float(color_std[1]),
            float(color_std[2]),
            redness,
            max_redness,
            hf_energy,
            1.0 if modality == ImagingModality.POLARIZED_DERMOSCOPY else 0.0,
            1.0 if fitzpatrick_type.value >= 4 else 0.0,
        ],
        dtype=np.float32,
    )


def rgb_to_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Convert HxWx3 uint8 RGB array to normalized 3xHxW float32 torch Tensor."""
    arr = rgb_uint8.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm = (arr - mean) / std
    return torch.from_numpy(np.transpose(norm, (2, 0, 1))).contiguous()


def generate_synthetic_cohort(
    n_samples: int = 900,
    seed: int = DEFAULT_SEED,
    train_frac: float = 0.50,
    cal_frac: float = 0.20,
) -> SyntheticCohort:
    """Generate a reproducible NHS primary care teledermatology cohort.

    Epidemiological structure:
      - ~52% Benign, ~26% Atypical, ~22% High-Risk (enriched primary care referral stream)
      - ~60% FST I-III and ~40% FST IV-VI to ensure well-powered subgroup fairness audits
      - Realistic acral/nail enrichment in FST IV-VI and red-flag bleeding/nodular cases
    """
    rng = np.random.default_rng(seed)
    records: List[SyntheticCaseRecord] = []

    fst_probs = np.array([0.14, 0.24, 0.22, 0.16, 0.14, 0.10])
    fst_probs = fst_probs / fst_probs.sum()

    for idx in range(n_samples):
        fst_val = int(rng.choice([1, 2, 3, 4, 5, 6], p=fst_probs))
        fst = FitzpatrickType(fst_val)

        # Sample true class with slight phototype-realistic prior differences
        if fst_val <= 3:
            label = int(rng.choice([0, 1, 2], p=[0.50, 0.27, 0.23]))
        else:
            label = int(rng.choice([0, 1, 2], p=[0.55, 0.26, 0.19]))

        # Anatomical site distribution (acral/nail enriched in FST IV-VI high-risk)
        if fst_val >= 4 and label >= 1:
            site_p = np.array([0.10, 0.08, 0.18, 0.14, 0.16, 0.24, 0.10])
        elif label == 2:
            site_p = np.array([0.20, 0.14, 0.26, 0.12, 0.16, 0.08, 0.04])
        else:
            site_p = np.array([0.14, 0.08, 0.34, 0.18, 0.18, 0.05, 0.03])
        site = SITE_LIST[int(rng.choice(len(SITE_LIST), p=site_p))]

        # Clinical metadata conditioned on true pathology with realistic NHS primary care overlap
        # (e.g., irritated seborrhoeic keratoses mimicking ABCDE, early subtle melanomas)
        if label == 0:  # Benign
            age = int(np.clip(rng.normal(48, 16), 18, 92))
            diameter = float(np.clip(rng.normal(5.8, 2.5), 1.5, 16.0))
            asym = bool(rng.random() < 0.28)
            border = bool(rng.random() < 0.30)
            color = bool(rng.random() < 0.28)
            evolving = bool(rng.random() < 0.25)
            bleeding = bool(rng.random() < 0.08)
            immuno = bool(rng.random() < 0.09)
            history = bool(rng.random() < 0.18)
            nodular = bool(rng.random() < 0.10)
            duration = float(np.clip(rng.lognormal(2.5, 0.9), 1.5, 180.0))
            morph_mean = np.array([0.22, 0.24, 0.23, 0.09, 0.13, 0.22])
            morph_std = 0.16
        elif label == 1:  # Atypical
            age = int(np.clip(rng.normal(56, 15), 20, 95))
            diameter = float(np.clip(rng.normal(7.6, 2.8), 2.5, 20.0))
            asym = bool(rng.random() < 0.54)
            border = bool(rng.random() < 0.56)
            color = bool(rng.random() < 0.52)
            evolving = bool(rng.random() < 0.48)
            bleeding = bool(rng.random() < 0.18)
            immuno = bool(rng.random() < 0.15)
            history = bool(rng.random() < 0.26)
            nodular = bool(rng.random() < 0.22)
            duration = float(np.clip(rng.lognormal(2.0, 0.9), 1.0, 120.0))
            morph_mean = np.array([0.48, 0.50, 0.48, 0.22, 0.28, 0.48])
            morph_std = 0.18
        else:  # High-Risk
            age = int(np.clip(rng.normal(64, 14), 24, 98))
            diameter = float(np.clip(rng.normal(9.8, 3.8), 3.5, 28.0))
            asym = bool(rng.random() < 0.68)
            border = bool(rng.random() < 0.70)
            color = bool(rng.random() < 0.68)
            evolving = bool(rng.random() < 0.72)
            bleeding = bool(rng.random() < 0.40)
            immuno = bool(rng.random() < 0.22)
            history = bool(rng.random() < 0.34)
            nodular = bool(rng.random() < 0.46)
            duration = float(np.clip(rng.lognormal(1.6, 0.85), 0.5, 60.0))
            morph_mean = np.array([0.74, 0.72, 0.74, 0.50, 0.56, 0.72])
            morph_std = 0.17

        latent_morph = np.clip(
            rng.normal(morph_mean, morph_std), 0.02, 0.98
        ).astype(np.float32)

        case = ClinicalCaseInput(
            case_id=f"DERM-{idx + 1:04d}",
            age=age,
            anatomical_site=site,
            fitzpatrick_type=fst,
            diameter_mm=round(diameter, 1),
            asymmetry=asym,
            border_irregularity=border,
            color_variegation=color,
            evolving=evolving,
            spontaneous_bleeding_or_ulceration=bleeding,
            immunosuppressed=immuno,
            personal_or_family_history_skin_cancer=history,
            nodular_firm_growing=nodular,
            lesion_duration_months=round(duration, 1),
        )
        records.append(
            SyntheticCaseRecord(
                case=case,
                label=label,
                latent_morphology=latent_morph,
                case_seed=seed * 10000 + idx,
            )
        )

    # Deterministic shuffled split
    perm = rng.permutation(n_samples)
    n_train = int(n_samples * train_frac)
    n_cal = int(n_samples * cal_frac)

    train = [records[i] for i in perm[:n_train]]
    cal = [records[i] for i in perm[n_train : n_train + n_cal]]
    test = [records[i] for i in perm[n_train + n_cal :]]
    return SyntheticCohort(train=train, calibration=cal, test=test)
