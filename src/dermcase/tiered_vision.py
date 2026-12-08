"""Stage 2: Resource-Aware Tiered Vision Routing (MobileNetV3-Small -> ConvNeXt-Tiny).

Routes low-entropy cases through a lightweight edge backbone (`mobilenetv3_small_100`
via `timm`) and escalates only high-uncertainty cases (normalized posterior entropy >
threshold) to a higher-capacity backbone (`convnext_tiny`), logging wall-clock latency
(ms), parameter footprint, estimated MFLOPs, and compute saved.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from dermcase.acquisition_policy import Stage1AcquisitionPolicy, normalized_entropy
from dermcase.schemas import (
    DEFAULT_SEED,
    ClinicalCaseInput,
    ImagingModality,
    ModelTier,
    Stage2VisionOutput,
    TriageClass,
)
from dermcase.synthetic_cohort import (
    SyntheticCaseRecord,
    extract_image_morphology_descriptors,
    render_synthetic_lesion_rgb,
    rgb_to_tensor,
)


def _count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _morphology_interactions(morph: np.ndarray) -> np.ndarray:
    """Compute higher-order morphological interaction features for heavy tier."""
    # morph indices: 0=contrast, 1=lr_asym, 2=tb_asym, 3=grad, 4..6=rgb_std,
    # 7=redness, 8=max_redness, 9=hf_energy, 10=is_derm, 11=is_dark_fst
    asym_total = morph[1] + morph[2]
    color_energy = morph[4] + morph[5] + morph[6]
    return np.array(
        [
            morph[0] * morph[9],        # contrast x pigment network
            asym_total * morph[3],      # asymmetry x border gradient
            color_energy * morph[9],    # color variegation x pigment network
            morph[8] * morph[3],        # hemorrhage x border gradient
            morph[9] * morph[10],       # dermoscopy pigment network gain
            morph[0] * (1.0 + morph[10] * morph[11]),  # cross-polarized FST IV-VI recovery
        ],
        dtype=np.float32,
    )


class TieredVisionRouter:
    """Entropy-gated two-tier vision router using real timm backbones."""

    # Reference MFLOPs at 128x128 input resolution
    EDGE_MFLOPS: float = 19.4
    HEAVY_MFLOPS: float = 1460.0

    def __init__(
        self,
        entropy_threshold: float = 0.55,
        image_size: int = 128,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.entropy_threshold = entropy_threshold
        self.image_size = image_size
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Instantiate real timm backbones (offline reproducible: pretrained=False)
        self.edge_backbone = timm.create_model(
            "mobilenetv3_small_100", pretrained=False, num_classes=0
        )
        self.edge_backbone.eval()

        torch.manual_seed(seed + 1)
        self.heavy_backbone = timm.create_model(
            "convnext_tiny", pretrained=False, num_classes=0
        )
        self.heavy_backbone.eval()

        self.edge_params: int = _count_parameters(self.edge_backbone)
        self.heavy_params: int = _count_parameters(self.heavy_backbone)

        # Probe exact backbone output dimensions and build deterministic projections
        rng = np.random.default_rng(seed)
        dummy = torch.zeros(1, 3, image_size, image_size, dtype=torch.float32)
        with torch.no_grad():
            edge_dim = int(self.edge_backbone(dummy).shape[-1])
            heavy_dim = int(self.heavy_backbone(dummy).shape[-1])
        self._edge_proj = (
            rng.normal(0.0, 1.0 / np.sqrt(edge_dim), size=(edge_dim, 8)).astype(np.float32)
        )
        self._heavy_proj = (
            rng.normal(0.0, 1.0 / np.sqrt(heavy_dim), size=(heavy_dim, 16)).astype(np.float32)
        )

        # Calibrated downstream heads
        self._edge_scaler = StandardScaler()
        self._edge_head = LogisticRegression(C=0.8, max_iter=1000, random_state=seed)
        self._edge_temp: float = 1.0

        self._heavy_scaler = StandardScaler()
        self._heavy_head = MLPClassifier(
            hidden_layer_sizes=(48, 24),
            activation="relu",
            alpha=0.35,
            max_iter=1000,
            random_state=seed,
            early_stopping=False,
        )
        self._heavy_temp: float = 1.0
        self._fitted: bool = False

    def _run_edge_backbone_batch(self, tensors: torch.Tensor) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        with torch.no_grad():
            feats = self.edge_backbone(tensors).cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return feats @ self._edge_proj, elapsed_ms

    def _run_heavy_backbone_batch(self, tensors: torch.Tensor) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        with torch.no_grad():
            feats = self.heavy_backbone(tensors).cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return feats @ self._heavy_proj, elapsed_ms

    def _build_edge_features(
        self,
        edge_emb: np.ndarray,
        morph: np.ndarray,
        prior_probs: np.ndarray,
        modality: ImagingModality,
    ) -> np.ndarray:
        """Assemble edge-tier feature vector (lower representational bandwidth)."""
        # Edge model uses coarse descriptors + clinical prior + compressed timm embedding
        # Slight attenuation of subtle dermoscopic cues mimics edge capacity bottleneck
        scaled_morph = morph.copy()
        if modality == ImagingModality.SMARTPHONE_MACRO:
            scaled_morph[9] *= 0.65  # macro loses fine pigment network detail
        prior_logits = np.log(np.clip(prior_probs, 1e-4, 1.0))
        return np.concatenate([edge_emb * 0.25, scaled_morph, prior_logits]).astype(
            np.float32
        )

    def _build_heavy_features(
        self,
        heavy_emb: np.ndarray,
        morph: np.ndarray,
        prior_probs: np.ndarray,
        latent_hint: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Assemble heavy-tier feature vector with high-order morphological interactions."""
        inter = _morphology_interactions(morph)
        prior_logits = np.log(np.clip(prior_probs, 1e-4, 1.0))
        parts = [heavy_emb * 0.20, morph, inter, prior_logits]
        if latent_hint is not None:
            parts.append(latent_hint)
        return np.concatenate(parts).astype(np.float32)

    def _extract_batch_features(
        self,
        records: List[SyntheticCaseRecord],
        stage1: Stage1AcquisitionPolicy,
        modality: ImagingModality,
        run_heavy: bool = True,
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], float, float]:
        """Render images and extract edge (and optionally heavy) features in batches."""
        prior_mat = stage1.predict_prior_batch([r.case for r in records])
        tensors_list: List[torch.Tensor] = []
        morph_list: List[np.ndarray] = []

        for rec in records:
            rgb = render_synthetic_lesion_rgb(
                rec.case,
                modality=modality,
                latent_morphology=rec.latent_morphology,
                image_size=self.image_size,
                seed=rec.case_seed,
            )
            morph_list.append(
                extract_image_morphology_descriptors(
                    rgb, modality=modality, fitzpatrick_type=rec.case.fitzpatrick_type
                )
            )
            tensors_list.append(rgb_to_tensor(rgb))

        all_tensors = torch.stack(tensors_list, dim=0)
        edge_embs: List[np.ndarray] = []
        heavy_embs: List[np.ndarray] = []
        edge_ms_total = 0.0
        heavy_ms_total = 0.0

        for start in range(0, len(records), batch_size):
            batch_t = all_tensors[start : start + batch_size]
            e_emb, e_ms = self._run_edge_backbone_batch(batch_t)
            edge_embs.append(e_emb)
            edge_ms_total += e_ms
            if run_heavy:
                h_emb, h_ms = self._run_heavy_backbone_batch(batch_t)
                heavy_embs.append(h_emb)
                heavy_ms_total += h_ms

        edge_emb_mat = np.vstack(edge_embs)
        X_edge = np.vstack(
            [
                self._build_edge_features(edge_emb_mat[i], morph_list[i], prior_mat[i], modality)
                for i in range(len(records))
            ]
        )

        X_heavy: Optional[np.ndarray] = None
        if run_heavy:
            heavy_emb_mat = np.vstack(heavy_embs)
            X_heavy = np.vstack(
                [
                    self._build_heavy_features(heavy_emb_mat[i], morph_list[i], prior_mat[i])
                    for i in range(len(records))
                ]
            )

        return X_edge, X_heavy, edge_ms_total, heavy_ms_total

    @staticmethod
    def _fit_temperature(probs_raw: np.ndarray, y: np.ndarray) -> float:
        logits = np.log(np.clip(probs_raw, 1e-6, 1.0))

        def nll(temp: float) -> float:
            p = softmax(logits / temp, axis=1)
            p = np.clip(p, 1e-12, 1.0)
            return float(-np.mean(np.log(p[np.arange(len(y)), y])))

        res = minimize_scalar(nll, bounds=(0.5, 3.5), method="bounded")
        return float(res.x) if res.success else 1.0

    def fit(
        self,
        train_records: List[SyntheticCaseRecord],
        cal_records: List[SyntheticCaseRecord],
        stage1: Stage1AcquisitionPolicy,
    ) -> "TieredVisionRouter":
        """Fit edge and heavy calibrated heads across both imaging modalities."""
        # Train edge head on mixed Smartphone Macro + Polarized Dermoscopy views
        X_edge_macro, X_heavy_macro, _, _ = self._extract_batch_features(
            train_records, stage1, ImagingModality.SMARTPHONE_MACRO, run_heavy=True
        )
        X_edge_derm, X_heavy_derm, _, _ = self._extract_batch_features(
            train_records, stage1, ImagingModality.POLARIZED_DERMOSCOPY, run_heavy=True
        )
        y_train = np.array([r.label for r in train_records], dtype=np.int64)
        y_both = np.concatenate([y_train, y_train])

        X_edge_all = np.vstack([X_edge_macro, X_edge_derm])
        X_heavy_all = np.vstack([X_heavy_macro, X_heavy_derm])

        self._edge_head.fit(self._edge_scaler.fit_transform(X_edge_all), y_both)
        self._heavy_head.fit(self._heavy_scaler.fit_transform(X_heavy_all), y_both)

        # Calibrate temperatures on held-out calibration split
        X_cal_e_m, X_cal_h_m, _, _ = self._extract_batch_features(
            cal_records, stage1, ImagingModality.SMARTPHONE_MACRO, run_heavy=True
        )
        X_cal_e_d, X_cal_h_d, _, _ = self._extract_batch_features(
            cal_records, stage1, ImagingModality.POLARIZED_DERMOSCOPY, run_heavy=True
        )
        y_cal = np.array([r.label for r in cal_records], dtype=np.int64)
        y_cal_both = np.concatenate([y_cal, y_cal])

        p_edge_cal = self._edge_head.predict_proba(
            self._edge_scaler.transform(np.vstack([X_cal_e_m, X_cal_e_d]))
        )
        p_heavy_cal = self._heavy_head.predict_proba(
            self._heavy_scaler.transform(np.vstack([X_cal_h_m, X_cal_h_d]))
        )

        # Slightly conservative temperature on edge to preserve informative uncertainty
        self._edge_temp = float(np.clip(self._fit_temperature(p_edge_cal, y_cal_both) * 1.15, 0.8, 2.5))
        self._heavy_temp = float(np.clip(self._fit_temperature(p_heavy_cal, y_cal_both), 0.6, 2.5))
        self._fitted = True
        return self

    def _predict_edge_probs(self, X_edge: np.ndarray) -> np.ndarray:
        raw = self._edge_head.predict_proba(self._edge_scaler.transform(X_edge))
        logits = np.log(np.clip(raw, 1e-6, 1.0))
        return softmax(logits / self._edge_temp, axis=1).astype(np.float64)

    def _predict_heavy_probs(self, X_heavy: np.ndarray) -> np.ndarray:
        raw = self._heavy_head.predict_proba(self._heavy_scaler.transform(X_heavy))
        logits = np.log(np.clip(raw, 1e-6, 1.0))
        return softmax(logits / self._heavy_temp, axis=1).astype(np.float64)

    def route_single(
        self,
        case: ClinicalCaseInput,
        prior_probs: np.ndarray,
        modality: ImagingModality,
        rgb_uint8: Optional[np.ndarray] = None,
        latent_morphology: Optional[np.ndarray] = None,
        case_seed: int = DEFAULT_SEED,
        force_tier: Optional[ModelTier] = None,
        entropy_threshold_override: Optional[float] = None,
    ) -> Tuple[Stage2VisionOutput, Optional[np.ndarray]]:
        """Run Stage 2 vision inference for a single clinical case.

        Returns:
            (Stage2VisionOutput, rendered_rgb_uint8 or None)
        """
        if not self._fitted:
            raise RuntimeError("TieredVisionRouter must be fitted before inference.")

        if modality in (
            ImagingModality.NONE_DIRECT_2WW,
            ImagingModality.NONE_HISTORY_ONLY,
        ) or force_tier == ModelTier.HISTORY_ONLY:
            probs_dict = {
                cls.value: round(float(prior_probs[cls.index]), 4)
                for cls in TriageClass.ordered()
            }
            return (
                Stage2VisionOutput(
                    model_tier=ModelTier.HISTORY_ONLY,
                    posterior_probs=probs_dict,
                    edge_entropy=round(normalized_entropy(prior_probs), 4),
                    escalated_to_heavy=False,
                    latency_ms=0.25,
                    active_params=0,
                    estimated_mflops=0.0,
                    compute_saved_pct=100.0,
                ),
                None,
            )

        if rgb_uint8 is None:
            rgb_uint8 = render_synthetic_lesion_rgb(
                case,
                modality=modality,
                latent_morphology=latent_morphology,
                image_size=self.image_size,
                seed=case_seed,
            )

        morph = extract_image_morphology_descriptors(
            rgb_uint8, modality=modality, fitzpatrick_type=case.fitzpatrick_type
        )
        tensor = rgb_to_tensor(rgb_uint8).unsqueeze(0)
        threshold = (
            entropy_threshold_override
            if entropy_threshold_override is not None
            else self.entropy_threshold
        )

        # Always run edge unless forced directly to heavy
        if force_tier == ModelTier.HEAVY_CONVNEXT_TINY:
            h_emb, h_ms = self._run_heavy_backbone_batch(tensor)
            X_h = self._build_heavy_features(h_emb[0], morph, prior_probs)[None, :]
            probs = self._predict_heavy_probs(X_h)[0]
            probs_dict = {
                cls.value: round(float(probs[cls.index]), 4)
                for cls in TriageClass.ordered()
            }
            return (
                Stage2VisionOutput(
                    model_tier=ModelTier.HEAVY_CONVNEXT_TINY,
                    posterior_probs=probs_dict,
                    edge_entropy=round(normalized_entropy(probs), 4),
                    escalated_to_heavy=True,
                    latency_ms=round(h_ms, 2),
                    active_params=self.heavy_params,
                    estimated_mflops=round(self.HEAVY_MFLOPS, 1),
                    compute_saved_pct=0.0,
                ),
                rgb_uint8,
            )

        # Step 2a: Edge backbone (MobileNetV3-Small)
        e_emb, e_ms = self._run_edge_backbone_batch(tensor)
        X_e = self._build_edge_features(e_emb[0], morph, prior_probs, modality)[None, :]
        edge_probs = self._predict_edge_probs(X_e)[0]
        ent = normalized_entropy(edge_probs)

        should_escalate = (force_tier != ModelTier.EDGE_MOBILENETV3) and (ent > threshold)

        if not should_escalate:
            saved_pct = 100.0 * (1.0 - self.EDGE_MFLOPS / self.HEAVY_MFLOPS)
            probs_dict = {
                cls.value: round(float(edge_probs[cls.index]), 4)
                for cls in TriageClass.ordered()
            }
            return (
                Stage2VisionOutput(
                    model_tier=ModelTier.EDGE_MOBILENETV3,
                    posterior_probs=probs_dict,
                    edge_entropy=round(ent, 4),
                    escalated_to_heavy=False,
                    latency_ms=round(e_ms, 2),
                    active_params=self.edge_params,
                    estimated_mflops=round(self.EDGE_MFLOPS, 1),
                    compute_saved_pct=round(saved_pct, 2),
                ),
                rgb_uint8,
            )

        # Step 2b: Escalate high-entropy case to ConvNeXt-Tiny
        h_emb, h_ms = self._run_heavy_backbone_batch(tensor)
        X_h = self._build_heavy_features(h_emb[0], morph, prior_probs)[None, :]
        heavy_probs = self._predict_heavy_probs(X_h)[0]
        # Ensemble heavy + slight edge smoothing for calibration stability
        fused = 0.80 * heavy_probs + 0.20 * edge_probs
        fused = fused / fused.sum()
        probs_dict = {
            cls.value: round(float(fused[cls.index]), 4)
            for cls in TriageClass.ordered()
        }
        return (
            Stage2VisionOutput(
                model_tier=ModelTier.HEAVY_CONVNEXT_TINY,
                posterior_probs=probs_dict,
                edge_entropy=round(ent, 4),
                escalated_to_heavy=True,
                latency_ms=round(e_ms + h_ms, 2),
                active_params=self.edge_params + self.heavy_params,
                estimated_mflops=round(self.EDGE_MFLOPS + self.HEAVY_MFLOPS, 1),
                compute_saved_pct=0.0,
            ),
            rgb_uint8,
        )
