"""Governance, documentation integrity, and reproducibility tests for DermCase-AI."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from dermcase.schemas import AUTHOR, DEFAULT_SEED, DISCLAIMER
from dermcase.synthetic_cohort import generate_synthetic_cohort

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_mandatory_disclaimer_present_in_all_docs_and_entrypoints() -> None:
    """Mandatory verbatim disclaimer must appear in README, Model Card, UI, and CLI."""
    # Direct verbatim check for markdown docs
    for rel_path in ("README.md", "docs/MODEL_CARD.md"):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert DISCLAIMER in text, f"Missing verbatim disclaimer in {rel_path}"

    # Entrypoints import and display DISCLAIMER from dermcase.schemas
    for rel_path in ("app.py", "scripts/run_benchmark.py"):
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "DISCLAIMER" in text, f"Missing DISCLAIMER usage in {rel_path}"


def test_academic_metadata_files_exist_with_author() -> None:
    """LICENSE, CITATION.cff, CI workflow, and Model Card must exist with attribution."""
    required_files = [
        REPO_ROOT / "LICENSE",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / ".github" / "workflows" / "ci.yml",
        REPO_ROOT / "docs" / "MODEL_CARD.md",
    ]
    for path in required_files:
        assert path.exists(), f"Missing expected publication file: {path}"

    assert "Alazab" in (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert AUTHOR in (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert AUTHOR in (REPO_ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")


def test_readme_image_links_all_exist() -> None:
    """Every local image embedded in README.md must exist on disk."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    local_imgs = re.findall(r"!\[[^\]]*\]\((docs/assets/[^)]+)\)", readme)
    assert len(local_imgs) >= 8, f"Expected >= 8 embedded figures/screenshots, found {len(local_imgs)}"
    for rel_img in local_imgs:
        img_path = REPO_ROOT / rel_img
        assert img_path.exists() and img_path.stat().st_size > 0, (
            f"Broken or empty README image link: {rel_img}"
        )


def test_synthetic_cohort_seed_42_bit_exact_reproducibility() -> None:
    """Generating the cohort with seed=42 must be bit-for-bit identical across runs."""
    c1 = generate_synthetic_cohort(n_samples=120, seed=DEFAULT_SEED)
    c2 = generate_synthetic_cohort(n_samples=120, seed=DEFAULT_SEED)
    assert len(c1.test) == len(c2.test)
    for r1, r2 in zip(c1.test, c2.test):
        assert r1.case == r2.case
        assert r1.label == r2.label
        assert np.array_equal(r1.latent_morphology, r2.latent_morphology)
