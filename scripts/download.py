"""Download survey images and the Code 4 checkpoint from Hugging Face."""

from __future__ import annotations

import shutil
from pathlib import Path

from .config import IMAGE_DIR, MODEL_DIR

HF_DATASET = "sijiey/Thermal-Affordance-Dataset"
HF_MODEL = "sijiey/Thermal-Affordance-Model"
HF_WEIGHT_NAME = "best_model.pth"
HF_STATS_NAME = "feature_stats.npz"


def _flatten_images(root: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in root.rglob("*"):
        if src.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        target = dest / src.name
        if src.resolve() != target.resolve():
            shutil.copy2(src, target)
        n += 1
    return n


def ensure_survey_images(image_dir: Path = IMAGE_DIR, min_count: int = 500) -> int:
    """Make sure ``data/images/survey/`` has the 500 training SVIs, flat."""
    image_dir.mkdir(parents=True, exist_ok=True)
    n = len(list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg")))
    if n >= min_count:
        return n
    from huggingface_hub import snapshot_download

    cache = image_dir.parent / "_hf_survey"
    snapshot_download(
        repo_id=HF_DATASET,
        repo_type="dataset",
        allow_patterns=["sample_images/*", "*.jpg", "*.jpeg", "*.png"],
        local_dir=str(cache),
    )
    n = _flatten_images(cache, image_dir)
    return n


def ensure_checkpoint(
    dest: Path | None = None,
    stats_dest: Path | None = None,
) -> Path:
    """Return ``model_outputs/best_model.pth``, downloading it if missing."""
    dest = Path(dest) if dest is not None else MODEL_DIR / HF_WEIGHT_NAME
    stats_dest = Path(stats_dest) if stats_dest is not None else MODEL_DIR / HF_STATS_NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(
            repo_id=HF_DATASET,
            repo_type="dataset",
            filename=f"model_outputs/{HF_WEIGHT_NAME}",
        )
    except Exception:
        path = hf_hub_download(
            repo_id=HF_MODEL,
            repo_type="model",
            filename=HF_WEIGHT_NAME,
        )
    shutil.copy2(path, dest)
    if not stats_dest.exists():
        try:
            stats = hf_hub_download(
                repo_id=HF_DATASET,
                repo_type="dataset",
                filename=f"model_outputs/{HF_STATS_NAME}",
            )
            shutil.copy2(stats, stats_dest)
        except Exception:
            pass
    return dest
