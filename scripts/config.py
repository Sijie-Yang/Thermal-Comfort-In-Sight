"""Shared paths, dimension names, and training defaults."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PERCEPTION_DIMS = [
    "thermal_comfort",
    "comfort",
    "temp_intensity",
    "sun_intensity",
    "humidity_inference",
    "wind_inference",
    "traffic_flow",
    "greenery_rate",
    "shading_area",
    "material_comfort",
    "imageability",
    "enclosure",
    "human_scale",
    "transparency",
    "complexity",
    "safe",
    "lively",
    "beautiful",
    "wealthy",
    "boring",
    "depressing",
]

VPI_DIMS = [d for d in PERCEPTION_DIMS if d != "thermal_comfort"]
TARGET_COL = "thermal_comfort"
FILENAME_COL = "Filename"

RANDOM_SEED = 42
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2

RAW_DIR = ROOT / "data" / "perception_survey" / "raw"
RANKED_DIR = ROOT / "data" / "perception_survey" / "ranked"
FEATURES_DIR = ROOT / "data" / "training_features"
IMAGE_DIR = ROOT / "data" / "images" / "survey"
MODEL_DIR = ROOT / "model_outputs"
SVI_SCORES_PATH = FEATURES_DIR / "svi_scores.csv"
FEATURES_PATH = FEATURES_DIR / "Features.csv"


def standardize_filename(name: str) -> str:
    """Map survey / disk / score filenames onto a comparable hyphen key."""
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    ext = ""
    if "." in name:
        stem, ext = name.rsplit(".", 1)
        ext = "." + ext.lower()
    else:
        stem = name
    stem = stem.replace("_", "-").replace(" ", "-").replace(".", "-")
    return stem + ext
