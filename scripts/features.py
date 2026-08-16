"""Build Features.csv and TrainingFeatures_{dim}.csv from svi_scores + rankings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    FEATURES_DIR,
    FEATURES_PATH,
    FILENAME_COL,
    PERCEPTION_DIMS,
    RANKED_DIR,
    SVI_SCORES_PATH,
    TARGET_COL,
    VPI_DIMS,
    standardize_filename,
)


IF_SLICE = (22, 81)
VPI_SLICE = (2, 22)


def load_svi_scores(path: Path = SVI_SCORES_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[FILENAME_COL] = df[FILENAME_COL].map(standardize_filename)
    return df


def write_features_csv(svi: pd.DataFrame | None = None) -> pd.DataFrame:
    if svi is None:
        svi = load_svi_scores()
    feats = svi[[FILENAME_COL] + list(svi.columns[IF_SLICE[0]:IF_SLICE[1]])].copy()
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    feats.to_csv(FEATURES_PATH, index=False)
    return feats


def merge_training_tables(
    svi: pd.DataFrame | None = None,
    update_svi_scores: bool = False,
) -> pd.DataFrame:
    """Join TrueSkill scores from ranked/ onto the image-feature table.

    By default the released ``svi_scores.csv`` (the Code 3–5 training table) is
    left unchanged; only ``TrainingFeatures_{dim}.csv`` are refreshed.
    """
    if svi is None:
        svi = load_svi_scores()
    out = svi.copy()
    out["_key"] = out[FILENAME_COL].map(standardize_filename)
    for dim in PERCEPTION_DIMS:
        ranked_path = RANKED_DIR / f"{dim}.csv"
        if not ranked_path.exists():
            continue
        ranked = pd.read_csv(ranked_path)
        ranked["_key"] = ranked[FILENAME_COL].map(standardize_filename)
        score_map = ranked.set_index("_key")["Score"]
        out[dim] = out["_key"].map(score_map).fillna(out[dim])
        train = out[[FILENAME_COL] + list(out.columns[IF_SLICE[0]:IF_SLICE[1]])].copy()
        train[dim] = out[dim]
        train.to_csv(FEATURES_DIR / f"TrainingFeatures_{dim}.csv", index=False)
    out = out.drop(columns=["_key"])
    if update_svi_scores:
        out.to_csv(FEATURES_DIR / "svi_scores.csv", index=False)
        write_features_csv(out)
    return out


def if_columns(df: pd.DataFrame) -> list[str]:
    return list(df.columns[IF_SLICE[0]:IF_SLICE[1]])


def vpi_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in VPI_DIMS if c in df.columns]


def target_series(df: pd.DataFrame) -> pd.Series:
    return df[TARGET_COL]
