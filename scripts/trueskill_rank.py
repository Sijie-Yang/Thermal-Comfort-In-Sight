"""TrueSkill ranking from pairwise survey CSVs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from trueskill import Rating, rate_1vs1

from .config import (
    FILENAME_COL,
    PERCEPTION_DIMS,
    RANKED_DIR,
    RAW_DIR,
    standardize_filename,
)


PAIR_COLS = ("image 1", "image 2", "selected image")


def load_pairs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    rename = {}
    lower = {c.lower().strip(): c for c in df.columns}
    aliases = {
        "image 1": ["image 1", "image1", "image_1"],
        "image 2": ["image 2", "image2", "image_2"],
        "selected image": ["selected image", "selected_image", "selected"],
    }
    for dest, keys in aliases.items():
        for k in keys:
            if k in lower:
                rename[lower[k]] = dest
                break
    df = df.rename(columns=rename)
    missing = [c for c in PAIR_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns {missing}; have {list(df.columns)}")
    for c in PAIR_COLS:
        df[c] = df[c].map(standardize_filename)
    return df[list(PAIR_COLS)].dropna()


def rank_pairs(df: pd.DataFrame) -> pd.DataFrame:
    images = set(df["image 1"]) | set(df["image 2"])
    ratings = {img: Rating() for img in images}
    for _, row in df.iterrows():
        a, b, sel = row["image 1"], row["image 2"], row["selected image"]
        if sel == a:
            ratings[a], ratings[b] = rate_1vs1(ratings[a], ratings[b])
        else:
            ratings[b], ratings[a] = rate_1vs1(ratings[b], ratings[a])
    mus = {img: r.mu for img, r in ratings.items()}
    min_mu, max_mu = min(mus.values()), max(mus.values())
    span = max_mu - min_mu if max_mu > min_mu else 1.0
    rows = []
    for img, rating in ratings.items():
        rows.append({
            FILENAME_COL: img,
            "Mu": rating.mu,
            "Sigma": rating.sigma,
            "Score": 5.0 * (rating.mu - min_mu) / span,
        })
    out = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    return out


def rank_dimension(dim: str, raw_dir: Path = RAW_DIR, ranked_dir: Path = RANKED_DIR) -> pd.DataFrame:
    ranked_dir.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(raw_dir / f"{dim}.csv")
    ranked = rank_pairs(pairs)
    ranked.to_csv(ranked_dir / f"{dim}.csv", index=False)
    return ranked


def rank_all(raw_dir: Path = RAW_DIR, ranked_dir: Path = RANKED_DIR) -> dict[str, pd.DataFrame]:
    results = {}
    for dim in PERCEPTION_DIMS:
        path = raw_dir / f"{dim}.csv"
        if not path.exists():
            print(f"skip missing {path}")
            continue
        print(f"TrueSkill {dim} ({sum(1 for _ in open(path)) - 1} pairs)")
        results[dim] = rank_dimension(dim, raw_dir=raw_dir, ranked_dir=ranked_dir)
    return results


if __name__ == "__main__":
    rank_all()
