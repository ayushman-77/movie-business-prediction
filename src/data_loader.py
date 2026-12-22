"""Load and filter TMDB movie dataset for Indian Hindi and non-Hindi cinema."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ALL_INDIAN_LANGUAGES,
    DEFAULT_TMDB_CSV,
    NON_HINDI_INDIAN_LANGUAGES,
    get_language_tier,
)


def _is_indian_production(df: pd.DataFrame) -> pd.Series:
    """Identify Indian movies using production_countries and Indian original_language."""
    countries = df["production_countries"].fillna("").astype(str)
    has_india = countries.str.contains(r"\bIndia\b", case=False, regex=True)
    missing_country = countries.str.strip().eq("")
    is_indian_lang = df["original_language"].isin(ALL_INDIAN_LANGUAGES)
    return has_india | (missing_country & is_indian_lang)


def load_indian_movies(
    csv_path: Optional[Path] = None,
    released_only: bool = True,
    exclude_adult: bool = True,
) -> pd.DataFrame:
    """Load TMDB dataset and filter to Indian movies with clean metadata."""
    path = Path(csv_path) if csv_path else DEFAULT_TMDB_CSV
    if not path.exists():
        raise FileNotFoundError(f"TMDB CSV not found at {path}")

    df = pd.read_csv(path, low_memory=False)
    df = df[_is_indian_production(df)].copy()

    if exclude_adult and "adult" in df.columns:
        df = df[df["adult"] != True].copy()  # noqa: E712

    if released_only and "status" in df.columns:
        df = df[df["status"] == "Released"].copy()

    # Parse dates and numeric targets safely
    df["release_date_dt"] = pd.to_datetime(df["release_date"], errors="coerce")
    df["release_year"] = df["release_date_dt"].dt.year
    df["release_month"] = df["release_date_dt"].dt.month

    for col in ("revenue", "budget", "runtime", "vote_average", "vote_count", "popularity"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["original_language"] = df["original_language"].fillna("unknown").astype(str).str.strip()
    df["language_tier"] = df["original_language"].apply(get_language_tier)
    df["is_hindi"] = df["original_language"] == "hi"
    df["log_revenue"] = np.log1p(df["revenue"].clip(lower=0.0))
    df["log_budget"] = np.log1p(df["budget"].clip(lower=0.0))

    # Deduplicate by TMDB id
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    return df


def split_hindi_non_hindi(
    df: pd.DataFrame,
    strict_indian_languages_only: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split Indian movies into Hindi and non-Hindi DataFrames."""
    hindi_df = df[df["is_hindi"]].copy().reset_index(drop=True)
    non_hindi_df = df[~df["is_hindi"]].copy()
    if strict_indian_languages_only:
        non_hindi_df = non_hindi_df[
            non_hindi_df["original_language"].isin(NON_HINDI_INDIAN_LANGUAGES)
        ].copy()
    return hindi_df, non_hindi_df.reset_index(drop=True)


def assign_model_language(
    df: pd.DataFrame,
    min_samples: int = 30,
) -> pd.DataFrame:
    """Group ultra-sparse languages below min_samples into 'other_regional'."""
    out = df.copy()
    counts = out["original_language"].value_counts()
    keep_langs = set(counts[counts >= min_samples].index)
    out["model_language"] = out["original_language"].where(
        out["original_language"].isin(keep_langs), "other_regional"
    )
    return out
