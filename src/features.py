"""Feature engineering for non-Hindi Indian movie revenue & rating prediction."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, POST_RELEASE_LEAKAGE_COLS
from src.data_loader import assign_model_language
from src.noise_filter import filter_comments
from src.sentiment import aggregate_movie_sentiment

TOP_GENRES = (
    "Action",
    "Drama",
    "Comedy",
    "Thriller",
    "Romance",
    "Crime",
    "Horror",
    "Family",
    "Adventure",
    "Fantasy",
)

FESTIVAL_MONTHS = {1, 4, 8, 9, 10, 11, 12}


def _primary_studio(val: Any) -> str:
    if pd.isna(val) or not str(val).strip():
        return "unknown_studio"
    return str(val).split(",")[0].strip()


def _count_spoken_languages(val: Any) -> int:
    if pd.isna(val) or not str(val).strip():
        return 1
    return len([x for x in str(val).split(",") if x.strip()])


def compute_chronological_priors(
    df: pd.DataFrame,
    smoothing: float = 5.0,
) -> pd.DataFrame:
    """Compute strictly past-only (no leakage) studio and language historical priors."""
    out = df.sort_values(["release_date_dt", "id"], kind="mergesort").reset_index(drop=True)
    out["primary_studio"] = out["production_companies"].apply(_primary_studio)

    # Strictly causal expanding global priors (past-only, no future leakage)
    rev_valid = out["log_revenue"].where(out["revenue"] > 0, np.nan)
    rat_valid = out["vote_average"].where(out["vote_count"] >= 10, np.nan)

    global_rev_prior = rev_valid.expanding().median().shift(1).fillna(13.0)
    global_rat_prior = rat_valid.expanding().mean().shift(1).fillna(6.3)

    # Language expanding prior (past-only)
    lang_rev_sum = rev_valid.fillna(0.0).groupby(out["model_language"]).cumsum() - rev_valid.fillna(0.0)
    lang_rev_cnt = rev_valid.notna().astype(float).groupby(out["model_language"]).cumsum() - rev_valid.notna().astype(float)
    out["prior_lang_log_rev"] = (lang_rev_sum + smoothing * global_rev_prior) / (lang_rev_cnt + smoothing)

    lang_rat_sum = rat_valid.fillna(0.0).groupby(out["model_language"]).cumsum() - rat_valid.fillna(0.0)
    lang_rat_cnt = rat_valid.notna().astype(float).groupby(out["model_language"]).cumsum() - rat_valid.notna().astype(float)
    out["prior_lang_rating"] = (lang_rat_sum + smoothing * global_rat_prior) / (lang_rat_cnt + smoothing)

    # Studio expanding prior (past-only, smoothed toward language prior)
    stu_rev_sum = rev_valid.fillna(0.0).groupby(out["primary_studio"]).cumsum() - rev_valid.fillna(0.0)
    stu_rev_cnt = rev_valid.notna().astype(float).groupby(out["primary_studio"]).cumsum() - rev_valid.notna().astype(float)
    out["prior_studio_log_rev"] = (stu_rev_sum + smoothing * out["prior_lang_log_rev"]) / (stu_rev_cnt + smoothing)
    out.loc[out["primary_studio"] == "unknown_studio", "prior_studio_log_rev"] = out["prior_lang_log_rev"]

    stu_rat_sum = rat_valid.fillna(0.0).groupby(out["primary_studio"]).cumsum() - rat_valid.fillna(0.0)
    stu_rat_cnt = rat_valid.notna().astype(float).groupby(out["primary_studio"]).cumsum() - rat_valid.notna().astype(float)
    out["prior_studio_rating"] = (stu_rat_sum + smoothing * out["prior_lang_rating"]) / (stu_rat_cnt + smoothing)
    out.loc[out["primary_studio"] == "unknown_studio", "prior_studio_rating"] = out["prior_lang_rating"]

    return out


def extract_social_features_from_cache(
    df: pd.DataFrame,
    cache_dir: Path = CACHE_DIR / "trailers",
    mode: str = "filtered",
    use_transformer: bool = True,
) -> pd.DataFrame:
    """Load cached trailer data and extract either 'raw' or noise-'filtered' social features."""
    rows: List[Dict[str, float]] = []
    for _, row in df.iterrows():
        tmdb_id = int(row["id"])
        cache_file = cache_dir / f"{tmdb_id}.json"
        if not cache_file.exists():
            sent = aggregate_movie_sentiment([], use_transformer=False)
            rows.append({
                "id": tmdb_id,
                "trailer_found": 0.0,
                "log_trailer_views": 0.0,
                "log_trailer_likes": 0.0,
                "like_to_view_ratio": 0.0,
                "fan_noise_ratio": 0.0,
                "substance_ratio": 0.0,
                "filtered_comment_ratio": 0.0,
                **sent,
            })
            continue

        rec = json.loads(cache_file.read_text(encoding="utf-8"))
        meta = rec.get("trailer_meta") or {}
        views = float(meta.get("view_count") or 0.0)
        likes = float(meta.get("like_count") or 0.0)
        raw_comments = rec.get("comments") or []

        filtered_res = filter_comments(raw_comments)
        stats = filtered_res["stats"]

        if mode == "raw":
            comments_for_sent = raw_comments
            fan_noise = 0.0
            substance = 0.0
            filt_ratio = 1.0 if raw_comments else 0.0
        else:
            comments_for_sent = filtered_res["comments"]
            fan_noise = float(stats["fan_noise_ratio"])
            substance = float(stats["substance_ratio"])
            filt_ratio = float(stats["filtered_count"]) / max(float(stats["raw_count"]), 1.0)

        sent = aggregate_movie_sentiment(comments_for_sent, use_transformer=use_transformer)
        rows.append({
            "id": tmdb_id,
            "trailer_found": 1.0 if rec.get("trailer_found") else 0.0,
            "log_trailer_views": float(np.log1p(views)),
            "log_trailer_likes": float(np.log1p(likes)),
            "like_to_view_ratio": round(likes / max(views, 1.0), 6),
            "fan_noise_ratio": fan_noise,
            "substance_ratio": substance,
            "filtered_comment_ratio": round(filt_ratio, 4),
            **sent,
        })

    return pd.DataFrame(rows)


def build_feature_matrix(
    df: pd.DataFrame,
    social_mode: str = "filtered",
    cache_dir: Path = CACHE_DIR / "trailers",
    use_transformer: bool = True,
    min_lang_samples: int = 30,
) -> Tuple[pd.DataFrame, List[str]]:
    """Build leakage-free feature matrix for non-Hindi Indian movies."""
    work = assign_model_language(df, min_samples=min_lang_samples)
    work = compute_chronological_priors(work)

    # Basic pre-release tabular features
    work["has_budget"] = (work["budget"] > 0).astype(float)
    work["runtime_clean"] = work["runtime"].where(work["runtime"] > 0, work["runtime"].median())
    work["release_month_clean"] = work["release_month"].fillna(6).astype(float)
    work["release_year_clean"] = work["release_year"].fillna(2020).astype(float)
    work["is_festival_window"] = work["release_month_clean"].isin(FESTIVAL_MONTHS).astype(float)
    work["num_spoken_languages"] = work["spoken_languages"].apply(_count_spoken_languages).astype(float)
    work["is_pan_india"] = (work["num_spoken_languages"] >= 3).astype(float)
    work["has_tagline"] = work["tagline"].fillna("").str.strip().ne("").astype(float)
    work["overview_len"] = work["overview"].fillna("").str.len().astype(float)

    genres_str = work["genres"].fillna("").astype(str)
    genre_cols: List[str] = []
    for g in TOP_GENRES:
        col = f"genre_{g.lower()}"
        work[col] = genres_str.str.contains(rf"\b{g}\b", case=False, regex=True).astype(float)
        genre_cols.append(col)

    # One-hot encode model_language and language_tier
    lang_dummies = pd.get_dummies(work["model_language"], prefix="lang", dtype=float)
    tier_dummies = pd.get_dummies(work["language_tier"], prefix="tier", dtype=float)
    work = pd.concat([work, lang_dummies, tier_dummies], axis=1)

    tabular_cols = [
        "log_budget",
        "has_budget",
        "runtime_clean",
        "release_month_clean",
        "release_year_clean",
        "is_festival_window",
        "num_spoken_languages",
        "is_pan_india",
        "has_tagline",
        "overview_len",
        "prior_lang_log_rev",
        "prior_lang_rating",
        "prior_studio_log_rev",
        "prior_studio_rating",
    ] + genre_cols + list(lang_dummies.columns) + list(tier_dummies.columns)

    if social_mode == "none":
        feature_cols = tabular_cols
    else:
        social_df = extract_social_features_from_cache(
            work,
            cache_dir=cache_dir,
            mode=social_mode,
            use_transformer=use_transformer,
        )
        work = work.merge(social_df, on="id", how="left")

        # Language-relative trailer views (handles Tier 1 vs Tier 2/3 scale differences)
        lang_med_views = work.groupby("model_language")["log_trailer_views"].transform("median")
        work["rel_trailer_views"] = work["log_trailer_views"] - lang_med_views

        social_cols = [c for c in social_df.columns if c != "id"] + ["rel_trailer_views"]
        feature_cols = tabular_cols + social_cols

    # Safety assertion: ensure zero post-release leakage columns in feature_cols
    leaked = set(feature_cols).intersection(POST_RELEASE_LEAKAGE_COLS)
    assert not leaked, f"Post-release leakage columns detected in features: {leaked}"

    return work, feature_cols
