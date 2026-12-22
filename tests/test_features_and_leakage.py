"""Tests for feature engineering, chronological priors, and leakage prevention."""

import numpy as np
import pandas as pd

from src.config import POST_RELEASE_LEAKAGE_COLS
from src.features import build_feature_matrix, compute_chronological_priors


def _sample_movies_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [10, 20, 30, 40],
        "title": ["M1", "M2", "M3", "M4"],
        "release_date_dt": pd.to_datetime(["2018-01-10", "2019-04-15", "2021-10-20", "2023-01-12"]),
        "release_year": [2018, 2019, 2021, 2023],
        "release_month": [1, 4, 10, 1],
        "original_language": ["te", "te", "ta", "ml"],
        "language_tier": ["Tier_1_South", "Tier_1_South", "Tier_1_South", "Tier_1_South"],
        "model_language": ["te", "te", "ta", "ml"],
        "production_companies": ["Mythri", "Mythri", "Sun Pictures", "Mythri"],
        "spoken_languages": ["Telugu", "Telugu, Hindi, Tamil", "Tamil", "Malayalam"],
        "genres": ["Action, Drama", "Action", "Thriller", "Drama"],
        "tagline": ["Rise", "", "Hunt", "Soul"],
        "overview": ["A" * 50, "B" * 40, "C" * 30, "D" * 60],
        "budget": [1_000_000, 2_000_000, 500_000, 1_500_000],
        "revenue": [5_000_000, 12_000_000, 3_000_000, 8_000_000],
        "log_budget": np.log1p([1_000_000, 2_000_000, 500_000, 1_500_000]),
        "log_revenue": np.log1p([5_000_000, 12_000_000, 3_000_000, 8_000_000]),
        "runtime": [150, 145, 130, 140],
        "vote_average": [7.5, 8.0, 6.5, 7.8],
        "vote_count": [100, 200, 50, 150],
        "popularity": [25.0, 40.0, 15.0, 30.0],
    })


def test_chronological_priors_have_no_future_leakage():
    df = _sample_movies_df()
    # Mutate the last movie's revenue massively; earlier movies' priors must NOT change
    df_perturbed = df.copy()
    df_perturbed.loc[df_perturbed["id"] == 40, "log_revenue"] = 30.0

    p1 = compute_chronological_priors(df)
    p2 = compute_chronological_priors(df_perturbed)

    assert np.allclose(p1["prior_studio_log_rev"].iloc[:3], p2["prior_studio_log_rev"].iloc[:3])
    assert np.allclose(p1["prior_lang_log_rev"].iloc[:3], p2["prior_lang_log_rev"].iloc[:3])


def test_build_feature_matrix_excludes_post_release_leakage():
    df = _sample_movies_df()
    _, cols = build_feature_matrix(df, social_mode="none", use_transformer=False, min_lang_samples=1)
    assert not set(cols).intersection(POST_RELEASE_LEAKAGE_COLS)
    assert "is_pan_india" in cols
    assert "prior_studio_log_rev" in cols
