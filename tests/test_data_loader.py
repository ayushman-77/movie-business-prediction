"""Unit tests for TMDB Indian movie loading, Hindi exclusion, and language tiering."""

import pandas as pd

from src.config import get_language_tier
from src.data_loader import assign_model_language, split_hindi_non_hindi


def test_language_tier_mapping():
    assert get_language_tier("hi") == "Hindi"
    assert get_language_tier("te") == "Tier_1_South"
    assert get_language_tier("ta") == "Tier_1_South"
    assert get_language_tier("ml") == "Tier_1_South"
    assert get_language_tier("kn") == "Tier_1_South"
    assert get_language_tier("mr") == "Tier_2_Mid"
    assert get_language_tier("or") == "Tier_3_Niche"
    assert get_language_tier("as") == "Tier_3_Niche"


def test_split_hindi_non_hindi_strict():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "original_language": ["hi", "te", "or", "en"],
        "is_hindi": [True, False, False, False],
    })
    hi, non_hi = split_hindi_non_hindi(df, strict_indian_languages_only=True)
    assert list(hi["id"]) == [1]
    assert list(non_hi["id"]) == [2, 3]


def test_assign_model_language_groups_sparse():
    df = pd.DataFrame({
        "original_language": ["te"] * 5 + ["or"] * 2,
    })
    out = assign_model_language(df, min_samples=3)
    assert (out.loc[out["original_language"] == "te", "model_language"] == "te").all()
    assert (out.loc[out["original_language"] == "or", "model_language"] == "other_regional").all()
