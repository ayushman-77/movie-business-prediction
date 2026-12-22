"""Predict revenue, rating, and market tiers for recent non-Hindi Indian movies."""

import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODELS_DIR
from src.data_loader import load_indian_movies, split_hindi_non_hindi
from src.features import build_feature_matrix


def predict_sample(limit: int = 10) -> None:
    rev_bundle = joblib.load(MODELS_DIR / "revenue_models.joblib")
    rat_bundle = joblib.load(MODELS_DIR / "rating_models.joblib")
    rev_clf_bundle = joblib.load(MODELS_DIR / "revenue_clf_models.joblib")
    rat_clf_bundle = joblib.load(MODELS_DIR / "rating_clf_models.joblib")

    indian_df = load_indian_movies()
    _, non_hindi_df = split_hindi_non_hindi(indian_df, strict_indian_languages_only=True)
    rev_eligible = non_hindi_df[non_hindi_df["revenue"] > 0].copy()

    feat_all, _ = build_feature_matrix(rev_eligible, social_mode="none", use_transformer=False)
    feat_df = feat_all.sort_values("release_date_dt").tail(limit).copy()

    X_rev = feat_df.reindex(columns=rev_bundle["feature_cols"], fill_value=0.0).to_numpy(dtype=np.float64)
    X_rat = feat_df.reindex(columns=rat_bundle["feature_cols"], fill_value=0.0).to_numpy(dtype=np.float64)

    rev_model = rev_bundle["models"].get("stacking") or rev_bundle["models"]["ridge"]
    rat_model = rat_bundle["models"].get("stacking") or rat_bundle["models"]["ridge"]
    rev_clf = rev_clf_bundle["models"]["random_forest_clf"]
    rat_clf = rat_clf_bundle["models"]["random_forest_clf"]

    pred_rev_usd = np.expm1(np.maximum(0.0, rev_model.predict(X_rev)))
    pred_rating = np.clip(rat_model.predict(X_rat), 1.0, 10.0)
    pred_rev_tier = [rev_clf_bundle["labels"][i] for i in rev_clf.predict(X_rev)]
    pred_rat_tier = [rat_clf_bundle["labels"][i] for i in rat_clf.predict(X_rat)]

    print(f"{'Title':<30} {'Lang':<5} {'Actual Rev':>12} {'Pred Rev':>12} {'RevTier':<7} {'ActRat':>6} {'PredRat':>7} {'RatTier':<7}")
    print("-" * 96)
    for idx, row in feat_df.reset_index(drop=True).iterrows():
        title = str(row["title"])[:28]
        print(
            f"{title:<30} {row['original_language']:<5} "
            f"${row['revenue']:>11,.0f} ${pred_rev_usd[idx]:>11,.0f} {pred_rev_tier[idx]:<7} "
            f"{row['vote_average']:>6.2f} {pred_rating[idx]:>7.2f} {pred_rat_tier[idx]:<7}"
        )


if __name__ == "__main__":
    predict_sample(limit=10)
