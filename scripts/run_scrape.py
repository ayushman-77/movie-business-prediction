"""Scrape a stratified sample of non-Hindi Indian movie trailers & comments."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NON_HINDI_INDIAN_LANGUAGES
from src.data_loader import load_indian_movies, split_hindi_non_hindi
from src.scraper import scrape_batch


def select_stratified_sample(
    non_hindi_df: pd.DataFrame,
    n_total: int = 60,
) -> pd.DataFrame:
    """Select recent non-Hindi Indian movies with revenue > 0 or vote_count >= 10 across tiers."""
    eligible = non_hindi_df[
        (non_hindi_df["original_language"].isin(NON_HINDI_INDIAN_LANGUAGES))
        & ((non_hindi_df["revenue"] > 0) | (non_hindi_df["vote_count"] >= 10))
        & (non_hindi_df["release_year"].fillna(0) >= 2015)
    ].copy()

    # Prioritize movies that have revenue > 0, then sort by release_year desc and vote_count desc
    eligible["has_rev"] = (eligible["revenue"] > 0).astype(int)
    eligible = eligible.sort_values(
        ["has_rev", "release_year", "vote_count"], ascending=[False, False, False]
    )

    # Sample across tiers: ~70% Tier 1, ~25% Tier 2, ~5%+ Tier 3 (all available)
    t1 = eligible[eligible["language_tier"] == "Tier_1_South"].head(int(n_total * 0.65))
    t2 = eligible[eligible["language_tier"] == "Tier_2_Mid"].head(int(n_total * 0.25))
    t3 = eligible[eligible["language_tier"] == "Tier_3_Niche"].head(max(6, int(n_total * 0.10)))

    combined = pd.concat([t1, t2, t3], ignore_index=True).drop_duplicates(subset=["id"])
    return combined.head(n_total).reset_index(drop=True)


def main() -> None:
    indian_df = load_indian_movies()
    _, non_hindi_df = split_hindi_non_hindi(indian_df, strict_indian_languages_only=True)
    sample_df = select_stratified_sample(non_hindi_df, n_total=60)
    print(f"Selected {len(sample_df)} movies for trailer scraping:")
    print(sample_df["language_tier"].value_counts().to_string())

    records = scrape_batch(sample_df, max_movies=60, max_comments=120, sleep_sec=0.3)
    found = sum(1 for r in records if r["trailer_found"])
    total_comments = sum(len(r["comments"]) for r in records)
    print(f"Done! Trailers found: {found}/{len(records)}, total comments scraped: {total_comments:,}")


if __name__ == "__main__":
    main()
