"""Run Phase 1 EDA on the TMDB 930k dataset for Indian cinema."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import load_indian_movies
from src.eda import run_eda


def main() -> None:
    print("Loading TMDB dataset and filtering Indian movies...")
    indian_df = load_indian_movies()
    print(f"Loaded {len(indian_df):,} released non-adult Indian movies.")

    report = run_eda(indian_df)
    print("\n--- Hindi vs Non-Hindi ---")
    for group, stats in report["hindi_vs_non_hindi"].items():
        print(
            f"{group}: total={stats['total_movies']:,}, "
            f"rev>0={stats['movies_with_revenue']:,}, "
            f"votes>=10={stats['movies_with_votes_ge_10']:,}, "
            f"median_rev=${stats['median_revenue_nonzero']:,.0f}, "
            f"mean_rating={stats['mean_rating_votes_ge_10']:.2f}"
        )

    print("\n--- Non-Hindi Tiers ---")
    for tier, stats in sorted(report["tier_summary"].items()):
        print(
            f"{tier}: total={stats['total_movies']:,}, "
            f"rev>0={stats['movies_with_revenue']:,}, "
            f"votes>=10={stats['movies_with_votes_ge_10']:,}, "
            f"median_rev=${stats['median_revenue_nonzero']:,.0f}"
        )
    print("\nSaved detailed report to reports/phase1_eda.md and reports/phase1_eda.json")


if __name__ == "__main__":
    main()
