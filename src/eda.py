"""Phase 1 Exploratory Data Analysis: Hindi vs Non-Hindi & Language Tier Audit."""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import LANGUAGE_NAMES, REPORTS_DIR


def _summarize_group(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute revenue, budget, and rating summary statistics for a subset."""
    rev_pos = df[df["revenue"] > 0]
    bud_pos = df[df["budget"] > 0]
    both_pos = df[(df["revenue"] > 0) & (df["budget"] > 0)]
    rated = df[df["vote_count"] >= 10]

    roi = (both_pos["revenue"] / both_pos["budget"]).replace([np.inf, -np.inf], np.nan).dropna()

    return {
        "total_movies": int(len(df)),
        "movies_with_revenue": int(len(rev_pos)),
        "pct_with_revenue": round(100.0 * len(rev_pos) / max(len(df), 1), 2),
        "movies_with_budget": int(len(bud_pos)),
        "movies_with_votes_ge_10": int(len(rated)),
        "median_revenue_nonzero": float(rev_pos["revenue"].median()) if len(rev_pos) else 0.0,
        "mean_revenue_nonzero": float(rev_pos["revenue"].mean()) if len(rev_pos) else 0.0,
        "median_budget_nonzero": float(bud_pos["budget"].median()) if len(bud_pos) else 0.0,
        "median_roi": float(roi.median()) if len(roi) else 0.0,
        "mean_rating_votes_ge_10": round(float(rated["vote_average"].mean()), 3) if len(rated) else 0.0,
        "std_rating_votes_ge_10": round(float(rated["vote_average"].std()), 3) if len(rated) > 1 else 0.0,
        "median_vote_count_rated": float(rated["vote_count"].median()) if len(rated) else 0.0,
    }


def run_eda(indian_df: pd.DataFrame, output_dir: Path = REPORTS_DIR) -> Dict[str, Any]:
    """Run Hindi vs Non-Hindi and per-language/tier audits and save reports."""
    output_dir.mkdir(parents=True, exist_ok=True)

    hindi_df = indian_df[indian_df["is_hindi"]]
    non_hindi_df = indian_df[~indian_df["is_hindi"]]

    hindi_vs_non = {
        "Hindi": _summarize_group(hindi_df),
        "Non_Hindi_All": _summarize_group(non_hindi_df),
    }

    # Tier breakdown for Non-Hindi
    tier_summary = {}
    for tier, grp in non_hindi_df.groupby("language_tier"):
        tier_summary[tier] = _summarize_group(grp)

    # Language breakdown (top 20 by count)
    lang_rows = []
    for lang, grp in non_hindi_df.groupby("original_language"):
        s = _summarize_group(grp)
        s["language_code"] = lang
        s["language_name"] = LANGUAGE_NAMES.get(lang, lang)
        s["tier"] = grp["language_tier"].iloc[0]
        lang_rows.append(s)
    lang_df = pd.DataFrame(lang_rows).sort_values("total_movies", ascending=False)

    report = {
        "hindi_vs_non_hindi": hindi_vs_non,
        "tier_summary": tier_summary,
        "language_breakdown": lang_df.head(25).to_dict(orient="records"),
    }

    (output_dir / "phase1_eda.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    # Write readable Markdown summary
    md_lines = [
        "# Phase 1 EDA: Indian Cinema (TMDB 930k Dataset)",
        "",
        "## 1. Hindi vs. Non-Hindi Indian Movies",
        "| Metric | Hindi | Non-Hindi (All) |",
        "| :--- | ---: | ---: |",
    ]
    for key in hindi_vs_non["Hindi"]:
        h_val = hindi_vs_non["Hindi"][key]
        nh_val = hindi_vs_non["Non_Hindi_All"][key]
        md_lines.append(f"| {key} | {h_val:,} | {nh_val:,} |")

    md_lines.extend([
        "",
        "## 2. Non-Hindi Language Tiers",
        "| Tier | Total Movies | Revenue > 0 | Votes >= 10 | Median Revenue (USD) | Mean Rating (Votes >= 10) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tier, s in sorted(tier_summary.items()):
        md_lines.append(
            f"| {tier} | {s['total_movies']:,} | {s['movies_with_revenue']:,} | "
            f"{s['movies_with_votes_ge_10']:,} | ${s['median_revenue_nonzero']:,.0f} | "
            f"{s['mean_rating_votes_ge_10']:.2f} |"
        )

    md_lines.extend([
        "",
        "## 3. Top Non-Hindi Languages Breakdown",
        "| Code | Language | Tier | Total | Revenue > 0 | Votes >= 10 | Median Revenue | Mean Rating |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in lang_df.head(20).to_dict(orient="records"):
        md_lines.append(
            f"| `{row['language_code']}` | {row['language_name']} | {row['tier']} | "
            f"{row['total_movies']:,} | {row['movies_with_revenue']:,} | "
            f"{row['movies_with_votes_ge_10']:,} | ${row['median_revenue_nonzero']:,.0f} | "
            f"{row['mean_rating_votes_ge_10']:.2f} |"
        )

    (output_dir / "phase1_eda.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report
