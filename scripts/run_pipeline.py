"""Run full EDA, training, classification, clustering, evaluation, and chart generation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.charts import generate_all_charts
from src.config import CACHE_DIR, MODELS_DIR, REPORTS_DIR
from src.data_loader import load_indian_movies, split_hindi_non_hindi
from src.eda import run_eda
from src.features import build_feature_matrix
from src.models import (
    evaluate_kmeans_clustering,
    save_trained_models,
    temporal_train_test_split,
    train_and_evaluate_classification,
    train_and_evaluate_target,
)


def _format_metrics_table(title: str, results: dict) -> list:
    lines = [f"### {title}", "| Model | " + " | ".join(next(iter(results.values())).keys()) + " |"]
    lines.append("| :--- | " + " | ".join(["---:"] * len(next(iter(results.values())))) + " |")
    for model_name, m in results.items():
        vals = " | ".join(str(v) for v in m.values())
        lines.append(f"| {model_name} | {vals} |")
    lines.append("")
    return lines


def main(use_transformer: bool = True) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    indian_df = load_indian_movies()

    # 0. Fresh Phase 1 EDA
    run_eda(indian_df, output_dir=REPORTS_DIR)

    _, non_hindi_df = split_hindi_non_hindi(indian_df, strict_indian_languages_only=True)

    # 1. Full TMDB Non-Hindi Regression Benchmarks (Notes + Extra Models)
    rev_full = non_hindi_df[non_hindi_df["revenue"] > 0].copy()
    rat_full = non_hindi_df[non_hindi_df["vote_count"] >= 10].copy()

    rev_feat_df, rev_cols = build_feature_matrix(rev_full, social_mode="none", use_transformer=False)
    rev_train, rev_test = temporal_train_test_split(rev_feat_df, test_frac=0.2)
    rev_full_res = train_and_evaluate_target(rev_train, rev_test, rev_cols, "log_revenue", task_type="revenue")
    save_trained_models(rev_full_res["models"], rev_cols, MODELS_DIR, "revenue")

    rat_feat_df, rat_cols = build_feature_matrix(rat_full, social_mode="none", use_transformer=False)
    rat_train, rat_test = temporal_train_test_split(rat_feat_df, test_frac=0.2)
    rat_full_res = train_and_evaluate_target(
        rat_train, rat_test, rat_cols, "vote_average", task_type="rating", sample_weight_col="vote_count"
    )
    save_trained_models(rat_full_res["models"], rat_cols, MODELS_DIR, "rating")

    # 2. Tier Classification Benchmarks (Naive Bayes, Min-Distance, SVC, MLP, kNN, DT, LogReg, RF, XGB)
    rev_clf_res = train_and_evaluate_classification(rev_train, rev_test, rev_cols, "log_revenue")
    save_trained_models(
        rev_clf_res["models"],
        rev_cols,
        MODELS_DIR,
        "revenue_clf",
        extra={"thresholds": rev_clf_res["thresholds"], "labels": rev_clf_res["labels"]},
    )

    rat_clf_res = train_and_evaluate_classification(rat_train, rat_test, rat_cols, "vote_average")
    save_trained_models(
        rat_clf_res["models"],
        rat_cols,
        MODELS_DIR,
        "rating_clf",
        extra={"thresholds": rat_clf_res["thresholds"], "labels": rat_clf_res["labels"]},
    )

    # 3. Unsupervised K-Means Market Segmentation on Revenue Dataset
    kmeans_res = evaluate_kmeans_clustering(rev_train, rev_cols, "log_revenue")

    # 4. Scraped Social Subset Ablation (None vs Raw vs Noise-Filtered)
    trailer_dir = CACHE_DIR / "trailers"
    scraped_ids = {int(p.stem) for p in trailer_dir.glob("*.json")} if trailer_dir.exists() else set()
    ablation_results = {"revenue": {}, "rating": {}}

    if len(scraped_ids) >= 15:
        rev_sub = rev_full[rev_full["id"].isin(scraped_ids)].copy()
        rat_sub = rat_full[rat_full["id"].isin(scraped_ids)].copy()

        for mode in ("none", "raw", "filtered"):
            if len(rev_sub) >= 10:
                f_df, cols = build_feature_matrix(rev_sub, social_mode=mode, use_transformer=use_transformer)
                tr, te = temporal_train_test_split(f_df, test_frac=0.25)
                res = train_and_evaluate_target(tr, te, cols, "log_revenue", task_type="revenue")
                ablation_results["revenue"][mode] = res["metrics"].get("stacking", res["metrics"]["ensemble"])

            if len(rat_sub) >= 10:
                f_df, cols = build_feature_matrix(rat_sub, social_mode=mode, use_transformer=use_transformer)
                tr, te = temporal_train_test_split(f_df, test_frac=0.25)
                res = train_and_evaluate_target(
                    tr, te, cols, "vote_average", task_type="rating", sample_weight_col="vote_count"
                )
                ablation_results["rating"][mode] = res["metrics"].get("stacking", res["metrics"]["ensemble"])

    summary = {
        "full_tmdb_revenue": rev_full_res["metrics"],
        "full_tmdb_revenue_by_tier": rev_full_res["tier_metrics"],
        "full_tmdb_rating": rat_full_res["metrics"],
        "full_tmdb_rating_by_tier": rat_full_res["tier_metrics"],
        "classification_revenue_tier": rev_clf_res["metrics"],
        "classification_revenue_thresholds": rev_clf_res["thresholds"],
        "classification_rating_tier": rat_clf_res["metrics"],
        "classification_rating_thresholds": rat_clf_res["thresholds"],
        "kmeans_segmentation": kmeans_res,
        "scraped_movies_count": len(scraped_ids),
        "social_ablation": ablation_results,
    }
    (REPORTS_DIR / "model_evaluation.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    chart_paths = generate_all_charts(summary, REPORTS_DIR / "charts")

    md = ["# Model Evaluation & Ablation Report", ""]
    if chart_paths:
        md.append("## Comparison Charts")
        for cp in chart_paths:
            md.append(f"![{cp.stem}](charts/{cp.name})")
        md.append("")

    md.extend(_format_metrics_table(f"Full Non-Hindi Revenue Regression (log1p, n_train={len(rev_train)}, n_test={len(rev_test)})", rev_full_res["metrics"]))
    md.extend(_format_metrics_table("Full Non-Hindi Revenue by Language Tier (Primary Ensemble)", rev_full_res["tier_metrics"]))
    md.extend(_format_metrics_table(f"Full Non-Hindi Rating Regression (votes>=10, n_train={len(rat_train)}, n_test={len(rat_test)})", rat_full_res["metrics"]))
    md.extend(_format_metrics_table("Full Non-Hindi Rating by Language Tier (Primary Ensemble)", rat_full_res["tier_metrics"]))
    md.extend(_format_metrics_table("Revenue Tier Classification (Low / Medium / High)", rev_clf_res["metrics"]))
    md.extend(_format_metrics_table("Rating Tier Classification (Low / Medium / High)", rat_clf_res["metrics"]))

    md.extend([
        f"### K-Means Market Segmentation (Best K={kmeans_res['best_k']}, Silhouette={kmeans_res['best_silhouette']})",
        "| Cluster | Movies | Mean log1p(Revenue) | Median Budget (USD) |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for p in kmeans_res["cluster_profiles"]:
        md.append(f"| C{p['cluster']} | {p['count']} | {p['mean_target']} | ${p['median_budget']:,.0f} |")
    md.append("")

    if ablation_results["revenue"]:
        md.extend(_format_metrics_table(f"Ablation: Revenue on Scraped Trailers (n={len(rev_sub)})", ablation_results["revenue"]))
    if ablation_results["rating"]:
        md.extend(_format_metrics_table(f"Ablation: Rating on Scraped Trailers (n={len(rat_sub)})", ablation_results["rating"]))

    (REPORTS_DIR / "model_evaluation.md").write_text("\n".join(md), encoding="utf-8")
    print("Saved evaluation report to reports/model_evaluation.md")


if __name__ == "__main__":
    use_tf = "--fast" not in sys.argv
    main(use_transformer=use_tf)
