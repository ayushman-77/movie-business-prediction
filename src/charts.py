"""Generate regression, classification, tier, ablation, and clustering comparison charts."""

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DISPLAY_NAMES = {
    "poly_ridge": "Poly + Ridge",
    "svr_linear": "SVR (Linear)",
    "svr_poly": "SVR (Poly)",
    "svr_rbf": "SVR (RBF)",
    "mlp": "MLP",
    "knn": "kNN",
    "decision_tree": "Decision Tree",
    "ridge": "Ridge",
    "elastic_net": "ElasticNet",
    "random_forest": "Random Forest",
    "extra_trees": "Extra Trees",
    "hist_gbr": "HistGBR",
    "xgboost": "XGBoost",
    "stacking": "Stacking",
    "ensemble": "Blended Ensemble",
    "gaussian_nb": "Gaussian NB",
    "min_distance": "Minimum Distance",
    "poly_logreg": "Poly + LogReg",
    "svc_rbf": "SVC (RBF)",
    "mlp_clf": "MLP",
    "knn_clf": "kNN",
    "decision_tree_clf": "Decision Tree",
    "logreg": "Logistic Regression",
    "random_forest_clf": "Random Forest",
    "xgboost_clf": "XGBoost",
}


def _color_for(model_name: str) -> str:
    if model_name in ("stacking", "ensemble"):
        return "#54A24B"
    return "#4C78A8"


def _barh_panel(
    ax: plt.Axes,
    names: List[str],
    values: List[float],
    title: str,
    xlabel: str,
    fmt: str = "{:.3f}",
) -> None:
    y = np.arange(len(names))
    colors = [_color_for(n) for n in names]
    labels = [DISPLAY_NAMES.get(n, n) for n in names]
    bars = ax.barh(y, values, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.axvline(0, color="#666666", linewidth=0.7, linestyle="--")
    ax.grid(axis="x", alpha=0.25)

    xmin, xmax = ax.get_xlim()
    span = max(xmax - xmin, 0.1)
    ax.set_xlim(xmin - 0.05 * span, xmax + 0.18 * span)

    for bar, val in zip(bars, values):
        ha = "left" if val >= 0 else "right"
        offset = 4 if val >= 0 else -4
        ax.annotate(
            fmt.format(val),
            xy=(val, bar.get_y() + bar.get_height() / 2.0),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8,
        )


def plot_regression_comparison(summary: Dict[str, Any], out_path: Path) -> Path:
    """Horizontal bar comparison of all regression models for Revenue and Rating."""
    rev = summary.get("full_tmdb_revenue", {})
    rat = summary.get("full_tmdb_rating", {})

    rev_sorted = sorted(rev.keys(), key=lambda m: rev[m]["rmse_log"])
    rat_sorted = sorted(rat.keys(), key=lambda m: rat[m]["rmse"])

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("Regression Model Comparison", fontsize=14, fontweight="bold")

    _barh_panel(axes[0, 0], rev_sorted, [rev[m]["rmse_log"] for m in rev_sorted], "Revenue: RMSE (log1p, lower is better)", "RMSE (log)")
    _barh_panel(axes[0, 1], rev_sorted, [rev[m]["r2_log"] for m in rev_sorted], "Revenue: R² (log1p, higher is better)", "R² (log)")
    _barh_panel(axes[1, 0], rat_sorted, [rat[m]["rmse"] for m in rat_sorted], "Rating: RMSE (lower is better)", "RMSE")
    _barh_panel(axes[1, 1], rat_sorted, [rat[m]["spearman_r"] for m in rat_sorted], "Rating: Spearman r (higher is better)", "Spearman r")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_classification_comparison(summary: Dict[str, Any], out_path: Path) -> Path:
    """Horizontal bar comparison of all tier classifiers for Revenue & Rating."""
    rev_c = summary.get("classification_revenue_tier", {})
    rat_c = summary.get("classification_rating_tier", {})

    rev_sorted = sorted(rev_c.keys(), key=lambda m: rev_c[m]["macro_f1"], reverse=True)
    rat_sorted = sorted(rat_c.keys(), key=lambda m: rat_c[m]["macro_f1"], reverse=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.suptitle("Tier Classification Comparison (Low / Medium / High)", fontsize=14, fontweight="bold")

    _barh_panel(axes[0, 0], rev_sorted, [rev_c[m]["accuracy"] for m in rev_sorted], "Revenue Tier: Accuracy (higher is better)", "Accuracy")
    _barh_panel(axes[0, 1], rev_sorted, [rev_c[m]["macro_f1"] for m in rev_sorted], "Revenue Tier: Macro-F1 (higher is better)", "Macro-F1")
    _barh_panel(axes[1, 0], rat_sorted, [rat_c[m]["accuracy"] for m in rat_sorted], "Rating Tier: Accuracy (higher is better)", "Accuracy")
    _barh_panel(axes[1, 1], rat_sorted, [rat_c[m]["macro_f1"] for m in rat_sorted], "Rating Tier: Macro-F1 (higher is better)", "Macro-F1")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tier_comparison(summary: Dict[str, Any], out_path: Path) -> Path:
    """Plot primary ensemble performance across Indian language tiers."""
    rev_tier = summary.get("full_tmdb_revenue_by_tier", {})
    rat_tier = summary.get("full_tmdb_rating_by_tier", {})
    tiers = sorted(set(rev_tier.keys()) | set(rat_tier.keys()))
    x = np.arange(len(tiers))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("Ensemble Performance by Indian Language Tier", fontsize=13, fontweight="bold")

    rev_vals = [rev_tier.get(t, {}).get("r2_log", 0.0) for t in tiers]
    b1 = axes[0].bar(x, rev_vals, color="#4C78A8", edgecolor="#222222", linewidth=0.6)
    axes[0].set_title("Revenue R² (log1p) by Tier")
    axes[0].set_ylabel("R² (log)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{t}\n(n={rev_tier.get(t, {}).get('n_test', 0)})" for t in tiers])
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_ylim(min(0.0, min(rev_vals)) * 1.15, max(rev_vals + [0.1]) * 1.2)
    for bar in b1:
        axes[0].annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)

    rat_vals = [rat_tier.get(t, {}).get("rmse", 0.0) for t in tiers]
    b2 = axes[1].bar(x, rat_vals, color="#F58518", edgecolor="#222222", linewidth=0.6)
    axes[1].set_title("Rating RMSE by Tier (lower is better)")
    axes[1].set_ylabel("RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{t}\n(n={rat_tier.get(t, {}).get('n_test', 0)})" for t in tiers])
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_ylim(0, max(rat_vals + [0.1]) * 1.2)
    for bar in b2:
        axes[1].annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ablation_comparison(summary: Dict[str, Any], out_path: Path) -> Path:
    """Plot social-feature ablation (none vs raw vs filtered) on scraped trailers."""
    ablation = summary.get("social_ablation", {})
    rev_ab = ablation.get("revenue", {})
    rat_ab = ablation.get("rating", {})

    if not rev_ab and not rat_ab:
        return out_path

    # Plot only the tasks that have non-empty ablation results
    panels = []
    if rev_ab:
        modes_rev = [m for m in ("none", "raw", "filtered") if m in rev_ab]
        panels.append((modes_rev, [rev_ab[m]["rmse_log"] for m in modes_rev], "Revenue: RMSE (log1p, lower is better)", "RMSE (log)"))
        panels.append((modes_rev, [rev_ab[m]["mae_log"] for m in modes_rev], "Revenue: MAE (log1p, lower is better)", "MAE (log)"))
    if rat_ab:
        modes_rat = [m for m in ("none", "raw", "filtered") if m in rat_ab]
        panels.append((modes_rat, [rat_ab[m]["rmse"] for m in modes_rat], "Rating: RMSE (lower is better)", "RMSE"))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.3))
    if len(panels) == 1:
        axes = [axes]
    fig.suptitle(
        f"Social Feature Ablation on Scraped Trailers (n={summary.get('scraped_movies_count', 0)})",
        fontsize=13,
        fontweight="bold",
    )

    for ax, (modes, vals, title, ylabel) in zip(axes, panels):
        x = np.arange(len(modes))
        bars = ax.bar(x, vals, color=["#888888", "#E45756", "#54A24B"][: len(modes)], edgecolor="#222222", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(modes)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, max(vals + [0.1]) * 1.2)
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8.5,
            )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_kmeans_clusters(summary: Dict[str, Any], out_path: Path) -> Path:
    """Plot K-means silhouette score by K and cluster mean log-revenue profile."""
    km = summary.get("kmeans_segmentation", {})
    sil = km.get("silhouette_by_k", {})
    profiles = km.get("cluster_profiles", [])
    if not sil or not profiles:
        return out_path

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.suptitle(f"K-Means Market Segmentation (Best K={km.get('best_k')})", fontsize=13, fontweight="bold")

    ks = [int(k) for k in sil.keys()]
    vals = [sil[str(k)] for k in ks]
    axes[0].plot(ks, vals, marker="o", linewidth=2, color="#4C78A8")
    axes[0].set_title("Silhouette Score vs Number of Clusters K")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].grid(alpha=0.25)

    cids = [f"C{p['cluster']}\n(n={p['count']})" for p in profiles]
    cmeans = [p["mean_target"] for p in profiles]
    bars = axes[1].bar(np.arange(len(cids)), cmeans, color="#54A24B", edgecolor="#222222", linewidth=0.6)
    axes[1].set_title("Mean log1p(Revenue) per Cluster")
    axes[1].set_xticks(np.arange(len(cids)))
    axes[1].set_xticklabels(cids)
    axes[1].set_ylabel("Mean log1p(Revenue)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_ylim(0, max(cmeans + [1.0]) * 1.18)
    for bar in bars:
        axes[1].annotate(f"{bar.get_height():.2f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_all_charts(summary: Dict[str, Any], charts_dir: Path) -> List[Path]:
    """Generate all comparison charts and return their file paths."""
    generated: List[Path] = []
    if summary.get("full_tmdb_revenue") and summary.get("full_tmdb_rating"):
        generated.append(plot_regression_comparison(summary, charts_dir / "regression_model_comparison.png"))
    if summary.get("classification_revenue_tier") and summary.get("classification_rating_tier"):
        generated.append(plot_classification_comparison(summary, charts_dir / "classification_model_comparison.png"))
    if summary.get("full_tmdb_revenue_by_tier") or summary.get("full_tmdb_rating_by_tier"):
        generated.append(plot_tier_comparison(summary, charts_dir / "tier_comparison.png"))
    ab = summary.get("social_ablation", {})
    if ab.get("revenue") or ab.get("rating"):
        generated.append(plot_ablation_comparison(summary, charts_dir / "ablation_comparison.png"))
    km = summary.get("kmeans_segmentation", {})
    if km.get("silhouette_by_k") and km.get("cluster_profiles"):
        generated.append(plot_kmeans_clusters(summary, charts_dir / "kmeans_clusters.png"))
    return generated


def main() -> None:
    from src.config import REPORTS_DIR

    eval_json = REPORTS_DIR / "model_evaluation.json"
    summary = json.loads(eval_json.read_text(encoding="utf-8"))
    paths = generate_all_charts(summary, REPORTS_DIR / "charts")
    for p in paths:
        print(f"Generated chart: {p}")


if __name__ == "__main__":
    main()
