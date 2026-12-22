"""End-to-end tests for regression, classification, clustering, ensembling, and persistence."""

import numpy as np
import pandas as pd

from src.models import (
    evaluate_kmeans_clustering,
    evaluate_rating_predictions,
    evaluate_revenue_predictions,
    save_trained_models,
    temporal_train_test_split,
    train_and_evaluate_classification,
    train_and_evaluate_target,
)

EXPECTED_REGRESSORS = (
    "poly_ridge",
    "svr_linear",
    "svr_poly",
    "svr_rbf",
    "mlp",
    "knn",
    "decision_tree",
    "ridge",
    "elastic_net",
    "random_forest",
    "extra_trees",
    "hist_gbr",
    "xgboost",
    "stacking",
    "ensemble",
)

EXPECTED_CLASSIFIERS = (
    "gaussian_nb",
    "min_distance",
    "poly_logreg",
    "svc_rbf",
    "mlp_clf",
    "knn_clf",
    "decision_tree_clf",
    "logreg",
    "random_forest_clf",
    "xgboost_clf",
)


def _make_synthetic_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "id": np.arange(n),
        "release_date_dt": pd.date_range("2018-01-01", periods=n, freq="15D"),
        "language_tier": ["Tier_1_South"] * (n // 2) + ["Tier_2_Mid"] * (n - n // 2),
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "budget": rng.integers(100_000, 5_000_000, size=n),
        "vote_count": rng.integers(15, 500, size=n),
    })
    df["log_revenue"] = 12.0 + 1.2 * df["f1"] - 0.5 * df["f2"] + rng.normal(0, 0.3, size=n)
    df["vote_average"] = np.clip(6.5 + 0.6 * df["f1"] + rng.normal(0, 0.2, size=n), 1.0, 10.0)
    return df


def test_regression_and_persistence(tmp_path):
    df = _make_synthetic_df(80)
    train_df, test_df = temporal_train_test_split(df, test_frac=0.25)

    rev_res = train_and_evaluate_target(train_df, test_df, ["f1", "f2"], "log_revenue", task_type="revenue")
    for model_name in EXPECTED_REGRESSORS:
        assert model_name in rev_res["metrics"]
        m = rev_res["metrics"][model_name]
        assert {"rmse_log", "mae_log", "r2_log", "mdape_pct"} <= set(m.keys())
        assert np.isfinite(m["rmse_log"]) and m["rmse_log"] >= 0.0

    rat_res = train_and_evaluate_target(
        train_df, test_df, ["f1", "f2"], "vote_average", task_type="rating", sample_weight_col="vote_count"
    )
    for model_name in EXPECTED_REGRESSORS:
        assert model_name in rat_res["metrics"]
        m = rat_res["metrics"][model_name]
        assert {"rmse", "mae", "r2", "spearman_r"} <= set(m.keys())
        assert 0.0 <= m["rmse"] <= 5.0

    bundle_path = save_trained_models(rev_res["models"], ["f1", "f2"], tmp_path, "revenue")
    assert bundle_path.exists()


def test_classification_and_kmeans():
    df = _make_synthetic_df(80)
    train_df, test_df = temporal_train_test_split(df, test_frac=0.25)

    clf_res = train_and_evaluate_classification(train_df, test_df, ["f1", "f2"], "log_revenue")
    for model_name in EXPECTED_CLASSIFIERS:
        assert model_name in clf_res["metrics"]
        m = clf_res["metrics"][model_name]
        assert {"accuracy", "macro_f1", "roc_auc"} <= set(m.keys())
        assert 0.0 <= m["accuracy"] <= 1.0

    km_res = evaluate_kmeans_clustering(train_df, ["f1", "f2"], "log_revenue")
    assert km_res["best_k"] in (2, 3, 4, 5, 6)
    assert len(km_res["cluster_profiles"]) == km_res["best_k"]


def test_metric_helpers():
    rev_m = evaluate_revenue_predictions(np.array([10.0, 12.0]), np.array([10.0, 12.0]))
    assert rev_m["rmse_log"] == 0.0
    assert rev_m["mdape_pct"] == 0.0

    rat_m = evaluate_rating_predictions(np.array([6.0, 7.0, 8.0]), np.array([6.0, 7.0, 8.0]))
    assert rat_m["rmse"] == 0.0
    assert rat_m["spearman_r"] == 1.0
