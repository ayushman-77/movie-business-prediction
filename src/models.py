"""Model training, classification, clustering, ensembling, and evaluation."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestCentroid
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

TIER_LABELS = ("Low", "Medium", "High")


def temporal_train_test_split(
    df: pd.DataFrame,
    test_frac: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically by release_date_dt (oldest train, newest test)."""
    ordered = df.sort_values(["release_date_dt", "id"], kind="mergesort").reset_index(drop=True)
    split_idx = max(1, int(len(ordered) * (1.0 - test_frac)))
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def _scaled_pipe(estimator: Any) -> Pipeline:
    """Wrap an estimator with median imputation and feature standardization."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def _build_regressors(n_train: int = 100, random_state: int = 42) -> Dict[str, Any]:
    """Instantiate regression models and ensembles."""
    k_neighbors = min(11, max(1, n_train // 4))
    use_early_stop = n_train >= 40

    base_models: Dict[str, Any] = {
        "poly_ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", Ridge(alpha=100.0)),
        ]),
        "svr_linear": _scaled_pipe(SVR(kernel="linear", C=1.0)),
        "svr_poly": _scaled_pipe(SVR(kernel="poly", degree=2, C=1.0)),
        "svr_rbf": _scaled_pipe(SVR(kernel="rbf", C=2.0)),
        "mlp": _scaled_pipe(
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                early_stopping=use_early_stop,
                random_state=random_state,
            )
        ),
        "knn": _scaled_pipe(KNeighborsRegressor(n_neighbors=k_neighbors, weights="distance")),
        "decision_tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=random_state)),
        ]),
        "ridge": _scaled_pipe(Ridge(alpha=10.0)),
        "elastic_net": _scaled_pipe(ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=2000, random_state=random_state)),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=random_state, n_jobs=1)),
        ]),
        "extra_trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=random_state, n_jobs=1)),
        ]),
        "hist_gbr": HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=5,
            random_state=random_state,
        ),
        "xgboost": XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        ),
    }

    if n_train >= 15:
        cv_folds = min(5, max(2, n_train // 10))
        base_models["stacking"] = StackingRegressor(
            estimators=[
                ("ridge", _scaled_pipe(Ridge(alpha=10.0))),
                ("svr_rbf", _scaled_pipe(SVR(kernel="rbf", C=2.0))),
                ("mlp", _scaled_pipe(MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=use_early_stop, random_state=random_state))),
                ("hist_gbr", HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=5, random_state=random_state)),
                ("xgboost", XGBRegressor(n_estimators=250, learning_rate=0.05, max_depth=5, subsample=0.85, colsample_bytree=0.85, random_state=random_state, n_jobs=1, verbosity=0)),
            ],
            final_estimator=RidgeCV(),
            cv=cv_folds,
            n_jobs=1,
        )

    return base_models


def _build_classifiers(n_train: int = 100, random_state: int = 42) -> Dict[str, Any]:
    """Instantiate tier classification models."""
    k_neighbors = min(11, max(1, n_train // 4))
    use_early_stop = n_train >= 40

    return {
        "gaussian_nb": _scaled_pipe(GaussianNB(var_smoothing=1e-3)),
        "min_distance": _scaled_pipe(NearestCentroid()),
        "poly_logreg": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LogisticRegression(C=0.2, max_iter=1000, random_state=random_state)),
        ]),
        "svc_rbf": _scaled_pipe(SVC(kernel="rbf", C=1.5, probability=True, random_state=random_state)),
        "mlp_clf": _scaled_pipe(
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=500,
                early_stopping=use_early_stop,
                random_state=random_state,
            )
        ),
        "knn_clf": _scaled_pipe(KNeighborsClassifier(n_neighbors=k_neighbors, weights="distance")),
        "decision_tree_clf": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=random_state)),
        ]),
        "logreg": _scaled_pipe(LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)),
        "random_forest_clf": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=random_state, n_jobs=1)),
        ]),
        "xgboost_clf": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=1,
            eval_metric="mlogloss",
            verbosity=0,
        ),
    }


def evaluate_revenue_predictions(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> Dict[str, float]:
    """Compute log-space RMSE/MAE/R2 and real-space MdAPE for revenue."""
    rmse_log = float(np.sqrt(mean_squared_error(y_true_log, y_pred_log)))
    mae_log = float(mean_absolute_error(y_true_log, y_pred_log))
    r2_log = float(r2_score(y_true_log, y_pred_log)) if len(y_true_log) > 1 else 0.0

    y_true_raw = np.expm1(y_true_log)
    y_pred_raw = np.maximum(0.0, np.expm1(y_pred_log))
    ape = np.abs(y_true_raw - y_pred_raw) / np.maximum(y_true_raw, 1.0)
    mdape = float(np.median(ape) * 100.0)

    return {
        "rmse_log": round(rmse_log, 4),
        "mae_log": round(mae_log, 4),
        "r2_log": round(r2_log, 4),
        "mdape_pct": round(mdape, 2),
    }


def evaluate_rating_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, R2, and Spearman rank correlation for ratings."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    corr = float(spearmanr(y_true, y_pred).statistic) if len(y_true) > 2 else 0.0
    if np.isnan(corr):
        corr = 0.0

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "spearman_r": round(corr, 4),
    }


def evaluate_tier_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Accuracy, Macro-F1, and OvR ROC-AUC for tier classification."""
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    auc = 0.0
    if y_proba is not None and len(np.unique(y_true)) == y_proba.shape[1]:
        try:
            auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
        except ValueError:
            auc = 0.0
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "roc_auc": round(auc, 4),
    }


def train_and_evaluate_target(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    task_type: str = "revenue",
    sample_weight_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Train all regression models + stacking/blended ensemble and evaluate on test_df."""
    X_train = np.asarray(train_df[feature_cols], dtype=np.float64)
    y_train = np.asarray(train_df[target_col], dtype=np.float64)
    X_test = np.asarray(test_df[feature_cols], dtype=np.float64)
    y_test = np.asarray(test_df[target_col], dtype=np.float64)

    weights = None
    if sample_weight_col and sample_weight_col in train_df.columns:
        weights = np.log1p(train_df[sample_weight_col].clip(lower=0.0).values)

    models = _build_regressors(n_train=len(X_train))
    preds: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    eval_fn = evaluate_revenue_predictions if task_type == "revenue" else evaluate_rating_predictions

    for name, model in models.items():
        if weights is not None and name in ("hist_gbr", "xgboost"):
            model.fit(X_train, y_train, sample_weight=weights)
        elif weights is not None and name in ("ridge", "svr_linear", "svr_poly", "svr_rbf", "elastic_net"):
            model.fit(X_train, y_train, model__sample_weight=weights)
        else:
            model.fit(X_train, y_train)

        p = model.predict(X_test)
        p = np.clip(p, 1.0, 10.0) if task_type == "rating" else np.maximum(0.0, p)

        preds[name] = p
        metrics[name] = eval_fn(y_test, p)

    # Blended ensemble combining diverse families: Ridge + SVR(RBF) + HistGBR + XGBoost
    blend_pred = (
        0.30 * preds["ridge"]
        + 0.25 * preds["svr_rbf"]
        + 0.25 * preds["hist_gbr"]
        + 0.20 * preds["xgboost"]
    )
    preds["ensemble"] = blend_pred
    metrics["ensemble"] = eval_fn(y_test, blend_pred)

    # Per-tier breakdown for the primary ensemble (stacking if available, else blended)
    primary_key = "stacking" if "stacking" in preds else "ensemble"
    primary_pred = preds[primary_key]
    tier_metrics: Dict[str, Dict[str, float]] = {}
    if "language_tier" in test_df.columns:
        for tier, idx in test_df.groupby("language_tier").groups.items():
            pos = test_df.index.get_indexer(list(idx))
            tier_metrics[tier] = eval_fn(y_test[pos], primary_pred[pos])
            tier_metrics[tier]["n_test"] = int(len(pos))

    return {
        "metrics": metrics,
        "tier_metrics": tier_metrics,
        "models": models,
        "test_predictions": primary_pred,
    }


def train_and_evaluate_classification(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
) -> Dict[str, Any]:
    """Discretize target into Low/Medium/High using train quantiles and evaluate classifiers."""
    X_train = np.asarray(train_df[feature_cols], dtype=np.float64)
    X_test = np.asarray(test_df[feature_cols], dtype=np.float64)

    y_train_raw = np.asarray(train_df[target_col], dtype=np.float64)
    y_test_raw = np.asarray(test_df[target_col], dtype=np.float64)

    q33, q67 = np.quantile(y_train_raw, [1.0 / 3.0, 2.0 / 3.0])
    if q33 == q67:
        q33, q67 = np.median(y_train_raw) - 1e-6, np.median(y_train_raw) + 1e-6

    y_train = np.digitize(y_train_raw, bins=[q33, q67])
    y_test = np.digitize(y_test_raw, bins=[q33, q67])

    models = _build_classifiers(n_train=len(X_train))
    metrics: Dict[str, Dict[str, float]] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        metrics[name] = evaluate_tier_classification(y_test, y_pred, y_proba)

    return {
        "metrics": metrics,
        "thresholds": {"low_med": round(float(q33), 4), "med_high": round(float(q67), 4)},
        "labels": list(TIER_LABELS),
        "models": models,
    }


def evaluate_kmeans_clustering(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    k_range: Tuple[int, ...] = (2, 3, 4, 5, 6),
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run K-means market segmentation, selecting optimal K via silhouette score."""
    prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_scaled = prep.fit_transform(np.asarray(df[feature_cols], dtype=np.float64))

    scores: Dict[int, float] = {}
    best_k = k_range[0]
    best_score = -1.0
    best_labels = None

    for k in k_range:
        if k >= len(X_scaled):
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        scores[int(k)] = round(sil, 4)
        if sil > best_score:
            best_score = sil
            best_k = int(k)
            best_labels = labels

    cluster_profiles: List[Dict[str, Any]] = []
    if best_labels is not None:
        tmp = df.copy()
        tmp["cluster"] = best_labels
        for cid, grp in tmp.groupby("cluster"):
            cluster_profiles.append({
                "cluster": int(cid),
                "count": int(len(grp)),
                "mean_target": round(float(grp[target_col].mean()), 4),
                "median_budget": round(float(grp["budget"].median()), 2) if "budget" in grp else 0.0,
            })

    return {
        "best_k": best_k,
        "best_silhouette": round(best_score, 4),
        "silhouette_by_k": {str(k): v for k, v in scores.items()},
        "cluster_profiles": cluster_profiles,
    }


def save_trained_models(
    models: Dict[str, Any],
    feature_cols: List[str],
    output_dir: Path,
    prefix: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Persist trained model bundle and feature list to disk with joblib."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / f"{prefix}_models.joblib"
    payload = {"models": models, "feature_cols": feature_cols}
    if extra:
        payload.update(extra)
    joblib.dump(payload, bundle_path)
    return bundle_path
