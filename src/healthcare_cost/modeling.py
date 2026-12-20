from __future__ import annotations

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

from healthcare_cost.features import build_preprocessor


def build_model_candidates(random_state: int = 42) -> dict[str, Pipeline | TransformedTargetRegressor]:
    """Return candidate regression pipelines spanning naive, interpretable, and ensemble families."""
    return {
        "dummy_median": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                ("reg", DummyRegressor(strategy="median")),
            ]
        ),
        "ridge_linear": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=True)),
                ("reg", Ridge(alpha=10.0)),
            ]
        ),
        "ridge_log_target": TransformedTargetRegressor(
            regressor=Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=True)),
                    ("reg", Ridge(alpha=5.0)),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "random_forest": Pipeline(
            steps=[
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=16,
                        min_samples_leaf=8,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting_log": TransformedTargetRegressor(
            regressor=Pipeline(
                steps=[
                    ("prep", build_preprocessor(scale_numeric=False)),
                    (
                        "reg",
                        HistGradientBoostingRegressor(
                            max_iter=220,
                            learning_rate=0.06,
                            max_depth=8,
                            min_samples_leaf=25,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }


def benchmark_models_cv(
    X_train,
    y_train,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, dict[str, float]], dict[str, object]]:
    """Run K-fold cross-validation across all model candidates and return CV summaries."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "mape": "neg_mean_absolute_percentage_error",
        "r2": "r2",
    }

    candidates = build_model_candidates(random_state=random_state)
    results: dict[str, dict[str, float]] = {}

    for name, model in candidates.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        results[name] = {
            "cv_rmse_mean": round(float(-scores["test_rmse"].mean()), 2),
            "cv_rmse_std": round(float(scores["test_rmse"].std()), 2),
            "cv_mae_mean": round(float(-scores["test_mae"].mean()), 2),
            "cv_mape_mean": round(float(-scores["test_mape"].mean() * 100.0), 2),
            "cv_r2_mean": round(float(scores["test_r2"].mean()), 4),
        }

    return results, candidates
