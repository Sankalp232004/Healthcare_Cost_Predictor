from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from healthcare_cost.data import add_reporting_buckets
from healthcare_cost.features import FEATURE_COLUMNS


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100.0), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def subgroup_error_audit(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_col: str,
) -> list[dict[str, Any]]:
    """Measure bias and forecast accuracy across clinical or operational subgroups."""
    audit_df = add_reporting_buckets(df_test.copy())
    audit_df["y_true"] = y_true
    audit_df["y_pred"] = y_pred
    audit_df["abs_err"] = np.abs(y_true - y_pred)
    audit_df["signed_err"] = y_pred - y_true

    rows: list[dict[str, Any]] = []
    for group_val, grp in audit_df.groupby(group_col, observed=True):
        if len(grp) < 10:
            continue
        mean_true = float(grp["y_true"].mean())
        mean_pred = float(grp["y_pred"].mean())
        rows.append(
            {
                "group": str(group_val),
                "n": int(len(grp)),
                "mean_actual": round(mean_true, 2),
                "mean_predicted": round(mean_pred, 2),
                "mae": round(float(grp["abs_err"].mean()), 2),
                "mape_pct": round(float(mean_absolute_percentage_error(grp["y_true"], grp["y_pred"]) * 100.0), 2),
                "bias_pct": round(((mean_pred - mean_true) / max(mean_true, 1.0)) * 100.0, 2),
            }
        )
    return sorted(rows, key=lambda r: r["mean_actual"], reverse=True)


def compute_feature_importance(model: object, X_test: pd.DataFrame, y_test: np.ndarray, seed: int = 42) -> list[dict[str, Any]]:
    """Compute permutation importance on held-out raw input columns."""
    sample_n = min(len(X_test), 4000)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_test), size=sample_n, replace=False)
    perm = permutation_importance(
        model,
        X_test.iloc[idx][FEATURE_COLUMNS],
        np.asarray(y_test)[idx],
        n_repeats=6,
        random_state=seed,
        scoring="r2",
    )
    rows = [
        {
            "feature": col,
            "importance_mean": round(float(mean), 4),
            "importance_std": round(float(std), 4),
        }
        for col, mean, std in zip(FEATURE_COLUMNS, perm.importances_mean, perm.importances_std, strict=True)
    ]
    return sorted(rows, key=lambda r: r["importance_mean"], reverse=True)


def estimate_los_savings_simulation(
    model: object,
    df_test: pd.DataFrame,
    reduction_days: int = 1,
    target_diagnoses: tuple[str, ...] = ("Heart Failure", "Stroke", "Hip Replacement"),
) -> dict[str, Any]:
    """Estimate counterfactual cost savings from reducing LOS by ``reduction_days`` on eligible stays.

    Results are illustrative model-based counterfactuals on synthetic data, not realized savings.
    """
    eligible = df_test[df_test["Diagnosis"].isin(target_diagnoses) & (df_test["LengthOfStay"] > reduction_days)].copy()
    baseline = model.predict(eligible[FEATURE_COLUMNS])
    reduced = eligible.copy()
    reduced["LengthOfStay"] = np.maximum(1, reduced["LengthOfStay"] - reduction_days)
    scenario = model.predict(reduced[FEATURE_COLUMNS])

    deltas = np.maximum(0.0, baseline - scenario)
    per_diagnosis: list[dict[str, Any]] = []
    for diag in target_diagnoses:
        mask = eligible["Diagnosis"].to_numpy() == diag
        if mask.sum() == 0:
            continue
        per_diagnosis.append(
            {
                "diagnosis": diag,
                "eligible_stays": int(mask.sum()),
                "avg_saving_per_stay": round(float(deltas[mask].mean()), 2),
                "total_test_cohort_saving": round(float(deltas[mask].sum()), 2),
            }
        )

    total_baseline = float(baseline.sum())
    total_saving = float(deltas.sum())
    return {
        "reduction_days": reduction_days,
        "eligible_stays_in_test": int(len(eligible)),
        "avg_saving_per_stay": round(float(deltas.mean()), 2) if len(deltas) else 0.0,
        "total_saving_test_cohort": round(total_saving, 2),
        "saving_pct_of_eligible_spend": round((total_saving / max(total_baseline, 1.0)) * 100.0, 2),
        "annualized_per_10k_eligible_stays": round(float(deltas.mean() * 10_000), 2) if len(deltas) else 0.0,
        "by_diagnosis": per_diagnosis,
    }


def compute_prediction_interval_coverage(
    y_train_resid: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Compute empirical residual-quantile interval width and coverage on test stays."""
    q_low = float(np.quantile(y_train_resid, alpha / 2.0))
    q_high = float(np.quantile(y_train_resid, 1.0 - alpha / 2.0))
    lower = y_pred + q_low
    upper = y_pred + q_high
    coverage = float(((y_test >= lower) & (y_test <= upper)).mean())
    return {
        "target_coverage_pct": round((1.0 - alpha) * 100.0, 1),
        "empirical_coverage_pct": round(coverage * 100.0, 2),
        "avg_interval_width": round(float((upper - lower).mean()), 2),
    }
