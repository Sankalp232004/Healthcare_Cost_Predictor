from __future__ import annotations

from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

from healthcare_cost.data import generate_inpatient_dataset, validate_schema
from healthcare_cost.evaluation import (
    compute_feature_importance,
    compute_prediction_interval_coverage,
    compute_regression_metrics,
    estimate_los_savings_simulation,
    subgroup_error_audit,
)
from healthcare_cost.features import FEATURE_COLUMNS, TARGET_COLUMN
from healthcare_cost.modeling import benchmark_models_cv
from healthcare_cost.plotting import save_all_figures
from healthcare_cost.reporting import write_metrics_json, write_model_card


def run_analysis(
    output_dir: Path | None = None,
    n_rows: int = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full inpatient cost modeling, audit, plotting, and reporting workflow."""
    out = output_dir or (Path(__file__).resolve().parents[2] / "reports")
    df = generate_inpatient_dataset(n_rows=n_rows, seed=seed, inject_missing=True)
    validate_schema(df)

    train_df, test_df = train_test_split(df, test_size=0.20, random_state=seed)
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy()
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].to_numpy()

    cv_results, candidates = benchmark_models_cv(X_train, y_train, n_splits=5, random_state=seed)
    best_name = min(cv_results.items(), key=lambda item: item[1]["cv_rmse_mean"])[0]
    champion = candidates[best_name]
    champion.fit(X_train, y_train)

    y_train_pred = champion.predict(X_train)
    y_test_pred = champion.predict(X_test)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)
    pi_metrics = compute_prediction_interval_coverage(y_train - y_train_pred, y_test, y_test_pred, alpha=0.10)

    diag_audit = subgroup_error_audit(test_df, y_test, y_test_pred, "Diagnosis")
    payer_audit = subgroup_error_audit(test_df, y_test, y_test_pred, "PayerType")
    age_audit = subgroup_error_audit(test_df, y_test, y_test_pred, "AgeGroup")

    importances = compute_feature_importance(champion, X_test, y_test, seed=seed)
    los_sim = estimate_los_savings_simulation(champion, test_df, reduction_days=1)

    save_all_figures(df, cv_results, y_test, y_test_pred, importances, diag_audit, out / "figures")

    payload: dict[str, Any] = {
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "seed": seed,
            "missing_age_count": int(df["Age"].isna().sum()),
            "missing_payer_count": int(df["PayerType"].isna().sum()),
            "mean_total_charges": round(float(df["TotalCharges"].mean()), 2),
            "median_total_charges": round(float(df["TotalCharges"].median()), 2),
        },
        "cv_results": cv_results,
        "best_model": best_name,
        "test_metrics": test_metrics,
        "prediction_interval": pi_metrics,
        "feature_importance": importances,
        "subgroup_audit": {
            "diagnosis": diag_audit,
            "payer_type": payer_audit,
            "age_group": age_audit,
        },
        "los_savings_simulation": los_sim,
    }
    write_metrics_json(payload, out / "metrics.json")
    write_model_card(payload, out / "model_card.md")
    return payload


if __name__ == "__main__":
    summary = run_analysis()
    print(f"Champion: {summary['best_model']} | Test RMSE: ${summary['test_metrics']['rmse']:,.2f} | R²: {summary['test_metrics']['r2']:.4f}")
