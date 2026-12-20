from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_metrics_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_model_card(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    best_name = payload["best_model"]
    test_m = payload["test_metrics"]
    pi = payload["prediction_interval"]
    sim = payload["los_savings_simulation"]

    lines = [
        "# Model Card — Inpatient Healthcare Cost Predictor",
        "",
        "## Intended Use",
        "Operational hospital budgeting, DRG/diagnosis cost-driver analysis, and counterfactual length-of-stay scenario modeling. **Not approved for individual patient billing, underwriting, or clinical triage decisions.**",
        "",
        "## Data Provenance",
        f"- **Source:** Deterministic synthetic inpatient dataset (`seed={payload['dataset']['seed']}`)",
        f"- **Volume:** {payload['dataset']['rows']:,} encounters ({payload['dataset']['train_rows']:,} train / {payload['dataset']['test_rows']:,} held-out test)",
        "- **Missingness handling:** Median (numeric) and mode (categorical) imputers fit strictly inside scikit-learn `Pipeline` objects on training folds only.",
        "",
        "## Selected Model",
        f"- **Champion Model:** `{best_name}`",
        f"- **Test R²:** {test_m['r2']:.4f}",
        f"- **Test RMSE:** ${test_m['rmse']:,.2f}",
        f"- **Test MAE:** ${test_m['mae']:,.2f}",
        f"- **Test MAPE:** {test_m['mape_pct']:.2f}%",
        f"- **90% Residual-Quantile Interval Coverage:** {pi['empirical_coverage_pct']:.2f}% (avg width ${pi['avg_interval_width']:,.2f})",
        "",
        "## Cross-Validation Summary (5-Fold)",
        "",
        "| Model | CV RMSE (USD) | CV MAE (USD) | CV MAPE (%) | CV R² |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name, vals in payload["cv_results"].items():
        lines.append(
            f"| `{model_name}` | ${vals['cv_rmse_mean']:,.2f} ± {vals['cv_rmse_std']:,.0f} | "
            f"${vals['cv_mae_mean']:,.2f} | {vals['cv_mape_mean']:.2f}% | {vals['cv_r2_mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Subgroup Error Audit (Diagnosis)",
            "",
            "| Diagnosis | Test n | Mean Actual | Mean Pred | MAPE (%) | Bias (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["subgroup_audit"]["diagnosis"]:
        lines.append(
            f"| {row['group']} | {row['n']:,} | ${row['mean_actual']:,.2f} | "
            f"${row['mean_predicted']:,.2f} | {row['mape_pct']:.2f}% | {row['bias_pct']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Counterfactual 1-Day LOS Reduction Simulation",
            f"- **Eligible stays in test split:** {sim['eligible_stays_in_test']:,} (Heart Failure, Stroke, Hip Replacement with LOS > 1)",
            f"- **Avg modeled charge delta / stay:** ${sim['avg_saving_per_stay']:,.2f}",
            f"- **Modeled spend reduction:** {sim['saving_pct_of_eligible_spend']:.2f}% of eligible cohort spend",
            f"- **Illustrative impact per 10,000 eligible stays:** ${sim['annualized_per_10k_eligible_stays']:,.0f}",
            "",
            "## Limitations & Governance",
            "1. **Synthetic data:** Absolute dollar figures and savings multipliers are illustrative and must be recalibrated on real hospital chargemaster / claims extracts before operational use.",
            "2. **Confounding:** Counterfactual LOS reduction assumes discharge readiness without raising 30-day readmission cost or shifting acuity downstream.",
            "3. **Drift monitoring:** Retrain quarterly and monitor subgroup MAPE / bias across payer mix, hospital tiers, and rare high-cost outliers.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
