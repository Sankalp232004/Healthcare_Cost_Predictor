from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from healthcare_cost.data import add_reporting_buckets

PALETTE = ["#0f4c81", "#1d70b8", "#38bdf8", "#f59e0b", "#ef4444", "#10b981"]


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_all_figures(
    df: pd.DataFrame,
    cv_results: dict[str, dict[str, float]],
    y_test: np.ndarray,
    y_pred: np.ndarray,
    importances: list[dict[str, Any]],
    diag_audit: list[dict[str, Any]],
    out_dir: Path,
) -> list[Path]:
    """Generate and persist publication-grade analytical figures."""
    _configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    enriched = add_reporting_buckets(df)

    # 1. Charges by Diagnosis (median-ordered boxplot)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    order = enriched.groupby("Diagnosis")["TotalCharges"].median().sort_values(ascending=False).index
    sns.boxplot(
        data=enriched,
        x="TotalCharges",
        y="Diagnosis",
        order=order,
        color="#1d70b8",
        showfliers=False,
        ax=ax,
    )
    ax.set_title("Inpatient Charges Distribution by Primary Diagnosis")
    ax.set_xlabel("Total Charges (USD, synthetic)")
    ax.set_ylabel("")
    path = out_dir / "charges_by_diagnosis.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)

    # 2. LOS vs Total Charges stratified by ICU stay
    sample = enriched.sample(min(len(enriched), 4000), random_state=42)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    sns.scatterplot(
        data=sample,
        x="LengthOfStay",
        y="TotalCharges",
        hue="ICUStay",
        palette={0: "#38bdf8", 1: "#ef4444"},
        alpha=0.45,
        s=22,
        ax=ax,
    )
    ax.set_title("Length of Stay vs. Total Charges (by ICU Utilization)")
    ax.set_xlabel("Length of Stay (Days)")
    ax.set_ylabel("Total Charges (USD, synthetic)")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles, labels=["Non-ICU", "ICU Stay"], title="Care Level")
    path = out_dir / "los_vs_charges.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)

    # 3. Mean Charges by Age Group & Admission Type
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    age_order = ["18-34", "35-49", "50-64", "65-79", "80+"]
    sns.barplot(
        data=enriched,
        x="AgeGroup",
        y="TotalCharges",
        hue="AdmissionType",
        order=age_order,
        palette=["#0f4c81", "#38bdf8", "#f59e0b"],
        errorbar=None,
        ax=ax,
    )
    ax.set_title("Average Inpatient Charges by Age Cohort & Admission Type")
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Mean Total Charges (USD, synthetic)")
    path = out_dir / "cost_by_age_group.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)

    # 4. Numeric Correlation Heatmap
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    num_cols = ["Age", "Comorbidities", "LengthOfStay", "ICUStay", "TotalCharges"]
    corr = enriched[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title("Feature Correlation Matrix")
    path = out_dir / "correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)

    # 5. Model Benchmark (5-fold CV RMSE)
    bench_df = pd.DataFrame(
        [{"Model": name, "RMSE": vals["cv_rmse_mean"], "R2": vals["cv_r2_mean"]} for name, vals in cv_results.items()]
    ).sort_values("RMSE")
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=bench_df, x="RMSE", y="Model", color="#0f4c81", ax=ax)
    for idx, row in enumerate(bench_df.itertuples()):
        ax.text(row.RMSE + 250, idx, f"${row.RMSE:,.0f}  (R²={row.R2:.3f})", va="center", fontsize=9)
    ax.set_xlim(0, bench_df["RMSE"].max() * 1.28)
    ax.set_title("5-Fold Cross-Validation RMSE Across Candidate Models")
    ax.set_xlabel("RMSE (USD, lower is better)")
    ax.set_ylabel("")
    path = out_dir / "model_benchmark_rmse.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)

    # 6. Permutation Feature Importance
    imp_df = pd.DataFrame(importances).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.barh(imp_df["feature"], imp_df["importance_mean"], xerr=imp_df["importance_std"], color="#1d70b8", capsize=3)
    ax.set_title("Held-Out Permutation Feature Importance (Δ R²)")
    ax.set_xlabel("Mean R² Drop When Feature Is Permuted")
    path = out_dir / "feature_importance.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)

    # 7. Residuals & Calibration Diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    sub = np.random.default_rng(42).choice(len(y_test), size=min(len(y_test), 3000), replace=False)
    yt = np.asarray(y_test)[sub]
    yp = np.asarray(y_pred)[sub]
    axes[0].scatter(yp, yt, alpha=0.3, s=14, color="#1d70b8")
    max_val = max(yt.max(), yp.max())
    axes[0].plot([0, max_val], [0, max_val], "--", color="#ef4444", linewidth=1.6)
    axes[0].set_title("Predicted vs. Actual Charges")
    axes[0].set_xlabel("Predicted Charges (USD)")
    axes[0].set_ylabel("Actual Charges (USD)")

    diag_df = pd.DataFrame(diag_audit)
    sns.barplot(data=diag_df, x="bias_pct", y="group", color="#f59e0b", ax=axes[1])
    axes[1].axvline(0, color="#334155", linewidth=1.2)
    axes[1].set_title("Mean Prediction Bias by Diagnosis (%)")
    axes[1].set_xlabel("Bias % ((Pred − Actual) / Actual)")
    axes[1].set_ylabel("")
    path = out_dir / "diagnostics_and_bias.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    saved.append(path)

    return saved
