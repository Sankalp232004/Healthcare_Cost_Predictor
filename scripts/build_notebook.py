"""Build the executive Healthcare_Cost_Predictor.ipynb notebook programmatically."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Inpatient Healthcare Cost Predictor\n\n"
            "**Objective:** Quantify primary drivers of hospital inpatient charges, benchmark "
            "leakage-free forecasting pipelines across model families, audit subgroup error bias, "
            "and simulate illustrative financial savings from a 1-day length-of-stay (LOS) reduction.\n\n"
            "> **Data disclaimer:** This analysis uses a deterministic **synthetic** inpatient dataset "
            "(50,000 encounters, `seed=42`) designed to mirror realistic hospital utilization patterns "
            "without exposing protected health information (PHI)."
        ),
        nbf.v4.new_code_cell(
            "import sys\n"
            "from pathlib import Path\n\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n"
            "from sklearn.model_selection import train_test_split\n\n"
            "sys.path.insert(0, str(Path.cwd() / 'src'))\n\n"
            "from healthcare_cost.data import generate_inpatient_dataset, validate_schema\n"
            "from healthcare_cost.evaluation import (\n"
            "    compute_feature_importance,\n"
            "    compute_prediction_interval_coverage,\n"
            "    compute_regression_metrics,\n"
            "    estimate_los_savings_simulation,\n"
            "    subgroup_error_audit,\n"
            ")\n"
            "from healthcare_cost.features import FEATURE_COLUMNS, TARGET_COLUMN\n"
            "from healthcare_cost.modeling import benchmark_models_cv\n"
            "from healthcare_cost.plotting import save_all_figures"
        ),
        nbf.v4.new_markdown_cell("## 1. Data Generation & Schema Validation"),
        nbf.v4.new_code_cell(
            "df = generate_inpatient_dataset(n_rows=50_000, seed=42, inject_missing=True)\n"
            "validate_schema(df)\n"
            "print(f'Shape: {df.shape}')\n"
            "print('\\nMissing values:')\n"
            "print(df.isna().sum()[df.isna().sum() > 0])\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Leakage-Free Train/Test Split & 5-Fold Cross-Validation\n\n"
            "Imputation and one-hot encoding live inside scikit-learn `Pipeline` objects so "
            "all preprocessing statistics are fit strictly within each training fold."
        ),
        nbf.v4.new_code_cell(
            "train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)\n"
            "X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy()\n"
            "X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].to_numpy()\n\n"
            "cv_results, candidates = benchmark_models_cv(X_train, y_train, n_splits=5, random_state=42)\n"
            "cv_table = pd.DataFrame(cv_results).T.sort_values('cv_rmse_mean')\n"
            "cv_table"
        ),
        nbf.v4.new_markdown_cell("## 3. Held-Out Test Evaluation & Prediction Intervals"),
        nbf.v4.new_code_cell(
            "best_name = cv_table.index[0]\n"
            "champion = candidates[best_name].fit(X_train, y_train)\n"
            "y_train_pred = champion.predict(X_train)\n"
            "y_test_pred = champion.predict(X_test)\n\n"
            "test_metrics = compute_regression_metrics(y_test, y_test_pred)\n"
            "pi = compute_prediction_interval_coverage(y_train - y_train_pred, y_test, y_test_pred, alpha=0.10)\n"
            "print('Champion model:', best_name)\n"
            "print('Test metrics:', test_metrics)\n"
            "print('90% Prediction Interval:', pi)"
        ),
        nbf.v4.new_markdown_cell("## 4. Subgroup Error Audit (Bias Check Across Diagnoses & Payers)"),
        nbf.v4.new_code_cell(
            "diag_audit = subgroup_error_audit(test_df, y_test, y_test_pred, 'Diagnosis')\n"
            "payer_audit = subgroup_error_audit(test_df, y_test, y_test_pred, 'PayerType')\n"
            "print('--- By Diagnosis ---')\n"
            "display(pd.DataFrame(diag_audit))\n"
            "print('--- By Payer Type ---')\n"
            "display(pd.DataFrame(payer_audit))"
        ),
        nbf.v4.new_markdown_cell("## 5. Permutation Feature Importance & Counterfactual LOS Savings"),
        nbf.v4.new_code_cell(
            "importances = compute_feature_importance(champion, X_test, y_test, seed=42)\n"
            "display(pd.DataFrame(importances))\n\n"
            "sim = estimate_los_savings_simulation(champion, test_df, reduction_days=1)\n"
            "print('1-Day LOS Reduction Summary (illustrative synthetic counterfactual):')\n"
            "print({k: v for k, v in sim.items() if k != 'by_diagnosis'})\n"
            "display(pd.DataFrame(sim['by_diagnosis']))"
        ),
        nbf.v4.new_markdown_cell("## 6. Key Visuals"),
        nbf.v4.new_code_cell(
            "fig_dir = Path('reports/figures')\n"
            "save_all_figures(df, cv_results, y_test, y_test_pred, importances, diag_audit, fig_dir)\n"
            "for name in [\n"
            "    'charges_by_diagnosis.png',\n"
            "    'los_vs_charges.png',\n"
            "    'model_benchmark_rmse.png',\n"
            "    'feature_importance.png',\n"
            "    'diagnostics_and_bias.png',\n"
            "]:\n"
            "    display(Image(filename=str(fig_dir / name)))"
        ),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    out_path = Path(__file__).resolve().parents[1] / "Healthcare_Cost_Predictor.ipynb"
    nbf.write(nb, out_path)
    return out_path


if __name__ == "__main__":
    print(f"Wrote notebook to {build()}")
