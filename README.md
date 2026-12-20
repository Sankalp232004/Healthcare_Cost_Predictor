# Inpatient Healthcare Cost Predictor

End-to-end hospital inpatient cost-driver analysis, leakage-free regression benchmarking, subgroup error auditing, and counterfactual length-of-stay (LOS) savings simulation.

![CI](https://img.shields.io/badge/CI-pytest%20%2B%20ruff-0ea5e9)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)

> **Data disclaimer:** This repository uses a deterministic **synthetic** inpatient dataset (`50,000` encounters, `seed=42`) designed to mirror hospital operational cost drivers without exposing protected health information (PHI). Illustrative dollar figures must be recalibrated on real claims or chargemaster data before operational use.

## Key Results

| Metric | Value |
|---|---|
| Champion Model | `hist_gradient_boosting_log` |
| Test R² | **0.9281** |
| Test RMSE | **\$4,948.64** |
| Test MAE | **\$3,336.76** |
| Test MAPE | **11.56%** |
| 90% Prediction Interval Coverage | **89.96%** (avg width \$14,894.82) |

### 5-Fold Cross-Validation Benchmark

| Model | CV RMSE (USD) | CV MAE (USD) | CV MAPE (%) | CV R² |
|---|---:|---:|---:|---:|
| `dummy_median` | \$19,759.56 ± 373 | \$13,548.31 | 53.27% | -0.0691 |
| `ridge_linear` | \$6,535.59 ± 169 | \$4,617.99 | 19.50% | 0.8830 |
| `ridge_log_target` | \$8,993.31 ± 307 | \$4,453.99 | 14.20% | 0.7786 |
| `random_forest` | \$5,541.64 ± 148 | \$3,704.41 | 12.81% | 0.9159 |
| `hist_gradient_boosting_log` | **\$5,111.40 ± 116** | **\$3,417.81** | **11.60%** | **0.9285** |

![5-Fold Cross-Validation RMSE](reports/figures/model_benchmark_rmse.png)

### Subgroup Audit & Counterfactual LOS Impact

- **Consistent accuracy across diagnoses:** Test MAPE ranges between **11.26%** (Hip Replacement) and **11.78%** (Diabetes Complications), with mean bias within **-1.44% to +0.08%**.
- **Illustrative 1-day LOS reduction** on eligible Heart Failure, Stroke, and Hip Replacement stays (`n = 4,370` in test split): **\$2,632.79** average modeled delta per stay (**6.39%** of eligible spend, or **\$26.3M** per 10,000 eligible stays).

## Artifacts

- [reports/model_card.md](reports/model_card.md) — Model governance card, subgroup error tables, and limitations
- [reports/metrics.json](reports/metrics.json) — Complete machine-readable CV, test, importance, and simulation metrics
- [Healthcare_Cost_Predictor.ipynb](Healthcare_Cost_Predictor.ipynb) — Executable executive walkthrough
- `reports/figures/` — 7 publication-grade figures (distributions, correlations, CV benchmark, permutation importance, residual & bias diagnostics)

## Architecture

```text
src/healthcare_cost/
├── data.py          # Deterministic synthetic inpatient generator + schema validation
├── features.py      # Leakage-free ColumnTransformer (imputation, scaling, OHE)
├── modeling.py      # 5-model candidate suite + 5-fold CV benchmarking
├── evaluation.py    # Subgroup bias audit, permutation importance, PI coverage, LOS sim
├── plotting.py      # Executive matplotlib/seaborn figures
├── reporting.py     # model_card.md & metrics.json writers
└── cli.py           # End-to-end runner
scripts/build_notebook.py
tests/test_pipeline.py
```

## Quickstart

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src python -m healthcare_cost.cli
ruff check src tests scripts
pytest -q
```

## Methodology Notes

- **Leakage prevention:** All imputers, scalers, and encoders sit inside scikit-learn `Pipeline` objects fit strictly within each training fold.
- **Right-skewed spend:** Log-transformed target modeling (`TransformedTargetRegressor`) improves MAPE and stabilizes relative error across high-acuity diagnoses.
- **Governance:** Subgroup error audits verify no diagnosis or payer segment experiences systematic under- or over-forecasting.
