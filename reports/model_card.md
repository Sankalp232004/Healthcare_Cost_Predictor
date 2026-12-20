# Model Card — Inpatient Healthcare Cost Predictor

## Intended Use
Operational hospital budgeting, DRG/diagnosis cost-driver analysis, and counterfactual length-of-stay scenario modeling. **Not approved for individual patient billing, underwriting, or clinical triage decisions.**

## Data Provenance
- **Source:** Deterministic synthetic inpatient dataset (`seed=42`)
- **Volume:** 50,000 encounters (40,000 train / 10,000 held-out test)
- **Missingness handling:** Median (numeric) and mode (categorical) imputers fit strictly inside scikit-learn `Pipeline` objects on training folds only.

## Selected Model
- **Champion Model:** `hist_gradient_boosting_log`
- **Test R²:** 0.9281
- **Test RMSE:** $4,948.64
- **Test MAE:** $3,336.76
- **Test MAPE:** 11.56%
- **90% Residual-Quantile Interval Coverage:** 89.96% (avg width $14,894.82)

## Cross-Validation Summary (5-Fold)

| Model | CV RMSE (USD) | CV MAE (USD) | CV MAPE (%) | CV R² |
|---|---:|---:|---:|---:|
| `dummy_median` | $19,759.56 ± 373 | $13,548.31 | 53.27% | -0.0691 |
| `ridge_linear` | $6,535.59 ± 169 | $4,617.99 | 19.50% | 0.8830 |
| `ridge_log_target` | $8,993.31 ± 307 | $4,453.99 | 14.20% | 0.7786 |
| `random_forest` | $5,541.64 ± 148 | $3,704.41 | 12.81% | 0.9159 |
| `hist_gradient_boosting_log` | $5,111.40 ± 116 | $3,417.81 | 11.60% | 0.9285 |

## Subgroup Error Audit (Diagnosis)

| Diagnosis | Test n | Mean Actual | Mean Pred | MAPE (%) | Bias (%) |
|---|---:|---:|---:|---:|---:|
| Stroke | 1,105 | $55,043.76 | $54,375.65 | 11.50% | -1.21% |
| Heart Failure | 1,845 | $38,117.28 | $37,714.32 | 11.60% | -1.06% |
| Hip Replacement | 1,486 | $35,070.95 | $34,565.28 | 11.26% | -1.44% |
| Pneumonia | 1,983 | $23,621.99 | $23,344.23 | 11.61% | -1.18% |
| Diabetes Complications | 2,361 | $19,943.24 | $19,959.99 | 11.78% | +0.08% |
| Appendicitis | 1,220 | $13,773.84 | $13,684.67 | 11.43% | -0.65% |

## Counterfactual 1-Day LOS Reduction Simulation
- **Eligible stays in test split:** 4,370 (Heart Failure, Stroke, Hip Replacement with LOS > 1)
- **Avg modeled charge delta / stay:** $2,632.79
- **Modeled spend reduction:** 6.39% of eligible cohort spend
- **Illustrative impact per 10,000 eligible stays:** $26,327,905

## Limitations & Governance
1. **Synthetic data:** Absolute dollar figures and savings multipliers are illustrative and must be recalibrated on real hospital chargemaster / claims extracts before operational use.
2. **Confounding:** Counterfactual LOS reduction assumes discharge readiness without raising 30-day readmission cost or shifting acuity downstream.
3. **Drift monitoring:** Retrain quarterly and monitor subgroup MAPE / bias across payer mix, hospital tiers, and rare high-cost outliers.
