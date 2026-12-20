import pandas as pd
import pytest

from healthcare_cost.data import generate_inpatient_dataset, validate_schema
from healthcare_cost.evaluation import (
    compute_regression_metrics,
    estimate_los_savings_simulation,
    subgroup_error_audit,
)
from healthcare_cost.features import FEATURE_COLUMNS, TARGET_COLUMN
from healthcare_cost.modeling import build_model_candidates


def test_dataset_schema_and_determinism():
    df_a = generate_inpatient_dataset(n_rows=400, seed=11)
    df_b = generate_inpatient_dataset(n_rows=400, seed=11)
    validate_schema(df_a)
    pd.testing.assert_frame_equal(df_a, df_b)
    assert df_a["Age"].isna().sum() > 0
    assert df_a["PayerType"].isna().sum() > 0


def test_validate_schema_rejects_negative_charges():
    df = generate_inpatient_dataset(n_rows=20, seed=1)
    df.loc[0, "TotalCharges"] = -100.0
    with pytest.raises(ValueError):
        validate_schema(df)


def test_pipeline_trains_and_beats_dummy_baseline():
    df = generate_inpatient_dataset(n_rows=1200, seed=7)
    train = df.iloc[:900]
    test = df.iloc[900:]
    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN].to_numpy()
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET_COLUMN].to_numpy()

    candidates = build_model_candidates(random_state=7)
    dummy = candidates["dummy_median"].fit(X_train, y_train)
    hgb = candidates["hist_gradient_boosting_log"].fit(X_train, y_train)

    dummy_m = compute_regression_metrics(y_test, dummy.predict(X_test))
    hgb_m = compute_regression_metrics(y_test, hgb.predict(X_test))
    assert hgb_m["rmse"] < dummy_m["rmse"] * 0.45
    assert hgb_m["r2"] > 0.85

    audit = subgroup_error_audit(test, y_test, hgb.predict(X_test), "Diagnosis")
    assert len(audit) >= 4
    sim = estimate_los_savings_simulation(hgb, test, reduction_days=1)
    assert sim["total_saving_test_cohort"] > 0
