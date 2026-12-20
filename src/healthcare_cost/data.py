from __future__ import annotations

import numpy as np
import pandas as pd

DIAGNOSES = (
    "Pneumonia",
    "Heart Failure",
    "Diabetes Complications",
    "Hip Replacement",
    "Stroke",
    "Appendicitis",
)

ADMISSION_TYPES = ("Emergency", "Elective", "Urgent")
PAYER_TYPES = ("Commercial", "Government", "Self-Pay", "Corporate TPA")
HOSPITAL_TIERS = ("Tier 1 Metro", "Tier 2 Regional", "Community")

_DIAGNOSIS_CONFIG: dict[str, dict[str, float]] = {
    "Pneumonia": {"prob": 0.20, "los_mean": 6.2, "mult": 1.15, "icu_rate": 0.14},
    "Heart Failure": {"prob": 0.19, "los_mean": 8.4, "mult": 1.55, "icu_rate": 0.28},
    "Diabetes Complications": {"prob": 0.23, "los_mean": 5.5, "mult": 1.05, "icu_rate": 0.10},
    "Hip Replacement": {"prob": 0.15, "los_mean": 5.0, "mult": 2.10, "icu_rate": 0.08},
    "Stroke": {"prob": 0.11, "los_mean": 11.2, "mult": 1.85, "icu_rate": 0.36},
    "Appendicitis": {"prob": 0.12, "los_mean": 3.1, "mult": 0.90, "icu_rate": 0.04},
}


def generate_inpatient_dataset(n_rows: int = 50_000, seed: int = 42, inject_missing: bool = True) -> pd.DataFrame:
    """Generate a reproducible synthetic inpatient billing dataset.

    All distributions and cost multipliers are synthetic constructs designed for
    demonstrating healthcare operations cost modeling without exposing PHI.
    """
    rng = np.random.default_rng(seed)

    probs = [_DIAGNOSIS_CONFIG[d]["prob"] for d in DIAGNOSES]
    diagnosis = rng.choice(DIAGNOSES, size=n_rows, p=probs)

    age = np.clip(np.round(rng.normal(56, 17, size=n_rows)), 18, 95).astype(int)
    # Older patients exhibit higher comorbidity burden.
    comorb_lam = np.clip(0.5 + (age - 18) / 30.0, 0.4, 3.8)
    comorbidities = np.clip(rng.poisson(lam=comorb_lam), 0, 8)

    admission_type = rng.choice(ADMISSION_TYPES, size=n_rows, p=[0.48, 0.32, 0.20])
    # Hip replacements are predominantly elective; strokes are predominantly emergency.
    admission_type = np.where(
        diagnosis == "Hip Replacement",
        rng.choice(ADMISSION_TYPES, size=n_rows, p=[0.08, 0.80, 0.12]),
        admission_type,
    )
    admission_type = np.where(
        diagnosis == "Stroke",
        rng.choice(ADMISSION_TYPES, size=n_rows, p=[0.78, 0.04, 0.18]),
        admission_type,
    )

    payer = rng.choice(PAYER_TYPES, size=n_rows, p=[0.38, 0.34, 0.14, 0.14])
    tier = rng.choice(HOSPITAL_TIERS, size=n_rows, p=[0.42, 0.36, 0.22])

    los_base = np.array([_DIAGNOSIS_CONFIG[d]["los_mean"] for d in diagnosis])
    los_raw = rng.gamma(shape=2.4, scale=np.maximum(los_base / 2.4, 0.8))
    los_adj = los_raw + 0.45 * comorbidities + np.where(admission_type == "Emergency", 1.1, 0.0)
    length_of_stay = np.clip(np.round(los_adj), 1, 35).astype(int)

    icu_prob = np.array([_DIAGNOSIS_CONFIG[d]["icu_rate"] for d in diagnosis])
    icu_prob = np.clip(icu_prob + 0.05 * (comorbidities >= 3) + 0.06 * (admission_type == "Emergency"), 0.02, 0.85)
    icu_stay = rng.binomial(1, icu_prob)

    diag_mult = np.array([_DIAGNOSIS_CONFIG[d]["mult"] for d in diagnosis])
    tier_mult = np.where(tier == "Tier 1 Metro", 1.24, np.where(tier == "Tier 2 Regional", 1.0, 0.84))
    payer_mult = np.where(payer == "Commercial", 1.12, np.where(payer == "Corporate TPA", 1.04, np.where(payer == "Government", 0.88, 0.96)))

    base_cost = (
        2800
        + age * 42
        + length_of_stay * 1350
        + comorbidities * 920
        + icu_stay * 6800
        + np.where(admission_type == "Emergency", 1600, 0)
    )
    noise = rng.lognormal(mean=0.0, sigma=0.14, size=n_rows)
    total_charges = np.round(base_cost * diag_mult * tier_mult * payer_mult * noise, 2)

    df = pd.DataFrame(
        {
            "PatientID": [f"INP-{100000 + i}" for i in range(n_rows)],
            "Age": age,
            "Diagnosis": diagnosis,
            "AdmissionType": admission_type,
            "PayerType": payer,
            "HospitalTier": tier,
            "Comorbidities": comorbidities,
            "LengthOfStay": length_of_stay,
            "ICUStay": icu_stay,
            "TotalCharges": total_charges,
        }
    )

    if inject_missing:
        miss_age = rng.choice(n_rows, size=int(n_rows * 0.015), replace=False)
        miss_payer = rng.choice(n_rows, size=int(n_rows * 0.02), replace=False)
        df.loc[miss_age, "Age"] = np.nan
        df.loc[miss_payer, "PayerType"] = np.nan

    return df


def add_reporting_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Attach age and LOS buckets strictly for descriptive analytics and error audits."""
    enriched = df.copy()
    enriched["AgeGroup"] = pd.cut(
        enriched["Age"],
        bins=[17, 34, 49, 64, 79, 100],
        labels=["18-34", "35-49", "50-64", "65-79", "80+"],
    ).astype(str)
    enriched["LOSBucket"] = pd.cut(
        enriched["LengthOfStay"],
        bins=[0, 3, 7, 14, 40],
        labels=["1-3 days", "4-7 days", "8-14 days", "15+ days"],
    ).astype(str)
    return enriched


def validate_schema(df: pd.DataFrame) -> None:
    required = {
        "Age",
        "Diagnosis",
        "AdmissionType",
        "PayerType",
        "HospitalTier",
        "Comorbidities",
        "LengthOfStay",
        "ICUStay",
        "TotalCharges",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required inpatient columns: {sorted(missing)}")
    if (df["TotalCharges"] <= 0).any():
        raise ValueError("TotalCharges must be strictly positive.")
    if (df["LengthOfStay"] < 1).any():
        raise ValueError("LengthOfStay must be at least 1 day.")
