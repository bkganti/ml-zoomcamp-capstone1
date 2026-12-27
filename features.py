"""Column normalisation and feature engineering.

Shared by notebook.ipynb, train.py and predict.py so that training and serving
always compute features the same way.
"""

import numpy as np
import pandas as pd

# Raw Kaggle column name -> snake_case name
COLUMN_MAP = {
    "male": "male",
    "age": "age",
    "education": "education",
    "currentSmoker": "current_smoker",
    "cigsPerDay": "cigs_per_day",
    "BPMeds": "bp_meds",
    "prevalentStroke": "prevalent_stroke",
    "prevalentHyp": "prevalent_hyp",
    "diabetes": "diabetes",
    "totChol": "tot_chol",
    "sysBP": "sys_bp",
    "diaBP": "dia_bp",
    "BMI": "bmi",
    "heartRate": "heart_rate",
    "glucose": "glucose",
    "TenYearCHD": "ten_year_chd",
}

TARGET = "ten_year_chd"

# The 15 patient inputs, before feature engineering
RAW_FEATURES = [name for name in COLUMN_MAP.values() if name != TARGET]

NUM_FEATURES = [
    "age",
    "cigs_per_day",
    "tot_chol",
    "sys_bp",
    "dia_bp",
    "bmi",
    "heart_rate",
    "glucose",
    "pulse_pressure",
    "map",
    "smoking_age_risk",
    "metabolic_burden",
]

CAT_FEATURES = [
    "male",
    "education",
    "current_smoker",
    "bp_meds",
    "prevalent_stroke",
    "prevalent_hyp",
    "diabetes",
    "bmi_south_asian_tier",
]

ENGINEERED_FEATURES = [
    "pulse_pressure",
    "map",
    "smoking_age_risk",
    "bmi_south_asian_tier",
    "metabolic_burden",
]

# Asian-Pacific BMI cut-offs; intervals are closed on the left: [18.5, 23.0)
BMI_BINS = [-np.inf, 18.5, 23.0, 25.0, np.inf]
BMI_TIERS = ["underweight", "normal", "overweight", "obese"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with raw Kaggle column names converted to snake_case."""
    df = df.rename(columns=COLUMN_MAP)
    missing = [name for name in COLUMN_MAP.values() if name not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered columns added.

    Missing inputs stay missing in the derived columns, so the pipeline's
    imputers handle them.
    """
    df = df.copy()

    df["pulse_pressure"] = df["sys_bp"] - df["dia_bp"]
    df["map"] = df["dia_bp"] + (df["sys_bp"] - df["dia_bp"]) / 3.0
    df["smoking_age_risk"] = df["cigs_per_day"] * df["age"]
    # Plain object dtype keeps missing values as NaN, which SimpleImputer expects
    df["bmi_south_asian_tier"] = pd.cut(
        df["bmi"], bins=BMI_BINS, labels=BMI_TIERS, right=False
    ).astype(object)
    df["metabolic_burden"] = (
        df["diabetes"]
        + df["prevalent_hyp"]
        + df["current_smoker"]
        + df["prevalent_stroke"]
    )

    return df
