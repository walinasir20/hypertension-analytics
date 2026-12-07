"""
preprocessing.py
----------------
Reusable data-loading, cleaning and feature-engineering functions for the
Hypertension Risk Analytics project (CMP7005 PRAC1).

Every function takes a DataFrame and returns a NEW DataFrame (no in-place
mutation), so the steps can be chained, tested and reused by both the
Jupyter notebook and the Streamlit application.

Design rule from the brief: NO scaling / normalisation / standardisation.
All variables are kept in their original clinical units.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Constants: column groups and clinically ordered category levels
# --------------------------------------------------------------------------
NUMERIC_COLS = [
    "Age", "BMI", "Waist_Circumference_cm", "Sleep_Hours",
    "Creatinine_mg_dL", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL",
    "Systolic_BP_mmHg", "Diastolic_BP_mmHg",
]

# Ordinal variables: the order carries meaning (low -> high exposure)
ORDINAL_LEVELS = {
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Active", "Moderate", "Light", "Sedentary"],
    "Alcohol_Consumption": ["None", "Occasional", "Moderate", "Heavy"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
}

# Nominal variables: no natural order
NOMINAL_COLS = ["Gender", "Smoking_Status", "Family_History_HTN"]

# Variables that DEFINE the target (data leakage if treated as risk factors)
BP_DEFINING_COLS = ["Systolic_BP_mmHg", "Diastolic_BP_mmHg", "BP_Category"]

# Plausible physiological ranges used for the sanity check (adults)
PLAUSIBLE_RANGES = {
    "Age": (18, 110),
    "BMI": (12, 70),
    "Waist_Circumference_cm": (40, 200),
    "Sleep_Hours": (0, 16),
    "Creatinine_mg_dL": (0.2, 15),
    "Fasting_Glucose_mg_dL": (40, 600),
    "Cholesterol_mg_dL": (70, 500),
    "Systolic_BP_mmHg": (70, 260),
    "Diastolic_BP_mmHg": (40, 150),
}


# --------------------------------------------------------------------------
# 1. Loading and auditing
# --------------------------------------------------------------------------
def load_data(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV and tidy whitespace in text columns."""
    df = pd.read_csv(path)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    return df


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column (only columns with gaps)."""
    rep = pd.DataFrame({
        "missing": df.isna().sum(),
        "pct_missing": (df.isna().mean() * 100).round(2),
        "dtype": df.dtypes.astype(str),
    })
    return rep[rep["missing"] > 0].sort_values("missing", ascending=False)


def range_check(df: pd.DataFrame, ranges: dict = PLAUSIBLE_RANGES) -> pd.DataFrame:
    """Count values outside physiologically plausible ranges for each numeric column."""
    rows = []
    for col, (lo, hi) in ranges.items():
        if col in df:
            s = df[col].dropna()
            rows.append({
                "variable": col, "min": s.min(), "max": s.max(),
                "plausible_range": f"{lo}-{hi}",
                "n_out_of_range": int(((s < lo) | (s > hi)).sum()),
            })
    return pd.DataFrame(rows)


def iqr_outlier_counts(df: pd.DataFrame, cols=NUMERIC_COLS, k: float = 1.5) -> pd.Series:
    """Number of statistical (Tukey IQR) outliers per numeric column."""
    out = {}
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        out[c] = int(((s < q1 - k * iqr) | (s > q3 + k * iqr)).sum())
    return pd.Series(out, name="iqr_outliers")


def check_target_definition(df: pd.DataFrame) -> pd.DataFrame:
    """
    Test whether the Hypertension label is fully determined by the BP readings
    using the ACC/AHA (2017) threshold: SBP >= 130 OR DBP >= 80.
    Returns a crosstab of rule vs label; off-diagonal zeros = deterministic label.
    """
    rule = np.where(
        (df["Systolic_BP_mmHg"] >= 130) | (df["Diastolic_BP_mmHg"] >= 80),
        "Rule: >=130/80", "Rule: <130/80",
    )
    return pd.crosstab(rule, df["Hypertension"], margins=True)


# --------------------------------------------------------------------------
# 2. Cleaning
# --------------------------------------------------------------------------
def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate rows. Returns the clean frame and number removed."""
    n_before = len(df)
    out = df.drop_duplicates().reset_index(drop=True)
    return out, n_before - len(out)


def impute_alcohol_as_none(df: pd.DataFrame) -> pd.DataFrame:
    """
    Alcohol_Consumption has no 'None' category and ~27% blanks.
    A structural (not random) blank most plausibly means 'does not drink',
    so blanks are recoded to 'None'. A flag column keeps the decision auditable.
    """
    out = df.copy()
    out["Alcohol_Imputed"] = out["Alcohol_Consumption"].isna()
    out["Alcohol_Consumption"] = out["Alcohol_Consumption"].fillna("None")
    return out


def impute_numeric_grouped_median(df: pd.DataFrame, cols: list[str],
                                  group_cols=("Gender", "Age_Band")) -> pd.DataFrame:
    """
    Fill numeric gaps with the median of the patient's Gender x Age-band group.
    Grouped medians respect known physiological differences (e.g. men have
    higher creatinine and waist size; glucose and cholesterol rise with age)
    and are robust to skew. Falls back to the overall median if a group is empty.
    """
    out = df.copy()
    for c in cols:
        grp_median = out.groupby(list(group_cols), observed=True)[c].transform("median")
        out[c] = out[c].fillna(grp_median).fillna(out[c].median())
    return out


def impute_categorical_mode(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Fill small categorical gaps (<2%) with the most frequent level."""
    out = df.copy()
    for c in cols:
        out[c] = out[c].fillna(out[c].mode().iloc[0])
    return out


def encode_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categoricals while keeping the readable labels:
      * ordinal variables -> ordered pandas Categorical + integer code column (<var>_Ord)
      * nominal variables -> unordered Categorical
      * Hypertension -> binary HTN (1 = Yes)
    Integer codes are used for rank correlations; labels are kept for charts.
    """
    out = df.copy()
    for col, levels in ORDINAL_LEVELS.items():
        out[col] = pd.Categorical(out[col], categories=levels, ordered=True)
        out[f"{col}_Ord"] = out[col].cat.codes
    for col in NOMINAL_COLS:
        out[col] = out[col].astype("category")
    out["HTN"] = (out["Hypertension"] == "Yes").astype(int)
    out["Family_History_Flag"] = (out["Family_History_HTN"] == "Yes").astype(int)
    return out


# --------------------------------------------------------------------------
# 3. Feature engineering (clinically meaningful variables)
# --------------------------------------------------------------------------
def add_age_band(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Age_Band"] = pd.cut(out["Age"], bins=[17, 39, 59, 120],
                             labels=["18-39", "40-59", "60+"])
    return out


def add_bp_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pulse pressure (SBP - DBP): marker of large-artery stiffness.
    Mean arterial pressure (DBP + PP/3): average perfusion pressure.
    These describe the OUTCOME; they are not used as risk factors.
    """
    out = df.copy()
    out["Pulse_Pressure"] = out["Systolic_BP_mmHg"] - out["Diastolic_BP_mmHg"]
    out["MAP"] = (out["Diastolic_BP_mmHg"] + out["Pulse_Pressure"] / 3).round(1)
    out["Wide_Pulse_Pressure"] = (out["Pulse_Pressure"] >= 60).astype(int)
    return out


def add_bmi_category(df: pd.DataFrame) -> pd.DataFrame:
    """WHO adult BMI categories."""
    out = df.copy()
    out["BMI_Category"] = pd.cut(out["BMI"], bins=[0, 18.5, 25, 30, 100],
                                 labels=["Underweight", "Healthy", "Overweight", "Obese"],
                                 right=False)
    return out


def add_central_obesity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Central obesity using sex-specific waist thresholds associated with
    substantially increased risk (WHO 2011 / NICE): men >= 102 cm, women >= 88 cm.
    """
    out = df.copy()
    thr = np.where(out["Gender"].astype(str) == "Male", 102, 88)
    out["Central_Obesity"] = (out["Waist_Circumference_cm"] >= thr).astype(int)
    return out


def add_metabolic_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Glucose category (ADA): <100 normal, 100-125 impaired fasting glucose, >=126 diabetic range.
    High cholesterol: total cholesterol >= 200 mg/dL.
    Raised creatinine: sex-specific upper reference (men >1.3, women >1.1 mg/dL).
    """
    out = df.copy()
    out["Glucose_Category"] = pd.cut(out["Fasting_Glucose_mg_dL"], bins=[0, 100, 126, 1000],
                                     labels=["Normal", "Impaired", "Diabetic range"],
                                     right=False)
    out["High_Cholesterol"] = (out["Cholesterol_mg_dL"] >= 200).astype(int)
    crt = np.where(out["Gender"].astype(str) == "Male", 1.3, 1.1)
    out["Raised_Creatinine"] = (out["Creatinine_mg_dL"] > crt).astype(int)
    return out


def add_lifestyle_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simple count (0-6) of modifiable lifestyle risk factors:
      high/very high salt, sedentary, heavy alcohol, current smoker,
      high/very high stress, short sleep (<6 h).
    An interpretable, unweighted score intended for exploration, not diagnosis.
    """
    out = df.copy()
    flags = pd.DataFrame({
        "salt": out["Salt_Intake"].astype(str).isin(["High", "Very High"]),
        "sedentary": out["Physical_Activity"].astype(str) == "Sedentary",
        "heavy_alcohol": out["Alcohol_Consumption"].astype(str) == "Heavy",
        "smoker": out["Smoking_Status"].astype(str) == "Current",
        "stress": out["Stress_Level"].astype(str).isin(["High", "Very High"]),
        "short_sleep": out["Sleep_Hours"] < 6,
    })
    out["Lifestyle_Risk_Score"] = flags.sum(axis=1).astype(int)
    out["Lifestyle_Risk_Group"] = pd.cut(out["Lifestyle_Risk_Score"], bins=[-1, 1, 3, 6],
                                         labels=["Low (0-1)", "Medium (2-3)", "High (4-6)"])
    return out


# --------------------------------------------------------------------------
# 4. Full pipeline
# --------------------------------------------------------------------------
NUMERIC_TO_IMPUTE = ["Waist_Circumference_cm", "Sleep_Hours", "Creatinine_mg_dL",
                     "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL"]
CATEGORICAL_TO_IMPUTE = ["Salt_Intake", "Stress_Level"]


def preprocess(df_raw: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Run the complete, documented preprocessing pipeline in a fixed order."""
    df, n_dup = remove_duplicates(df_raw)
    df = add_age_band(df)
    df = impute_alcohol_as_none(df)
    df = impute_numeric_grouped_median(df, NUMERIC_TO_IMPUTE)
    df = impute_categorical_mode(df, CATEGORICAL_TO_IMPUTE)
    df = encode_categories(df)
    df = add_bp_features(df)
    df = add_bmi_category(df)
    df = add_central_obesity(df)
    df = add_metabolic_flags(df)
    df = add_lifestyle_risk_score(df)
    if verbose:
        print(f"Duplicates removed: {n_dup}")
        print(f"Remaining missing values: {int(df.isna().sum().sum())}")
        print(f"Final shape: {df.shape}")
    return df


def load_clean(path: str | Path) -> pd.DataFrame:
    """Convenience wrapper used by the Streamlit app."""
    return preprocess(load_data(path))
