from __future__ import annotations

import numpy as np
import pandas as pd


TARGET = "Calories_Burned"
CAT_COLS = ["Gender", "Weight_Status"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model features used in the final notebook."""
    df = df.copy()

    df["Height_cm"] = df["Height(Feet)"] * 30.48 + df["Height(Remainder_Inches)"] * 2.54
    df["Weight_kg"] = df["Weight(lb)"] * 0.453592
    df["BodyTemp_C"] = (df["Body_Temperature(F)"] - 32) * (5 / 9)

    df["BMI"] = df["Weight_kg"] / ((df["Height_cm"] / 100) ** 2)
    df["Max_HR"] = 220 - df["Age"]
    df["HR_Zone"] = df["BPM"] / df["Max_HR"]

    df["Cardio_Load"] = df["BPM"] * df["Exercise_Duration"]
    df["Total_Load"] = df["Weight_kg"] * df["BPM"] * df["Exercise_Duration"]

    df["Temp_Diff"] = df["BodyTemp_C"] - 36.5
    df["Temp_Load"] = df["Temp_Diff"] * df["Exercise_Duration"]

    df["log_Duration"] = np.log1p(df["Exercise_Duration"])
    df["log_Cardio_Load"] = np.log1p(df["Cardio_Load"])
    df["log_Total_Load"] = np.log1p(df["Total_Load"])

    return df.drop(columns=["Height(Feet)", "Height(Remainder_Inches)"])


def build_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    train_fe = make_features(train)
    test_fe = make_features(test)

    X = train_fe.drop(columns=["ID", TARGET]).copy()
    X_test = test_fe.drop(columns=["ID"]).copy()
    y_log = np.log1p(train_fe[TARGET])
    y_real = np.expm1(y_log)

    return X, X_test, y_log, y_real
