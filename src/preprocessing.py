
"""Preprocessing utilities for NASA C-MAPSS sensor data."""

import pandas as pd

import joblib
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

ID_COLUMNS = ["unit", "cycle"]

SETTING_COLUMNS = [
    "setting_1",
    "setting_2",
    "setting_3",
]

SENSOR_COLUMNS = [
    f"sensor_{i}" for i in range(1, 22)
]



def add_rul_labels(train_df, rul_cap=125):
    """Add engine-wise Remaining Useful Life labels.

    If rul_cap is None, retain the original uncapped RUL.
    Otherwise, cap RUL at the specified maximum.
    """

    train_df = train_df.copy()

    max_cycle = train_df.groupby("unit")["cycle"].transform("max")

    train_df["RUL"] = max_cycle - train_df["cycle"]

    if rul_cap is not None:
        if rul_cap <= 0:
            raise ValueError("rul_cap must be positive or None.")

        train_df["RUL"] = train_df["RUL"].clip(upper=rul_cap)

    return train_df



def clean_sensor_data(
    df: pd.DataFrame,
    drop_constant_sensors: bool = True,
) -> pd.DataFrame:
    """Clean sensor data and optionally remove constant sensors."""

    result = df.copy()

    result = result.replace(
        [float("inf"), float("-inf")],
        float("nan"),
    )

    result = result.dropna(
        subset=ID_COLUMNS + SENSOR_COLUMNS
    )

    if drop_constant_sensors:
        constant_columns = [
            column
            for column in SENSOR_COLUMNS
            if result[column].nunique() <= 1
        ]

        result = result.drop(columns=constant_columns)

    return result.reset_index(drop=True)

from sklearn.preprocessing import StandardScaler


def normalize_sensor_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: list[str],
):
    """Scale sensor features using training data only."""

    scaler = StandardScaler()

    train_scaled = train_df.copy()
    test_scaled = test_df.copy()

    train_scaled[feature_columns] = scaler.fit_transform(
        train_df[feature_columns]
    )

    test_scaled[feature_columns] = scaler.transform(
        test_df[feature_columns]
    )

    return train_scaled, test_scaled, scaler


def add_failure_risk_labels(train_df, failure_horizon=30):
    """
    Label whether an engine is expected to fail
    within the next failure_horizon cycles.

    1 = RUL <= failure_horizon
    0 = RUL > failure_horizon
    """

    if failure_horizon <= 0:
        raise ValueError("failure_horizon must be positive.")

    if "RUL" not in train_df.columns:
        raise ValueError("RUL column is required.")

    train_df = train_df.copy()

    train_df["failure_risk"] = (
        train_df["RUL"] <= failure_horizon
    ).astype("int64")

    return train_df
