
"""Preprocessing utilities for NASA C-MAPSS sensor data."""

import pandas as pd


ID_COLUMNS = ["unit", "cycle"]

SETTING_COLUMNS = [
    "setting_1",
    "setting_2",
    "setting_3",
]

SENSOR_COLUMNS = [
    f"sensor_{i}" for i in range(1, 22)
]


def add_rul_labels(
    train_df: pd.DataFrame,
    rul_cap: int = 125,
) -> pd.DataFrame:
    """Add Remaining Useful Life (RUL) labels to training data."""

    if rul_cap <= 0:
        raise ValueError("rul_cap must be greater than zero.")

    df = train_df.copy()

    max_cycles = (
        df.groupby("unit")["cycle"]
        .max()
        .rename("max_cycle")
    )

    df = df.join(max_cycles, on="unit")

    df["RUL"] = df["max_cycle"] - df["cycle"]

    df["RUL"] = df["RUL"].clip(upper=rul_cap)

    return df.drop(columns=["max_cycle"])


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
