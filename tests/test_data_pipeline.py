

import pandas as pd
import pytest

from src.preprocessing import add_rul_labels, clean_sensor_data
from src.features import select_sensor_features, create_sequences


def create_sample_data():
    data = []

    for unit in [1, 2]:
        for cycle in range(1, 41):
            row = {
                "unit": unit,
                "cycle": cycle,
                "RUL": 40 - cycle,
            }

            for sensor in range(1, 22):
                row[f"sensor_{sensor}"] = (
                    sensor * 0.5 + cycle * 0.1
                )

            data.append(row)

    return pd.DataFrame(data)


def test_rul_calculation():
    df = create_sample_data()

    result = add_rul_labels(df.drop(columns=["RUL"]), 125)

    engine_1 = result[result["unit"] == 1]

    assert engine_1.iloc[0]["RUL"] == 39
    assert engine_1.iloc[-1]["RUL"] == 0


def test_rul_cap():
    df = create_sample_data()

    result = add_rul_labels(df.drop(columns=["RUL"]), 20)

    assert result["RUL"].max() == 20


def test_sensor_selection():
    df = create_sample_data()

    sensors = select_sensor_features(df)

    assert len(sensors) == 21
    assert "sensor_1" in sensors


def test_sequence_generation():
    df = create_sample_data()

    sensors = select_sensor_features(df)

    sequences, labels, engine_ids, cycles = create_sequences(
        df,
        sensors,
        window_length=30,
    )

    assert len(sequences) == 22
    assert len(labels) == 22
    assert len(engine_ids) == 22
    assert len(cycles) == 22

    assert sequences[0].shape == (30, 21)
    assert labels[0] == 10


def test_test_sequences_without_labels():
    df = create_sample_data().drop(columns=["RUL"])

    sensors = select_sensor_features(df)

    sequences, labels, engine_ids, cycles = create_sequences(
        df,
        sensors,
        window_length=30,
        target_column=None,
    )

    assert len(sequences) == 22
    assert labels == []
    assert sequences[0].shape == (30, 21)


def test_clean_sensor_data():
    df = create_sample_data()

    result = clean_sensor_data(df)

    assert not result.empty
    assert result.isna().sum().sum() == 0


def test_invalid_window_length():
    df = create_sample_data()

    sensors = select_sensor_features(df)

    with pytest.raises(ValueError):
        create_sequences(df, sensors, window_length=0)
