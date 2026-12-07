
"""Feature engineering for sequential sensor data."""

import pandas as pd


def select_sensor_features(df: pd.DataFrame) -> list[str]:
    """Identify available sensor columns."""

    return [
        column
        for column in df.columns
        if column.startswith("sensor_")
    ]


def create_sequences(
    df: pd.DataFrame,
    feature_columns: list[str],
    window_length: int = 30,
    target_column: str | None = "RUL",
    only_last_window: bool = False,
) -> tuple[list, list, list, list]:
    """Create fixed-length sensor sequences for each engine."""

    if window_length <= 0:
        raise ValueError("window_length must be greater than zero.")

    sequences = []
    labels = []
    engine_ids = []
    cycles = []

    for engine_id, engine_data in df.groupby("unit"):
        engine_data = engine_data.sort_values("cycle")

        values = engine_data[feature_columns].to_numpy()

        if len(values) < window_length:
            continue

        targets = (
            engine_data[target_column].to_numpy()
            if target_column and target_column in engine_data.columns
            else None
        )

        if only_last_window:
            end_indices = [len(values) - 1]
        else:
            end_indices = range(window_length - 1, len(values))

        for end_index in end_indices:
            start_index = end_index - window_length + 1

            sequences.append(values[start_index:end_index + 1])

            if targets is not None:
                labels.append(targets[end_index])

            engine_ids.append(engine_id)
            cycles.append(
                int(engine_data.iloc[end_index]["cycle"])
            )

    return sequences, labels, engine_ids, cycles

