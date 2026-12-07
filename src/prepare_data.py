
"""Prepare NASA C-MAPSS data for LSTM training."""

import numpy as np

from src.data_loader import load_dataset
from src.preprocessing import (
    add_rul_labels,
    clean_sensor_data,
    normalize_sensor_data,
)
from src.features import (
    select_sensor_features,
    create_sequences,
)


def prepare_data():
    # 1. Load NASA FD001 dataset
    train, test = load_dataset("FD001")

    # 2. Add RUL labels to training data
    train = add_rul_labels(train, rul_cap=125)

    # 3. Clean training data
    train = clean_sensor_data(train)

    # 4. Clean test data without removing extra sensors
    test = clean_sensor_data(
        test,
        drop_constant_sensors=False,
    )

    # 5. Select sensors using training data
    features = select_sensor_features(train)

    # 6. Normalize using training data only
    train_scaled, test_scaled, scaler = normalize_sensor_data(
        train,
        test,
        features,
    )

    # 7. Align test sensor columns with training sensors
    test_scaled = test_scaled[
        train_scaled.columns.drop("RUL", errors="ignore")
    ]

    # 8. Generate training sequences
    X_train, y_train, train_ids, train_cycles = create_sequences(
        train_scaled,
        features,
        window_length=30,
    )

    # 9. Generate test sequences without RUL labels
    X_test, _, test_ids, test_cycles = create_sequences(
        test_scaled,
        features,
        window_length=30,
        target_column=None,
        only_last_window=True,
    )

    # 10. Convert sequences to NumPy arrays
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)

    X_test = np.asarray(X_test, dtype=np.float32)

    print("Data preparation successful!")
    print("Selected sensors:", len(features))
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)
    print("X_test shape:", X_test.shape)
    print("Training engines:", len(set(train_ids)))
    print("Test engines:", len(set(test_ids)))

    return (
        X_train,
        y_train,
        X_test,
        train_ids,
        train_cycles,
        test_ids,
        test_cycles,
        scaler,
    )


if __name__ == "__main__":
    prepare_data()
