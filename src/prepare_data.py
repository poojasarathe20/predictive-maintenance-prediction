
"""Prepare NASA C-MAPSS data for LSTM training and evaluation."""

import numpy as np
import pandas as pd
import yaml
import joblib

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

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


def load_config():
    """Load project configuration."""
    with open("config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def prepare_data():
    """Prepare the original full training and test datasets."""

    config = load_config()
    rul_cap = config["data"]["rul_cap"]
    window_length = config["features"]["window_length"]

    # 1. Load NASA FD001 dataset
    train, test = load_dataset("FD001")

    # 2. Add RUL labels
    train = add_rul_labels(train, rul_cap=rul_cap)

    # 3. Clean data
    train = clean_sensor_data(train)
    test = clean_sensor_data(
        test,
        drop_constant_sensors=False,
    )

    # 4. Select sensor features
    features = select_sensor_features(train)

    # 5. Normalize
    train_scaled, test_scaled, scaler = normalize_sensor_data(
        train,
        test,
        features,
    )

    # 6. Align test columns
    test_scaled = test_scaled[
        train_scaled.columns.drop("RUL", errors="ignore")
    ]

    # 7. Create sequences
    X_train, y_train, train_ids, train_cycles = create_sequences(
        train_scaled,
        features,
        window_length=window_length,
    )

    X_test, _, test_ids, test_cycles = create_sequences(
        test_scaled,
        features,
        window_length=window_length,
        target_column=None,
        only_last_window=True,
    )

    # 8. Convert to NumPy
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    print("\nData preparation successful!")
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


def prepare_training_data(
    validation_size=0.15,
    random_state=42,
):
    """Prepare leakage-safe training and validation data."""

    config = load_config()
    rul_cap = config["data"]["rul_cap"]
    window_length = config["features"]["window_length"]

    # 1. Load training dataset
    train, _ = load_dataset("FD001")

    # 2. Add RUL labels using configuration
    train = add_rul_labels(
        train,
        rul_cap=rul_cap,
    )

    # 3. Split engines before preprocessing
    engine_ids = np.array(sorted(train["unit"].unique()))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )

    train_indices, val_indices = next(
        splitter.split(engine_ids, groups=engine_ids)
    )

    train_engines = set(engine_ids[train_indices])
    val_engines = set(engine_ids[val_indices])

    train_raw = train[
        train["unit"].isin(train_engines)
    ].copy()

    val_raw = train[
        train["unit"].isin(val_engines)
    ].copy()

    # 4. Clean data
    train_clean = clean_sensor_data(train_raw)

    val_clean = clean_sensor_data(
        val_raw,
        drop_constant_sensors=False,
    )

    # 5. Select features using training data
    features = select_sensor_features(train_clean)

    # 6. Fit scaler only on training engines
    train_scaled, val_scaled, scaler = normalize_sensor_data(
        train_clean,
        val_clean,
        features,
    )

    # 7. Generate training sequences
    X_train, y_train, train_ids, train_cycles = create_sequences(
        train_scaled,
        features,
        window_length=window_length,
    )

    # 8. Generate validation sequences
    X_val, y_val, val_ids, val_cycles = create_sequences(
        val_scaled,
        features,
        window_length=window_length,
    )

    # 9. Convert to NumPy
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)

    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)

    # 10. Verify engine separation
    overlap = set(train_ids).intersection(set(val_ids))

    if overlap:
        raise ValueError(
            f"Data leakage detected! Overlapping engines: {overlap}"
        )

    print("\nLeakage-safe data preparation successful!")
    print("RUL cap:", rul_cap)
    print("Selected sensors:", len(features))
    print("Training engines:", len(set(train_ids)))
    print("Validation engines:", len(set(val_ids)))
    print("Training sequences:", len(X_train))
    print("Validation sequences:", len(X_val))
    print("Engine overlap:", len(overlap))

    return X_train, y_train, X_val, y_val, scaler


def prepare_official_test_data():
    """Prepare NASA official test data using the saved training scaler."""

    config = load_config()
    window_length = config["features"]["window_length"]

    # 1. Load NASA FD001 datasets
    train, test = load_dataset("FD001")

    # 2. Load scaler fitted during model training
    scaler_path = Path("models/scaler.joblib")

    if not scaler_path.exists():
        raise FileNotFoundError(
            "Training scaler not found. Run python -m src.train first."
        )

    scaler = joblib.load(scaler_path)

    # 3. Identify sensor features using training data
    train = add_rul_labels(
        train,
        rul_cap=config["data"]["rul_cap"],
    )

    train = clean_sensor_data(train)
    features = select_sensor_features(train)

    # 4. Clean official test data
    test = clean_sensor_data(
        test,
        drop_constant_sensors=False,
    )

    # 5. Verify scaler feature count
    if len(features) != len(scaler.mean_):
        raise ValueError(
            "Scaler feature count does not match selected sensor features."
        )

    # 6. Apply the saved training scaler
    test_scaled = test.copy()
    test_scaled[features] = scaler.transform(
        test[features]
    )

    # 7. Create final sequence for each test engine
    X_test, _, test_ids, test_cycles = create_sequences(
        test_scaled,
        features,
        window_length=window_length,
        target_column=None,
        only_last_window=True,
    )

    # 8. Convert to NumPy
    X_test = np.asarray(X_test, dtype=np.float32)

    print("\nOfficial test data preparation successful!")
    print("RUL cap:", config["data"]["rul_cap"])
    print("Selected sensors:", len(features))
    print("Test sequences:", len(X_test))
    print("Scaler features:", len(scaler.mean_))

    return X_test, test_ids, test_cycles

def prepare_risk_training_data(
    validation_size=0.15,
    random_state=42,
    return_metadata=False,
    return_rul_metadata=False
):


    """Prepare leakage-safe sequences for failure-risk classification."""

    from src.preprocessing import add_failure_risk_labels

    config = load_config()

    rul_cap = config["data"]["rul_cap"]
    failure_horizon = config["data"]["failure_horizon"]
    window_length = config["features"]["window_length"]

    # 1. Load NASA FD001 training data
    train, _ = load_dataset("FD001")

    # 2. Generate RUL and failure-risk labels
    train = add_rul_labels(train, rul_cap=rul_cap)
    train = add_failure_risk_labels(
        train,
        failure_horizon=failure_horizon
    )

    # 3. Split engines before preprocessing
    engine_ids = np.array(sorted(train["unit"].unique()))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state
    )

    train_indices, val_indices = next(
        splitter.split(engine_ids, groups=engine_ids)
    )

    train_engines = set(engine_ids[train_indices])
    val_engines = set(engine_ids[val_indices])

    train_raw = train[
        train["unit"].isin(train_engines)
    ].copy()

    val_raw = train[
        train["unit"].isin(val_engines)
    ].copy()

    # 4. Clean data
    train_clean = clean_sensor_data(train_raw)

    val_clean = clean_sensor_data(
        val_raw,
        drop_constant_sensors=False
    )

    # 5. Select features using training data
    features = select_sensor_features(train_clean)

    # 6. Fit scaler only on training engines
    train_scaled, val_scaled, scaler = normalize_sensor_data(
        train_clean,
        val_clean,
        features
    )

    # 7. Generate sequences using the existing function
    X_train, y_train, train_ids, train_cycles = create_sequences(
        train_scaled,
        features,
        window_length=window_length,
        target_column="failure_risk"
    )

    X_val, y_val, val_ids, val_cycles = create_sequences(
        val_scaled,
        features,
        window_length=window_length,
        target_column="failure_risk"
    )
        # Generate actual RUL labels for validation sequences
    _, val_rul, rul_val_ids, rul_val_cycles = create_sequences(
        val_scaled,
        features,
        window_length=window_length,
        target_column="RUL"
    )

    val_rul = np.asarray(val_rul, dtype=np.float32)

    # Verify metadata alignment
    if not (
        np.array_equal(val_ids, rul_val_ids)
        and np.array_equal(val_cycles, rul_val_cycles)
    ):
        raise ValueError("RUL metadata does not match validation sequences.")

    # 8. Convert to NumPy
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)

    X_val = np.asarray(X_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)

    # 9. Verify engine separation
    overlap = set(train_ids).intersection(set(val_ids))

    if overlap:
        raise ValueError(
            f"Data leakage detected! Overlapping engines: {overlap}"
        )

    print("\nFailure-risk data preparation successful!")
    print("Failure horizon:", failure_horizon)
    print("Selected sensors:", len(features))
    print("Training engines:", len(set(train_ids)))
    print("Validation engines:", len(set(val_ids)))
    print("Training sequences:", len(X_train))
    print("Validation sequences:", len(X_val))
    print("Training positive labels:", int(y_train.sum()))
    print("Validation positive labels:", int(y_val.sum()))
    print("Engine overlap:", len(overlap))

    if return_rul_metadata:
      return (
            X_train,
            y_train,
            X_val,
            y_val,
            scaler,
            val_ids,
            val_cycles,
            val_rul
        )

    if return_metadata:
        return (
            X_train,
            y_train,
            X_val,
            y_val,
            scaler,
            val_ids,
            val_cycles
        )

    return X_train, y_train, X_val, y_val, scaler