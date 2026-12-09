"""Evaluate the trained LSTM on NASA's official FD001 test set."""

import yaml
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.model import LSTMRegressor
from src.prepare_data import prepare_official_test_data


def evaluate_test():
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Prepare the final test sequence for each engine
    X_test, test_ids, test_cycles = prepare_official_test_data()

    # Read official NASA RUL labels
    rul_df = pd.read_csv(
        "data/raw/RUL_FD001.txt",
        sep=r"\s+",
        header=None,
    )

    official_rul = rul_df.iloc[:, 0].to_numpy(dtype=np.float32)

    if len(official_rul) != len(test_ids):
        raise ValueError("Number of official RUL labels does not match test engines.")

    # Match labels to engine IDs
    rul_by_engine = {
        engine_id: official_rul[index]
        for index, engine_id in enumerate(range(1, len(official_rul) + 1))
    }

    actual_values = np.array(
        [rul_by_engine[int(engine_id)] for engine_id in test_ids],
        dtype=np.float32,
    )

    # Load trained model
    checkpoint = torch.load(
        "models/best_lstm.pt",
        map_location=device,
        weights_only=True,
    )

    model = LSTMRegressor(
        input_size=checkpoint["input_size"],
        hidden_size=config["model"]["hidden_size"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Predict RUL
    with torch.no_grad():
        inputs = torch.tensor(X_test, dtype=torch.float32).to(device)
        predicted_values = model(inputs).cpu().numpy()

    # Calculate metrics
    mae = mean_absolute_error(actual_values, predicted_values)
    rmse = np.sqrt(mean_squared_error(actual_values, predicted_values))
    r2 = r2_score(actual_values, predicted_values)

    print("\nOfficial NASA FD001 Test Results")
    print("--------------------------------")
    print(f"Test engines: {len(test_ids)}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    # Save engine-wise predictions
    results = pd.DataFrame({
        "engine_id": test_ids,
        "actual_RUL": actual_values,
        "predicted_RUL": predicted_values,
        "absolute_error": np.abs(actual_values - predicted_values),
    })

    results.to_csv("reports/test_predictions.csv", index=False)

    # Save graph
    upper_limit = max(
        float(actual_values.max()),
        float(predicted_values.max()),
    ) + 5

    plt.figure(figsize=(8, 6))
    plt.scatter(actual_values, predicted_values, alpha=0.6)
    plt.plot(
        [0, upper_limit],
        [0, upper_limit],
        linestyle="--",
    )
    plt.xlabel("Official Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.title("Official NASA FD001 Test: Actual vs Predicted RUL")
    plt.tight_layout()
    plt.savefig(
        "reports/figures/official_test_actual_vs_predicted.png",
        dpi=150,
    )
    plt.close()

    print("\nSaved: reports/test_predictions.csv")
    print("Saved: reports/figures/official_test_actual_vs_predicted.png")


if __name__ == "__main__":
    evaluate_test()
