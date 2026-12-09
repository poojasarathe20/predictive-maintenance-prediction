
"""Evaluate the trained LSTM model."""

import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.model import LSTMRegressor
from src.train import create_data_loaders


def evaluate_model():
    # 1. Load configuration
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # 2. Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 3. Load validation data
    _, val_loader, scaler = create_data_loaders(
        batch_size=config["training"]["batch_size"],
        validation_size=config["data"]["validation_ratio"],
        random_state=config["project"]["seed"],
    )

    # 4. Load trained model checkpoint
    checkpoint = torch.load(
        "models/best_lstm.pt",
        map_location=device,
        weights_only=True,
    )

    # 5. Create model
    model = LSTMRegressor(
        input_size=checkpoint["input_size"],
        hidden_size=config["model"]["hidden_size"],
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 6. Generate predictions
    actual_values = []
    predicted_values = []

    with torch.no_grad():
        for inputs, targets in val_loader:
            predictions = model(inputs.to(device))

            actual_values.extend(targets.numpy())
            predicted_values.extend(predictions.cpu().numpy())

    actual_values = np.array(actual_values)
    predicted_values = np.array(predicted_values)

    # 7. Calculate evaluation metrics
    mae = mean_absolute_error(actual_values, predicted_values)
    rmse = np.sqrt(mean_squared_error(actual_values, predicted_values))
    r2 = r2_score(actual_values, predicted_values)

    print("\nModel Evaluation Results")
    print("------------------------")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    # 8. Save graph
    plt.figure(figsize=(8, 6))
    plt.scatter(actual_values, predicted_values, alpha=0.4)
    plt.plot([0, 125], [0, 125], linestyle="--")
    plt.xlabel("Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.title("Actual vs Predicted RUL")
    plt.tight_layout()
    plt.savefig(
        "reports/figures/actual_vs_predicted.png",
        dpi=150,
    )
    plt.close()

    print("\nGraph saved: reports/figures/actual_vs_predicted.png")


if __name__ == "__main__":
    evaluate_model()
