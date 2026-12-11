
"""Training pipeline for the failure-risk LSTM classifier."""

import numpy as np
import torch
import torch.nn as nn
import yaml
import joblib

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from src.prepare_data import prepare_risk_training_data
from src.risk_model import FailureRiskLSTM


def create_data_loaders(batch_size, seed):
    """Prepare tensors and create data loaders."""

    X_train, y_train, X_val, y_val, scaler = (
        prepare_risk_training_data(
            random_state=seed
        )
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    X_val = torch.tensor(X_val, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    print("\nRisk data loaders created successfully!")
    print("Training sequences:", len(train_dataset))
    print("Validation sequences:", len(val_dataset))

    return train_loader, val_loader, scaler


def main():
    # 1. Load configuration
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = config["project"]["seed"]

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 2. Select device
    requested_device = config["project"]["device"]

    if requested_device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(requested_device)

    print("Training device:", device)

    # 3. Read configuration
    training_config = config["training"]
    model_config = config["model"]

    # 4. Prepare data
    train_loader, val_loader, scaler = create_data_loaders(
        batch_size=training_config["batch_size"],
        seed=seed,
    )

    # 5. Initialize model
    sample_inputs, _ = next(iter(train_loader))
    input_size = sample_inputs.shape[-1]

    model = FailureRiskLSTM(
        input_size=input_size,
        hidden_size=model_config["hidden_size"],
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"],
    ).to(device)

    # 6. Handle class imbalance
    all_train_labels = torch.cat(
        [labels for _, labels in train_loader]
    )

    positive_count = all_train_labels.sum()
    negative_count = len(all_train_labels) - positive_count

    if positive_count == 0 or negative_count == 0:
        raise ValueError(
            "Training data must contain both classes."
        )

    pos_weight = negative_count / positive_count

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight.to(device)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
    )

    print("Positive labels:", int(positive_count.item()))
    print("Negative labels:", int(negative_count.item()))
    print("Positive class weight:", round(pos_weight.item(), 4))

    # 7. Training settings
    epochs = training_config["epochs"]
    patience = training_config["patience"]
    gradient_clip = training_config["gradient_clip"]

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # 8. Create model directory
    checkpoint_dir = Path("models")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / "best_risk_lstm.pt"
    scaler_path = checkpoint_dir / "risk_scaler.joblib"

    joblib.dump(scaler, scaler_path)

    print("Risk scaler saved at:", scaler_path)

    # 9. Training loop
    for epoch in range(epochs):

        model.train()
        total_train_loss = 0.0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                gradient_clip,
            )

            optimizer.step()

            total_train_loss += loss.item() * batch_X.size(0)

        train_loss = (
            total_train_loss / len(train_loader.dataset)
        )

        # 10. Validation
        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                logits = model(batch_X)
                loss = criterion(logits, batch_y)

                total_val_loss += loss.item() * batch_X.size(0)

        val_loss = (
            total_val_loss / len(val_loader.dataset)
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )

        # 11. Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "input_size": input_size,
                    "failure_horizon": config["data"]["failure_horizon"],
                    "threshold": config["alarms"]["threshold"],
                    "pos_weight": pos_weight.item(),
                    "best_val_loss": best_val_loss,
                },
                checkpoint_path,
            )

            print("Best risk model saved!")

        else:
            epochs_without_improvement += 1

        # 12. Early stopping
        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    print("\nFailure-risk training completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Best model:", checkpoint_path)


if __name__ == "__main__":
    main()
