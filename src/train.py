
"""Training pipeline for the predictive maintenance LSTM model."""

import numpy as np
import torch

from pathlib import Path
import yaml

from src.model import LSTMRegressor
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit

from src.prepare_data import prepare_data


def create_data_loaders(
    batch_size=128,
    validation_size=0.15,
    random_state=42,
):
    """Create leakage-safe training and validation data loaders."""

    (
        X_train,
        y_train,
        X_test,
        train_ids,
        train_cycles,
        test_ids,
        test_cycles,
        scaler,
    ) = prepare_data()

    # Split by engine ID, not by individual sequences
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state,
    )

    train_indices, val_indices = next(
        splitter.split(
            X_train,
            y_train,
            groups=train_ids,
        )
    )

    # Convert data to PyTorch tensors
    X_train_tensor = torch.tensor(
        X_train[train_indices],
        dtype=torch.float32,
    )

    y_train_tensor = torch.tensor(
        y_train[train_indices],
        dtype=torch.float32,
    )

    X_val_tensor = torch.tensor(
        X_train[val_indices],
        dtype=torch.float32,
    )

    y_val_tensor = torch.tensor(
        y_train[val_indices],
        dtype=torch.float32,
    )

    # Create datasets
    train_dataset = TensorDataset(
        X_train_tensor,
        y_train_tensor,
    )

    val_dataset = TensorDataset(
        X_val_tensor,
        y_val_tensor,
    )

    # Create data loaders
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

    train_engines = set(
        np.array(train_ids)[train_indices]
    )

    val_engines = set(
        np.array(train_ids)[val_indices]
    )

    print("\nData loaders created successfully!")
    print("Training sequences:", len(train_dataset))
    print("Validation sequences:", len(val_dataset))
    print("Training engines:", len(train_engines))
    print("Validation engines:", len(val_engines))
    print(
        "Engine overlap:",
        len(train_engines.intersection(val_engines)),
    )

    return train_loader, val_loader


def train_model():
    """Train the LSTM model with early stopping."""

    # 1. Load configuration
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = config["project"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 2. Select device
    requested_device = config["project"]["device"]

    if requested_device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(requested_device)

    print("Training device:", device)

    # 3. Read training settings
    training_config = config["training"]
    model_config = config["model"]

    # 4. Create data loaders
    train_loader, val_loader = create_data_loaders(
        batch_size=training_config["batch_size"],
        validation_size=config["data"]["validation_ratio"],
        random_state=seed,
    )

    # 5. Create LSTM model
    sample_inputs, _ = next(iter(train_loader))
    input_size = sample_inputs.shape[-1]

    model = LSTMRegressor(
        input_size=input_size,
        hidden_size=model_config["hidden_size"],
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"],
    ).to(device)

    # 6. Define loss and optimizer
    criterion = torch.nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
    )

    epochs = training_config["epochs"]
    patience = training_config["patience"]
    gradient_clip = training_config["gradient_clip"]

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # 7. Create checkpoint directory
    checkpoint_dir = Path("models")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / "best_lstm.pt"

    # 8. Training loop
    for epoch in range(epochs):

        model.train()
        total_train_loss = 0.0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(inputs)
            loss = criterion(predictions, targets)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                gradient_clip,
            )

            optimizer.step()

            total_train_loss += loss.item() * inputs.size(0)

        train_loss = total_train_loss / len(train_loader.dataset)

        # 9. Validation loop
        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                predictions = model(inputs)
                loss = criterion(predictions, targets)

                total_val_loss += loss.item() * inputs.size(0)

        val_loss = total_val_loss / len(val_loader.dataset)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )

        # 10. Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "input_size": input_size,
                    "best_val_loss": best_val_loss,
                },
                checkpoint_path,
            )

            print("Best model checkpoint saved.")

        else:
            epochs_without_improvement += 1

        # 11. Early stopping
        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break

    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best model saved at: {checkpoint_path}")


if __name__ == "__main__":
        train_model()
