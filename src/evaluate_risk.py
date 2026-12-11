
import torch
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
)

from src.prepare_data import prepare_risk_training_data
from src.risk_model import FailureRiskLSTM


def main():

    # 1. Prepare validation data
    _, _, X_val, y_val, _ = prepare_risk_training_data()

    # 2. Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nEvaluation device: {device}")

    # 3. Load best model
    checkpoint = torch.load(
        "models/best_risk_lstm.pt",
        map_location=device,
        weights_only=True,
    )

    model_config = checkpoint.get("model_config", {})

    model = FailureRiskLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=model_config.get("hidden_size", 64),
        num_layers=model_config.get("num_layers", 2),
        dropout=model_config.get("dropout", 0.2),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 4. Generate prediction probabilities
    X_val = torch.tensor(
        X_val,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        logits = model(X_val)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    y_true = np.asarray(y_val).astype(int)

    # 5. Overall evaluation metrics
    auc = roc_auc_score(y_true, probabilities)

    default_predictions = (
        probabilities >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y_true,
        default_predictions
    )

    cm = confusion_matrix(
        y_true,
        default_predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    print("\nOverall Failure-Risk Evaluation")
    print("-" * 45)

    print(f"Accuracy           : {accuracy:.4f}")
    print(f"ROC-AUC            : {auc:.4f}")
    print(f"False Positive Rate: {fpr:.4f}")

    print("\nConfusion Matrix (Threshold = 0.50)")
    print(cm)

    print(f"True Negatives  : {tn}")
    print(f"False Positives : {fp}")
    print(f"False Negatives : {fn}")
    print(f"True Positives  : {tp}")

    # 6. Compare classification thresholds
    print("\nThreshold Comparison")
    print("-" * 85)

    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'False Alarms':<15}"
        f"{'Missed Risk':<12}"
    )

    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        cm = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        )

        false_alarms = cm[0, 1]
        missed_risk = cm[1, 0]

        print(
            f"{threshold:<12.2f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
            f"{false_alarms:<15}"
            f"{missed_risk:<12}"
        )


if __name__ == "__main__":
    main()
