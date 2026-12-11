
import torch
import numpy as np
import yaml

from src.prepare_data import prepare_risk_training_data
from src.risk_model import FailureRiskLSTM
from src.alarm_system import generate_persistent_alarms


def main():

    # 1. Prepare validation data and metadata
    (
        _,
        _,
        X_val,
        y_val,
        _,
        val_ids,
        val_cycles,
        val_rul
    ) = prepare_risk_training_data(
        return_rul_metadata=True
    )

    # 2. Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nEvaluation device:", device)

    # 3. Load trained risk model
    checkpoint = torch.load(
        "models/best_risk_lstm.pt",
        map_location=device,
        weights_only=True
    )

    model_config = checkpoint.get("model_config", {})

    model = FailureRiskLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=model_config.get("hidden_size", 64),
        num_layers=model_config.get("num_layers", 2),
        dropout=model_config.get("dropout", 0.2)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 4. Generate risk probabilities
    X_val = torch.tensor(
        X_val,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():
        logits = model(X_val)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    # 5. Load alarm configuration
    with open("config.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    threshold = config["alarms"]["threshold"]
    persistence_k = config["alarms"]["persistence_k"]

    # 6. Generate persistent alarms
    alarms = generate_persistent_alarms(
        probabilities=probabilities,
        engine_ids=val_ids,
        cycles=val_cycles,
        threshold=threshold,
        persistence_k=persistence_k
    )

    # 7. Evaluate alarm results
    y_true = np.asarray(y_val).astype(int)

    true_alarms = np.sum((alarms == 1) & (y_true == 1))
    false_alarms = np.sum((alarms == 1) & (y_true == 0))
    missed_risks = np.sum((alarms == 0) & (y_true == 1))
    correctly_rejected = np.sum((alarms == 0) & (y_true == 0))

    total_alarms = int(alarms.sum())

    # 8. Count unique alarm events
    unique_alarm_events = 0

    for engine_id in np.unique(val_ids):

        indices = np.where(
            np.asarray(val_ids) == engine_id
        )[0]

        indices = indices[
            np.argsort(np.asarray(val_cycles)[indices])
        ]

        previous_alarm = 0

        for index in indices:

            current_alarm = alarms[index]

            if current_alarm == 1 and previous_alarm == 0:
                unique_alarm_events += 1

            previous_alarm = current_alarm

    # 9. Calculate first alarm warning lead time per engine
    warning_lead_times = []

    for engine_id in np.unique(val_ids):

        indices = np.where(
            np.asarray(val_ids) == engine_id
        )[0]

        indices = indices[
            np.argsort(np.asarray(val_cycles)[indices])
        ]

        engine_alarms = alarms[indices]

        alarm_indices = np.where(engine_alarms == 1)[0]

        if len(alarm_indices) > 0:

            first_alarm_index = indices[alarm_indices[0]]

            lead_time = float(val_rul[first_alarm_index])

            warning_lead_times.append(lead_time)

    # 10. Display alarm evaluation
    print("\nPersistent Alarm Evaluation")
    print("-" * 45)

    print("Threshold:", threshold)
    print("Persistence cycles:", persistence_k)

    print("\nAlarm Results")
    print("True Alarms:", true_alarms)
    print("False Alarms:", false_alarms)
    print("Missed Risks:", missed_risks)
    print("Correctly Rejected:", correctly_rejected)
    print("Total Alarm Windows:", total_alarms)
    print("Unique Alarm Events:", unique_alarm_events)

    # 11. Display warning lead-time evaluation
    print("\nWarning Lead-Time Evaluation")

    if warning_lead_times:

        print("Engines with alarms:", len(warning_lead_times))

        print(
            "Average warning lead time:",
            round(float(np.mean(warning_lead_times)), 2),
            "cycles"
        )

        print(
            "Minimum warning lead time:",
            round(float(np.min(warning_lead_times)), 2),
            "cycles"
        )

        print(
            "Maximum warning lead time:",
            round(float(np.max(warning_lead_times)), 2),
            "cycles"
        )

    else:
        print("No persistent alarms generated.")


if __name__ == "__main__":
    main()
