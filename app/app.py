
"""Predictive Maintenance AI Dashboard."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import load_dataset
from src.preprocessing import (
    add_rul_labels,
    add_failure_risk_labels,
    clean_sensor_data,
)
from src.features import select_sensor_features, create_sequences
from src.model import LSTMRegressor
from src.risk_model import FailureRiskLSTM
from src.alarm_system import generate_persistent_alarms


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #08111f, #111c32);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background: #101a2c;
}

[data-testid="stMetric"] {
    background: #17263d;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #29405e;
    animation: fadeIn 0.8s ease-in-out;
}

h1, h2, h3 {
    color: #e2e8f0;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
}

.stButton button {
    border-radius: 10px;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

@st.cache_data
def load_project_config():
    with open("config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# --------------------------------------------------
# LOAD AND PREPARE VALIDATION DATA
# --------------------------------------------------

@st.cache_data
def prepare_dashboard_data():

    config = load_project_config()

    train, _ = load_dataset("FD001")

    train = add_rul_labels(
        train,
        rul_cap=config["data"]["rul_cap"],
    )

    train = add_failure_risk_labels(
        train,
        failure_horizon=config["data"]["failure_horizon"],
    )

    # Reproduce the original leakage-safe split.
    engine_ids = np.array(sorted(train["unit"].unique()))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=42,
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

    train_clean = clean_sensor_data(train_raw)

    val_clean = clean_sensor_data(
        val_raw,
        drop_constant_sensors=False,
    )

    features = select_sensor_features(train_clean)

    # Load the two independently trained scalers.
    rul_scaler = joblib.load("models/scaler.joblib")
    risk_scaler = joblib.load("models/risk_scaler.joblib")

    # Verify that both scalers use the same feature order.
    rul_features = list(rul_scaler.feature_names_in_)
    risk_features = list(risk_scaler.feature_names_in_)

    if features != rul_features or features != risk_features:
        raise ValueError(
            "Sensor feature order does not match the saved model scalers."
        )

    window_length = config["features"]["window_length"]

    # RUL-scaled sequences.
    rul_scaled = val_clean.copy()
    rul_scaled[features] = rul_scaler.transform(
        val_clean[features]
    )

    X_rul, y_rul, rul_ids, rul_cycles = create_sequences(
        rul_scaled,
        features,
        window_length=window_length,
        target_column="RUL",
    )

    # Failure-risk-scaled sequences.
    risk_scaled = val_clean.copy()
    risk_scaled[features] = risk_scaler.transform(
        val_clean[features]
    )

    X_risk, y_risk, risk_ids, risk_cycles = create_sequences(
        risk_scaled,
        features,
        window_length=window_length,
        target_column="failure_risk",
    )

    X_rul = np.asarray(X_rul, dtype=np.float32)
    X_risk = np.asarray(X_risk, dtype=np.float32)

    y_rul = np.asarray(y_rul, dtype=np.float32)
    y_risk = np.asarray(y_risk, dtype=np.int64)

    # Verify that both models receive matching engine sequences.
    if not (
        np.array_equal(rul_ids, risk_ids)
        and np.array_equal(rul_cycles, risk_cycles)
    ):
        raise ValueError("RUL and risk sequence metadata do not match.")

    if len(X_rul) != len(X_risk):
        raise ValueError("RUL and risk sequence counts do not match.")

    return (
        X_rul,
        y_rul,
        X_risk,
        y_risk,
        np.asarray(rul_ids),
        np.asarray(rul_cycles),
        val_clean,
        features,
    )


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    device = torch.device("cpu")

    rul_checkpoint = torch.load(
        "models/best_lstm.pt",
        map_location=device,
        weights_only=True,
    )

    risk_checkpoint = torch.load(
        "models/best_risk_lstm.pt",
        map_location=device,
        weights_only=True,
    )

    rul_config = rul_checkpoint["model_config"]
    risk_config = risk_checkpoint["model_config"]

    rul_model = LSTMRegressor(
        input_size=rul_checkpoint["input_size"],
        hidden_size=rul_config["hidden_size"],
        num_layers=rul_config["num_layers"],
        dropout=rul_config["dropout"],
    ).to(device)

    rul_model.load_state_dict(
        rul_checkpoint["model_state_dict"]
    )

    risk_model = FailureRiskLSTM(
        input_size=risk_checkpoint["input_size"],
        hidden_size=risk_config["hidden_size"],
        num_layers=risk_config["num_layers"],
        dropout=risk_config["dropout"],
    ).to(device)

    risk_model.load_state_dict(
        risk_checkpoint["model_state_dict"]
    )

    rul_model.eval()
    risk_model.eval()

    return rul_model, risk_model, risk_checkpoint, device


# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

@st.cache_data
def generate_predictions():

    (
        X_rul,
        y_rul,
        X_risk,
        y_risk,
        engine_ids,
        cycles,
        raw_data,
        features,
    ) = prepare_dashboard_data()

    rul_model, risk_model, risk_checkpoint, device = load_models()

    with torch.no_grad():

        rul_inputs = torch.tensor(
            X_rul,
            dtype=torch.float32,
            device=device,
        )

        risk_inputs = torch.tensor(
            X_risk,
            dtype=torch.float32,
            device=device,
        )

        rul_predictions = rul_model(rul_inputs).cpu().numpy()

        risk_logits = risk_model(risk_inputs)

        risk_probabilities = (
            torch.sigmoid(risk_logits).cpu().numpy()
        )

    rul_predictions = np.clip(
        rul_predictions,
        0,
        125,
    )

    config = load_project_config()

    threshold = float(
        risk_checkpoint.get(
            "threshold",
            config["alarms"]["threshold"],
        )
    )

    persistence = config["alarms"]["persistence_k"]

    alarms = generate_persistent_alarms(
        risk_probabilities,
        engine_ids,
        cycles,
        threshold=threshold,
        persistence_k=persistence,
    )

    results = pd.DataFrame({
        "engine_id": engine_ids,
        "cycle": cycles,
        "actual_RUL": y_rul,
        "predicted_RUL": rul_predictions,
        "actual_risk": y_risk,
        "risk_probability": risk_probabilities,
        "alarm": alarms,
    })

    return results, raw_data, features, threshold


# --------------------------------------------------
# DASHBOARD DATA
# --------------------------------------------------

st.title("⚙️ Predictive Maintenance AI")

st.caption(
    "NASA C-MAPSS FD001 | LSTM-based Equipment Health Monitoring"
)

try:

    with st.spinner("Loading trained models and sensor data..."):

        results, raw_data, features, threshold = generate_predictions()

        rul_model, risk_model, risk_checkpoint, device = load_models()

except Exception as error:

    st.error("Dashboard initialization failed.")

    st.exception(error)

    st.stop()


# --------------------------------------------------
# METRICS
# --------------------------------------------------

rul_mae = mean_absolute_error(
    results["actual_RUL"],
    results["predicted_RUL"],
)

rul_rmse = np.sqrt(
    mean_squared_error(
        results["actual_RUL"],
        results["predicted_RUL"],
    )
)

rul_r2 = r2_score(
    results["actual_RUL"],
    results["predicted_RUL"],
)

risk_actual = results["actual_risk"]
risk_predicted = (
    results["risk_probability"] >= threshold
).astype(int)

risk_accuracy = accuracy_score(
    risk_actual,
    risk_predicted,
)

risk_precision = precision_score(
    risk_actual,
    risk_predicted,
    zero_division=0,
)

risk_recall = recall_score(
    risk_actual,
    risk_predicted,
    zero_division=0,
)

risk_f1 = f1_score(
    risk_actual,
    risk_predicted,
    zero_division=0,
)

alarm_actual = results["actual_risk"]
alarm_predicted = results["alarm"].astype(int)

tn, fp, fn, tp = confusion_matrix(
    alarm_actual,
    alarm_predicted,
    labels=[0, 1],
).ravel()

alarm_events = 0

for engine_id, group in results.groupby("engine_id"):

    values = group.sort_values("cycle")["alarm"].to_numpy()

    alarm_events += int(
        np.sum(
            (values == 1)
            & (np.r_[0, values[:-1]] == 0)
        )
    )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "RUL Prediction",
        "Failure Risk",
        "Sensor Monitoring",
        "Alarm Center",
        "Model Performance",
    ],
)

st.sidebar.divider()

st.sidebar.success("Both trained models loaded")

st.sidebar.caption("Dataset: NASA FD001")

st.sidebar.caption("Device: CPU")

st.sidebar.caption(
    f"Validation engines: {results['engine_id'].nunique()}"
)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.subheader("Equipment Health Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Engines Monitored",
        results["engine_id"].nunique(),
    )

    col2.metric(
        "Average Failure Risk",
        f"{results['risk_probability'].mean() * 100:.1f}%",
    )

    col3.metric(
        "Average Predicted RUL",
        f"{results['predicted_RUL'].mean():.1f} cycles",
    )

    col4.metric(
        "Alarm Events",
        alarm_events,
    )

    st.divider()

    st.subheader("System Status")

    left, right = st.columns(2)

    with left:

        st.success("RUL Prediction Model: Loaded")

        st.success("Failure Risk Model: Loaded")

        st.info("Sensor preprocessing: Completed")

    with right:

        st.warning("Monitoring Mode: Historical Dataset")

        st.info("Dataset: NASA C-MAPSS FD001")

        st.info("Validation split: Engine-wise")

    st.divider()

    st.subheader("Failure Risk Distribution")

    fig = px.histogram(
        results,
        x="risk_probability",
        nbins=30,
        title="Predicted Failure Risk Distribution",
    )

    fig.add_vline(
        x=threshold,
        line_dash="dash",
        annotation_text="Alarm threshold",
    )

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# RUL PREDICTION
# --------------------------------------------------

elif page == "RUL Prediction":

    st.subheader("Remaining Useful Life Prediction")

    engines = sorted(results["engine_id"].unique())

    selected_engine = st.selectbox(
        "Select Engine",
        engines,
        key="rul_engine",
    )

    engine_data = results[
        results["engine_id"] == selected_engine
    ].sort_values("cycle")

    latest = engine_data.iloc[-1]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted RUL",
        f"{latest['predicted_RUL']:.1f} cycles",
    )

    col2.metric(
        "Actual RUL",
        f"{latest['actual_RUL']:.1f} cycles",
    )

    col3.metric(
        "Absolute Error",
        f"{abs(latest['actual_RUL'] - latest['predicted_RUL']):.1f} cycles",
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=engine_data["cycle"],
            y=engine_data["actual_RUL"],
            mode="lines",
            name="Actual RUL",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=engine_data["cycle"],
            y=engine_data["predicted_RUL"],
            mode="lines",
            name="Predicted RUL",
        )
    )

    fig.update_layout(
        title=f"Engine {selected_engine}: RUL over Time",
        xaxis_title="Operating Cycle",
        yaxis_title="Remaining Useful Life",
        template="plotly_dark",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Predictions are generated for validation sequences. "
        "Actual RUL is shown for evaluation."
    )


# --------------------------------------------------
# FAILURE RISK
# --------------------------------------------------

elif page == "Failure Risk":

    st.subheader("Equipment Failure Risk")

    selected_engine = st.selectbox(
        "Select Engine",
        sorted(results["engine_id"].unique()),
        key="risk_engine",
    )

    engine_data = results[
        results["engine_id"] == selected_engine
    ].sort_values("cycle")

    latest = engine_data.iloc[-1]

    probability = latest["risk_probability"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Failure Probability",
        f"{probability * 100:.2f}%",
    )

    col2.metric(
        "Risk Threshold",
        f"{threshold * 100:.0f}%",
    )

    st.progress(float(probability))

    if probability >= threshold:

        st.error("High predicted failure risk")

    else:

        st.success("Below the configured risk threshold")

    fig = px.line(
        engine_data,
        x="cycle",
        y="risk_probability",
        title=f"Engine {selected_engine}: Failure Risk over Time",
        labels={
            "cycle": "Operating Cycle",
            "risk_probability": "Failure Probability",
        },
    )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        annotation_text="Risk threshold",
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# SENSOR MONITORING
# --------------------------------------------------

elif page == "Sensor Monitoring":

    st.subheader("NASA Sensor Monitoring")

    selected_engine = st.selectbox(
        "Select Engine",
        sorted(raw_data["unit"].unique()),
        key="sensor_engine",
    )

    sensor_columns = [
        column for column in features
        if column in raw_data.columns
    ]

    selected_sensor = st.selectbox(
        "Select Sensor",
        sensor_columns,
    )

    sensor_data = raw_data[
        raw_data["unit"] == selected_engine
    ].sort_values("cycle")

    fig = px.line(
        sensor_data,
        x="cycle",
        y=selected_sensor,
        title=f"Engine {selected_engine}: {selected_sensor}",
        labels={
            "cycle": "Operating Cycle",
            selected_sensor: "Sensor Reading",
        },
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sensor Data Preview")

    st.dataframe(
        sensor_data[
            ["unit", "cycle"] + sensor_columns
        ].tail(15),
        use_container_width=True,
    )


# --------------------------------------------------
# ALARM CENTER
# --------------------------------------------------

elif page == "Alarm Center":

    st.subheader("Persistent Alarm Center")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("True Alarm Windows", int(tp))

    col2.metric("False Alarm Windows", int(fp))

    col3.metric("Missed Risk Windows", int(fn))

    col4.metric("Unique Alarm Events", alarm_events)

    st.divider()

    st.subheader("Alarm History")

    event_rows = []

    for engine_id, group in results.groupby("engine_id"):

        group = group.sort_values("cycle")

        previous = group["alarm"].shift(
            1,
            fill_value=0,
        )

        starts = group[
            (group["alarm"] == 1)
            & (previous == 0)
        ]

        for _, row in starts.iterrows():

            event_rows.append({
                "Engine": int(engine_id),
                "Cycle": int(row["cycle"]),
                "Risk Probability": round(
                    float(row["risk_probability"]) * 100,
                    2,
                ),
                "Actual RUL": round(
                    float(row["actual_RUL"]),
                    2,
                ),
            })

    if event_rows:

        st.dataframe(
            pd.DataFrame(event_rows),
            use_container_width=True,
        )

    else:

        st.info("No persistent alarm events were generated.")

    st.caption(
        "True and false alarm windows are calculated against "
        "the validation failure-risk labels."
    )


# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.subheader("Model Performance")

    st.markdown("### RUL Regression Model")

    col1, col2, col3 = st.columns(3)

    col1.metric("Validation MAE", f"{rul_mae:.3f}")

    col2.metric("Validation RMSE", f"{rul_rmse:.3f}")

    col3.metric("Validation R²", f"{rul_r2:.4f}")

    st.divider()

    st.markdown("### Failure Risk Classification")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{risk_accuracy * 100:.2f}%")

    col2.metric("Precision", f"{risk_precision * 100:.2f}%")

    col3.metric("Recall", f"{risk_recall * 100:.2f}%")

    col4.metric("F1 Score", f"{risk_f1:.4f}")

    st.divider()

    st.markdown("### Persistent Alarm Evaluation")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Alarm Precision",
        f"{tp / max(tp + fp, 1) * 100:.2f}%",
    )

    col2.metric(
        "Alarm Recall",
        f"{tp / max(tp + fn, 1) * 100:.2f}%",
    )

    col3.metric(
        "False Positive Rate",
        f"{fp / max(fp + tn, 1) * 100:.2f}%",
    )

    st.caption(
        "All dashboard performance metrics are calculated on "
        "the leakage-safe validation sequences. They are not "
        "official NASA test-set metrics."
    )

    fig = px.scatter(
        results,
        x="actual_RUL",
        y="predicted_RUL",
        title="Actual vs Predicted RUL",
        labels={
            "actual_RUL": "Actual RUL",
            "predicted_RUL": "Predicted RUL",
        },
    )

    fig.update_layout(template="plotly_dark")

    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Predictive Maintenance AI | LSTM + Failure Risk Classification "
    "| NASA C-MAPSS FD001 | Historical Validation Data"
)
