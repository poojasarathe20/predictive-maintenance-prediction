# Predictive Maintenance from Sensor Sequences

An AI/ML project that uses Long Short-Term Memory (LSTM) neural networks to predict the remaining useful life (RUL) of equipment and estimate its failure risk from historical sensor sequences.

## Project Overview

Unexpected equipment failures can cause downtime, maintenance costs, and operational disruption.

This project uses sequential machine sensor readings from the NASA C-MAPSS FD001 dataset to:

- Predict Remaining Useful Life (RUL).
- Estimate equipment failure risk within the next 30 cycles.
- Generate persistent alarms to reduce isolated false alerts.
- Visualize predictions, sensor trends, alarms, and model performance through an interactive Streamlit dashboard.

## Dashboard Preview

### 1. Overview
![Dashboard Overview](screenshots/dashboard_overview.png)

### 2. RUL Prediction
![RUL Prediction](screenshots/rul_prediction.png)

### 3. Failure Risk
![Failure Risk](screenshots/failure_risk.png)

### 4. Sensor Monitoring
![Sensor Monitoring](screenshots/sensor_monitoring.png)

### 5. Alarm Center
![Alarm Center](screenshots/alarm_center.png)

### 6. Model Performance
![Model Performance](screenshots/model_performance.png)

## Key Features

- LSTM-based RUL prediction.
- LSTM-based failure-risk classification.
- Engine-wise data splitting to reduce data leakage.
- Sensor preprocessing and normalization.
- Persistent alarm generation.
- False alarm and missed-risk evaluation.
- Interactive six-page Streamlit dashboard.

## Technology Stack

- Python
- PyTorch
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Plotly
- Matplotlib
- Joblib

## Dataset

**NASA C-MAPSS — FD001**

The project uses the FD001 subset of the NASA Commercial Modular Aero-Propulsion System Simulation dataset.

The data contains sensor measurements collected over engine operating cycles.

Place the required dataset files in:

```text
data/
└── raw/
    ├── train_FD001.txt
    ├── test_FD001.txt
    └── RUL_FD001.txt
```

The raw dataset is not included in this repository. Obtain it from the NASA Prognostics Data Repository.

## Model Architecture

The project uses two LSTM models:

### 1. RUL Prediction

Predicts the estimated number of remaining operating cycles before an engine reaches its end of useful life.

- Input: Sequential sensor readings.
- Architecture: Two-layer LSTM.
- Hidden size: 64.
- Sequence length: 30 cycles.
- RUL label cap: 125 cycles.

### 2. Failure-Risk Prediction

Estimates whether an engine is within the next 30 cycles of its failure threshold.

- Input: Sequential sensor readings.
- Architecture: Two-layer LSTM.
- Hidden size: 64.
- Output: Failure-risk probability.
- Classification threshold: 0.50.

## Model Performance

### RUL Prediction

| Metric | Validation | Official Test |
|---|---:|---:|
| MAE | 10.5998 | 12.1164 |
| RMSE | 13.9940 | 16.0755 |
| R² | 0.8878 | 0.8504 |

### Failure-Risk Classification

Validation results at a threshold of 0.50:

| Metric | Result |
|---|---:|
| Accuracy | 96.42% |
| Precision | 84.42% |
| Recall | 97.85% |
| F1-score | 90.64% |
| ROC-AUC | 99.55% |

Note: These failure-risk classification metrics are calculated on validation sequences, not the official NASA test set.

## Persistent Alarm Evaluation

The alarm system requires the predicted failure risk to remain above the configured threshold for three consecutive cycles.

Validation results:

| Measure | Result |
|---|---:|
| True alarm windows | 446 |
| False alarm windows | 59 |
| Missed risk windows | 19 |
| Correctly rejected windows | 2,103 |
| Unique alarm episodes | 17 |
| Average first-alarm lead time | 34.27 cycles |

The alarm evaluation uses validation data. Alarm windows and unique alarm episodes are different measures.

False alarms may lead to unnecessary inspections, while missed risks may delay maintenance. The alarm system uses persistence to reduce alerts caused by isolated high-risk predictions.

## Dashboard

The Streamlit dashboard contains six sections:

1. Overview
2. RUL Prediction
3. Failure Risk
4. Sensor Monitoring
5. Alarm Center
6. Model Performance

The dashboard provides interactive visualizations of historical sensor data and model predictions. It is an offline, historical-data demonstration rather than a live industrial monitoring system.

## Project Structure

```text
predictive-maintenance-prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_lstm.pt
│   ├── best_risk_lstm.pt
│   ├── scaler.joblib
│   └── risk_scaler.joblib
│
├── reports/
│
├── src/
│   ├── alarm_system.py
│   ├── data_loader.py
│   ├── evaluate_alarms.py
│   ├── evaluate_risk.py
│   ├── evaluate_test.py
│   ├── features.py
│   ├── model.py
│   ├── prepare_data.py
│   ├── preprocessing.py
│   ├── risk_model.py
│   └── train_risk.py
│
├── tests/
├── config.yaml
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/poojasarathe20/predictive-maintenance-prediction.git
cd predictive-maintenance-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment on Windows

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the NASA FD001 dataset

Place the required dataset files inside `data/raw/`.

### 6. Run the dashboard

```bash
python -m streamlit run app/app.py
```

The dashboard will open in your browser.

## Future Improvements

- Evaluate failure-risk classification on the official NASA test set.
- Add engine-level event-matched alarm evaluation.
- Experiment with GRU and Transformer architectures.
- Improve model explainability.
- Explore deployment options for industrial monitoring.

## Author

Developed as a machine learning project focused on predictive maintenance using sequential sensor data.

## Acknowledgements

Dataset: NASA Prognostics Data Repository — C-MAPSS.