# Predictive Maintenance from Sensor Sequences

## Project Plan

### Architecture
- Python and PyTorch
- NASA C-MAPSS dataset (FD001 default)
- LSTM/GRU multi-task model
- Failure risk classification
- Remaining Useful Life regression
- Streamlit dashboard

### File Structure
- PLAN.md
- README.md
- requirements.txt
- pyproject.toml
- config.yaml
- Makefile
- src/data.py
- src/features.py
- src/models.py
- src/train.py
- src/evaluate.py
- src/alarms.py
- src/utils.py
- app/main.py
- tests/
- notebooks/
- data/raw/
- data/processed/
- models/
- reports/figures/
- reports/results.md

## Phase Checklist

- [ ] Phase 0: Setup and configuration
- [ ] Phase 1: Data download and synthetic fallback
- [ ] Phase 2: Preprocessing and feature engineering
- [ ] Phase 3: LSTM/GRU training
- [ ] Phase 4: Baseline models
- [ ] Phase 5: Time-aware evaluation
- [ ] Phase 6: Alarm and false-alarm analysis
- [ ] Phase 7: Streamlit dashboard
- [ ] Phase 8: Tests, Makefile, README and final report

## Quality Requirements
- Fixed random seeds
- No engine-level data leakage
- Reproducible experiments
- Actual computed metrics only
- Unit tests
- Saved model checkpoints
