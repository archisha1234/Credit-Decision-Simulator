# Credit Decision Simulator

A credit risk modeling and loan exposure decisioning pipeline built on the Home Credit Default Risk dataset. It trains a calibrated XGBoost probability-of-default (PD) model, explains individual predictions with SHAP, and simulates risk-adjusted loan exposure decisions.

## Project Structure

```text
Credit Decision Simulator/
├── data/                       # Place application_train.csv here (gitignored)
├── notebooks/                  # Exploratory notebooks
├── src/
│   ├── calibration.py          # Shared log-odds & Platt-scaling helpers
│   ├── model.py                # Train XGBoost + Platt calibrator and save artifacts
│   ├── simulator.py            # Risk-adjusted expected value & exposure optimizer
│   ├── run_decision.py         # Run a decision simulation for a sample customer
│   ├── explain.py              # SHAP feature-level risk explanation for a customer
│   ├── evaluate_calibration.py # Compare raw vs. calibrated PD & Brier score by decile
│   └── evaluate_decisions.py   # Evaluate approval rate & exposure across risk thresholds
├── tests/
│   └── test_simulator.py       # Unit tests for decision simulation & calibration helpers
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows PowerShell
   .\venv\Scripts\Activate.ps1
   # macOS / Linux
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download `application_train.csv` (from the Kaggle *Home Credit Default Risk* dataset) and place it at:
   ```text
   data/application_train.csv
   ```

## Usage

Run commands from the repository root:

- **Train and calibrate the model** (saves `src/credit_model.pkl` and `src/calibrator.pkl`):
  ```bash
  python src/model.py
  ```

- **Simulate a credit decision for a customer**:
  ```bash
  python src/run_decision.py --customer-index 10000
  ```

- **Explain a customer's risk drivers with SHAP**:
  ```bash
  python src/explain.py --customer-index 0 --top-n 10
  ```

- **Evaluate calibration performance**:
  ```bash
  python src/evaluate_calibration.py
  ```

- **Evaluate threshold sensitivity across a 1,000-customer sample**:
  ```bash
  python src/evaluate_decisions.py
  ```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
