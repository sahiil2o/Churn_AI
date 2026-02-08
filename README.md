# Churn Prediction + Explainability (API + Dashboard)

This project predicts customer churn for a telecom company using a real public dataset (IBM Telco Customer Churn). It provides:
- A training pipeline with XGBoost
- A FastAPI prediction service
- A Streamlit dashboard with model insights

## Why XGBoost?
XGBoost (Extreme Gradient Boosting) is a high-performance ensemble method that builds many small decision trees sequentially to correct previous errors. It is fast, handles non-linear relationships well, and often performs strongly on tabular data.

## Project Layout
- `src/train.py` Train model, save artifacts
- `src/serve_api.py` FastAPI service
- `src/dashboard.py` Streamlit dashboard
- `artifacts/` Saved model and metadata
- `data/` Raw dataset cache

## Quickstart

1. Install dependencies
```bash
pip install -r requirements.txt
```

2. Train the model
```bash
python src/train.py
```

3. Run the API
```bash
uvicorn serve_api:app --reload --app-dir src
```

4. Run the dashboard
```bash
streamlit run src/dashboard.py
```

## Results
Latest training run metrics (from `artifacts/metrics.json`):
- ROC-AUC: `0.8517`
- PR-AUC: `0.6706`
- Accuracy: `0.7622`
- F1: `0.6355`
- Positive rate: `0.2654`

## API Example
Use the saved example payload:
```bash
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d @artifacts/example_input.json
```

## Screenshots
Add screenshots here after running the dashboard:
- `docs/dashboard_home.png`
- `docs/feature_importance.png`

## Dataset
IBM Telco Customer Churn dataset (CSV) is downloaded directly from IBM's public sample datasets.

## Notes
- The training script caches the CSV in `data/` so it is only downloaded once.
- The dashboard uses saved artifacts for consistent predictions.
