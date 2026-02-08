from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

DATA_URL = "https://community.watsonanalytics.com/wp-content/uploads/2015/03/WA_Fn-UseC_-Telco-Customer-Churn.csv"
RAW_CSV_PATH = DATA_DIR / "telco_churn.csv"
RAW_XLSX_PATH = DATA_DIR / "telco_churn.xlsx"

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"
CATEGORY_LEVELS_PATH = ARTIFACTS_DIR / "category_levels.json"
EXAMPLE_INPUT_PATH = ARTIFACTS_DIR / "example_input.json"
