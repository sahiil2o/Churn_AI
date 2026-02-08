import json
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from constants import MODEL_PATH, METRICS_PATH, FEATURE_IMPORTANCE_PATH, ARTIFACTS_DIR
from data_utils import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ]
    )
    return preprocessor


def build_model(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=42,
    )


def train_model(df: pd.DataFrame) -> Pipeline:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    neg, pos = np.bincount(y_train)
    scale_pos_weight = float(neg / max(pos, 1))

    preprocessor = build_preprocessor()
    model = build_model(scale_pos_weight)

    clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_val, y_proba),
        "pr_auc": average_precision_score(y_val, y_proba),
        "accuracy": accuracy_score(y_val, y_pred),
        "f1": f1_score(y_val, y_pred),
        "positive_rate": float(y.mean()),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_feature_importance(clf)

    dump(clf, MODEL_PATH)
    return clf


def save_feature_importance(clf: Pipeline) -> None:
    preprocessor = clf.named_steps["preprocessor"]
    model = clf.named_steps["model"]

    num_features = NUMERIC_COLS
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = cat_encoder.get_feature_names_out(CATEGORICAL_COLS)
    feature_names = list(num_features) + list(cat_feature_names)

    importances = model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values(by="importance", ascending=False)

    df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)


def load_model() -> Pipeline:
    return load(MODEL_PATH)
