from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from model_utils import load_model
from schema import CustomerFeatures

app = FastAPI(title="Churn Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = load_model()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: CustomerFeatures):
    data = payload.model_dump()
    if "customerID" in data:
        data.pop("customerID", None)

    df = pd.DataFrame([data])
    proba = float(model.predict_proba(df)[:, 1][0])
    label = int(proba >= 0.5)
    return {
        "churn_probability": proba,
        "churn_label": label,
    }
