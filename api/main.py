from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import sys

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import predict_transaction

app = FastAPI(title="Fraud Detection API", version="1.0.0")

# load artifacts
model = joblib.load("models/lgbm_fraud.pkl")
scaler = joblib.load("models/scaler.pkl")


class Transaction(BaseModel):
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float
    Time: float


@app.get("/")
def home():
    return {"message": "Fraud Detection API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "LightGBM",
        "version": "1.0.0"
    }


@app.get("/model-info")
def model_info():
    return {
        "model_name": "LightGBM Fraud Detector",
        "model_version": "1.0.0",
        "threshold": 0.5,
        "features": [
            "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
            "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
            "V21","V22","V23","V24","V25","V26","V27","V28","Amount","Time"
        ]
    }


@app.post("/predict")
def predict(tx: Transaction):
    data = tx.model_dump()

    logger.info(f"Received transaction: Amount={data['Amount']}, Time={data['Time']}")

    result = predict_transaction(data, model, scaler, threshold=0.4)

    logger.info(f"Prediction: {result}")

    return result