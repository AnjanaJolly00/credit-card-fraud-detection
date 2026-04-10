import numpy as np

def prepare_features(transaction, scaler):
    amount_time = scaler.transform([[transaction["Amount"], transaction["Time"]]])

    features = np.array([[
        transaction["V1"], transaction["V2"], transaction["V3"], transaction["V4"],
        transaction["V5"], transaction["V6"], transaction["V7"], transaction["V8"],
        transaction["V9"], transaction["V10"], transaction["V11"], transaction["V12"],
        transaction["V13"], transaction["V14"], transaction["V15"], transaction["V16"],
        transaction["V17"], transaction["V18"], transaction["V19"], transaction["V20"],
        transaction["V21"], transaction["V22"], transaction["V23"], transaction["V24"],
        transaction["V25"], transaction["V26"], transaction["V27"], transaction["V28"],
        amount_time[0][0], amount_time[0][1]
    ]])

    return features


def predict_transaction(transaction, model, scaler, threshold=0.5):
    features = prepare_features(transaction, scaler)
    proba = model.predict_proba(features)[0][1]
    is_fraud = proba > threshold

    if proba < 0.3:
        risk = "LOW"
    elif proba < 0.6:
        risk = "MEDIUM"
    elif proba < 0.8:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    return {
    "model_name": "LightGBM Fraud Detector",
    "model_version": "1.0.0",
    "is_fraud": bool(is_fraud),
    "fraud_probability": round(float(proba), 4),
    "risk_level": risk,
    "threshold_used": threshold
}