import os
import sys
from fastapi.testclient import TestClient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from api.main import app

client = TestClient(app)

def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"



def test_predict():
    payload = {
        "Time": 513.0,
        "V1": 1.2552580368309,
        "V2": 0.075190219223425,
        "V3": 0.225733321304533,
        "V4": 0.881766282196351,
        "V5": 0.154508081944231,
        "V6": 0.631959782761503,
        "V7": -0.385968299345479,
        "V8": 0.18949281444908,
        "V9": 0.447979747885666,
        "V10": 0.0126205761134492,
        "V11": -1.58447011191314,
        "V12": -0.532828309464289,
        "V13": -0.246747951876443,
        "V14": 0.180213786965038,
        "V15": 1.62427142173903,
        "V16": 0.57527900495267,
        "V17": -0.804792917331849,
        "V18": 0.308130543218758,
        "V19": -0.467710922289359,
        "V20": -0.148843144378416,
        "V21": 0.0884568331004637,
        "V22": 0.321205578627798,
        "V23": -0.235167006385783,
        "V24": -1.32503341990911,
        "V25": 0.643129200610079,
        "V26": -0.133690223754327,
        "V27": 0.0530686095681698,
        "V28": 0.0124836889403466,
        "Amount": 7.0
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    data = response.json()
    assert "is_fraud" in data
    assert "fraud_probability" in data
    assert "risk_level" in data
    assert "model_name" in data
    assert "model_version" in data


def test_predict_invalid_input():
    payload = {
        "Time": 513.0,
        "V1": 1.2552580368309
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 422