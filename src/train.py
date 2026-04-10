import os
import joblib
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.preprocess import load_data, clean_data, scale_features, split_data, save_scaler

DATA_PATH = "data/creditcard.csv"


def train():
    # 1. load data
    df = load_data(DATA_PATH)

    # 2. clean data
    df = clean_data(df)

    # 3. scale amount and time properly
    df, scaler = scale_features(df)

    # 4. save scaler
    save_scaler(scaler)

    # 5. split
    X_train, X_test, y_train, y_test = split_data(df)

    # 6. handle imbalance
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    # 7. train XGBoost
    xgb_model = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train_res, y_train_res)

    # 8. train LightGBM
    lgbm_model = LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.02,
        num_leaves=64,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    lgbm_model.fit(X_train_res, y_train_res)

    # 9. evaluate XGBoost
    xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    xgb_pred = xgb_model.predict(X_test)

    print("\n=== XGBoost Results ===")
    print(classification_report(y_test, xgb_pred, target_names=["Legit", "Fraud"]))
    print("ROC-AUC:", roc_auc_score(y_test, xgb_proba))

    # 10. evaluate LightGBM
    lgbm_proba = lgbm_model.predict_proba(X_test)[:, 1]
    lgbm_pred = lgbm_model.predict(X_test)

    print("\n=== LightGBM Results ===")
    print(classification_report(y_test, lgbm_pred, target_names=["Legit", "Fraud"]))
    print("ROC-AUC:", roc_auc_score(y_test, lgbm_proba))

    print("\n=== Threshold Analysis (LightGBM) ===")

    thresholds = [0.3, 0.4, 0.5, 0.6]

    for t in thresholds:
        preds = (lgbm_proba > t).astype(int)
        print(f"\nThreshold: {t}")
        print(classification_report(y_test, preds, target_names=["Legit", "Fraud"]))

    # 11. save both models
    os.makedirs("models", exist_ok=True)
    joblib.dump(xgb_model, "models/xgb_fraud.pkl")
    joblib.dump(lgbm_model, "models/lgbm_fraud.pkl")

    print("\nModels and scaler saved successfully.")


if __name__ == "__main__":
    train()