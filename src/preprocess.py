import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def load_data(path):
    df = pd.read_csv(path)
    return df

def clean_data(df):
    df = df.drop_duplicates()
    return df

def scale_features(df):
    scaler = StandardScaler()

    # SCALE BOTH TOGETHER (IMPORTANT)
    df[['scaled_amount', 'scaled_time']] = scaler.fit_transform(df[['Amount', 'Time']])

    # DROP ORIGINAL
    df = df.drop(['Amount', 'Time'], axis=1)

    return df, scaler

def split_data(df):
    X = df.drop('Class', axis=1)
    y = df['Class']

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

def save_scaler(scaler, path="models/scaler.pkl"):
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, path)