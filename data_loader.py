from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FEATURES = ["Download", "Upload", "PacketLoss"]


def load_training_data():
    return pd.read_csv(DATA_DIR / "wifi_training.csv")


def load_analysis_data():
    return pd.read_csv(DATA_DIR / "wifi_analysis.csv")


def prepare_data(df):
    X = df[FEATURES].copy()
    y = df[["Expected"]].rename(columns={"Expected": "O1"}) if "Expected" in df.columns else None
    return X, y


def normalize_data(X_train, X_new=None):
    minimum = X_train.min()
    maximum = X_train.max()
    ranges = (maximum - minimum).replace(0, 1)

    X_train_norm = (X_train - minimum) / ranges

    if X_new is None:
        return X_train_norm, minimum, maximum

    X_new_norm = (X_new - minimum) / ranges
    return X_train_norm, X_new_norm
