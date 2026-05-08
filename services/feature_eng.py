"""
144_Hz Copilot — Feature Engineering
Transforms raw transaction fields into ML-ready features.
"""

import numpy as np


FEATURE_NAMES = [
    "amount_log",
    "hour_sin",
    "hour_cos",
    "txn_velocity",
    "is_new_vpa",
    "device_change",
    "location_mismatch",
    "vpa_age_days_log",
    "amount_to_avg_ratio",
]


def extract_features(txn: dict) -> np.ndarray:
    """
    Transforms raw transaction data into a normalized feature vector.
    Runs in <1ms to maintain tight latency budgets.
    """
    amount = float(txn.get("amount", 0))
    hist_avg = float(txn.get("historical_avg_amount", amount))
    hour = int(txn.get("hour_of_day", 12))
    
    # 1. Log transforms to handle skewed distributions
    amount_log = np.log1p(amount)
    vpa_age_days_log = np.log1p(float(txn.get("vpa_age_days", 0)))
    
    # 2. Amount to historical average ratio
    amount_to_avg_ratio = amount / (hist_avg + 1.0)

    # 3. Cyclical time encoding (hour of day -> sin/cos)
    hour_sin = np.sin(hour * 2 * np.pi / 24)
    hour_cos = np.cos(hour * 2 * np.pi / 24)

    # Compile feature vector strictly matching config.FEATURES order
    features = [
        amount_log,
        hour_sin,
        hour_cos,
        float(txn.get("txn_velocity", 0)),
        float(txn.get("is_new_vpa", 0)),
        float(txn.get("device_change", 0)),
        float(txn.get("location_mismatch", 0)),
        vpa_age_days_log,
        amount_to_avg_ratio
    ]
    return np.array(features, dtype=np.float32)


def extract_features_df(df) -> np.ndarray:
    """Vectorised feature extraction from a pandas DataFrame."""
    import pandas as pd

    amount           = df["amount"].values.astype(float)
    hist_avg         = df.get("historical_avg_amount", pd.Series(amount)).values.astype(float)
    amount_log       = np.log1p(amount)
    hour             = df["hour_of_day"].values.astype(float)
    hour_sin         = np.sin(hour * 2 * np.pi / 24)
    hour_cos         = np.cos(hour * 2 * np.pi / 24)
    txn_velocity     = df["txn_velocity"].values.astype(float)
    is_new_vpa       = df["is_new_vpa"].values.astype(float)
    device_change    = df["device_change"].values.astype(float)
    location_mismatch = df["location_mismatch"].values.astype(float)
    vpa_age_days_log = np.log1p(df["vpa_age_days"].values.astype(float))
    amount_to_avg_ratio = amount / (hist_avg + 1.0)

    return np.column_stack([
        amount_log, hour_sin, hour_cos,
        txn_velocity, is_new_vpa, device_change,
        location_mismatch, vpa_age_days_log, amount_to_avg_ratio
    ])
