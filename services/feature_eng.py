"""
144_Hz Copilot -- Feature Engineering V3
Transforms raw transaction fields into ML-ready features.

V3: Expanded to 16 features to support real-world Kaggle dataset patterns.
    Added failed_attempts_24h, amount_deviation, is_recurring for better
    discrimination on subtle fraud signals.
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
    # V2 features -- interaction & risk signals
    "velocity_amount_risk",     # velocity * amount_log (burst-spending signal)
    "night_flag",               # 1 if hour is 0-5 (night transactions)
    "receiver_risk",            # log1p(receiver_txn_count) inverted (fewer txns = riskier)
    "multi_risk_score",         # compound: device_change + location_mismatch + is_new_vpa
    # V3 features -- real-world signals from Kaggle
    "failed_attempts_24h",      # failed login/txn attempts in last 24h
    "amount_deviation",         # how far this amount deviates from user's norm
    "is_recurring",             # recurring payment flag (lower risk)
]


def extract_features(txn: dict) -> np.ndarray:
    """
    Transforms raw transaction data into a normalized feature vector.
    Runs in <1ms to maintain tight latency budgets.
    """
    amount = float(txn.get("amount", 0))
    hist_avg = float(txn.get("historical_avg_amount", amount))
    hour = int(txn.get("hour_of_day", 12))
    txn_velocity = float(txn.get("txn_velocity", 0))
    is_new_vpa = float(txn.get("is_new_vpa", 0))
    device_change = float(txn.get("device_change", 0))
    location_mismatch = float(txn.get("location_mismatch", 0))
    receiver_txn_count = float(txn.get("receiver_txn_count", 50))

    # 1. Log transforms to handle skewed distributions
    amount_log = np.log1p(amount)
    vpa_age_days_log = np.log1p(float(txn.get("vpa_age_days", 0)))

    # 2. Amount to historical average ratio
    amount_to_avg_ratio = amount / (hist_avg + 1.0)

    # 3. Cyclical time encoding (hour of day -> sin/cos)
    hour_sin = np.sin(hour * 2 * np.pi / 24)
    hour_cos = np.cos(hour * 2 * np.pi / 24)

    # 4. V2: Interaction features
    velocity_amount_risk = txn_velocity * amount_log  # burst-spending
    night_flag = 1.0 if hour in (0, 1, 2, 3, 4, 5) else 0.0
    receiver_risk = 1.0 / (np.log1p(receiver_txn_count) + 0.1)  # inverse: fewer txns = higher risk
    multi_risk_score = device_change + location_mismatch + is_new_vpa  # 0-3 compound risk

    # 5. V3: Real-world features
    failed_attempts_24h = float(txn.get("failed_attempts_24h", 0))
    amount_deviation = float(txn.get("amount_deviation", 0))
    is_recurring = float(txn.get("is_recurring", 0))

    # Compile feature vector strictly matching FEATURE_NAMES order
    features = [
        amount_log,
        hour_sin,
        hour_cos,
        txn_velocity,
        is_new_vpa,
        device_change,
        location_mismatch,
        vpa_age_days_log,
        amount_to_avg_ratio,
        # V2 features
        velocity_amount_risk,
        night_flag,
        receiver_risk,
        multi_risk_score,
        # V3 features
        failed_attempts_24h,
        amount_deviation,
        is_recurring,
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

    # V2: Interaction features
    velocity_amount_risk = txn_velocity * amount_log
    night_flag = np.where((hour >= 0) & (hour <= 5), 1.0, 0.0)

    # receiver_txn_count with fallback
    if "receiver_txn_count" in df.columns:
        receiver_txn_count = df["receiver_txn_count"].values.astype(float)
    else:
        receiver_txn_count = np.full(len(df), 50.0)
    receiver_risk = 1.0 / (np.log1p(receiver_txn_count) + 0.1)

    multi_risk_score = device_change + location_mismatch + is_new_vpa

    # V3: Real-world features (with fallbacks for backward compat)
    if "failed_attempts_24h" in df.columns:
        failed_attempts_24h = df["failed_attempts_24h"].values.astype(float)
    else:
        failed_attempts_24h = np.zeros(len(df))

    if "amount_deviation" in df.columns:
        amount_deviation = df["amount_deviation"].values.astype(float)
    else:
        amount_deviation = np.zeros(len(df))

    if "is_recurring" in df.columns:
        is_recurring = df["is_recurring"].values.astype(float)
    else:
        is_recurring = np.zeros(len(df))

    return np.column_stack([
        amount_log, hour_sin, hour_cos,
        txn_velocity, is_new_vpa, device_change,
        location_mismatch, vpa_age_days_log, amount_to_avg_ratio,
        # V2
        velocity_amount_risk, night_flag, receiver_risk, multi_risk_score,
        # V3
        failed_attempts_24h, amount_deviation, is_recurring,
    ])
