"""
144_Hz UPI Fraud Copilot — Configuration
"""

import os
from dotenv import load_dotenv

# Load variables from .env if present
load_dotenv(override=True)

# ── Paths ──────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
DATASET_PATH = os.path.join(DATA_DIR, "merged_train.csv")
BLACKLIST_PATH = os.path.join(DATA_DIR, "blacklist.json")
ISO_MODEL_PATH = os.path.join(MODEL_DIR, "iso_forest.pkl")
XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# -- Feature columns used by the ML pipeline (V3: 16 features) --
FEATURES = [
    "amount_log",
    "hour_sin",
    "hour_cos",
    "txn_velocity",
    "is_new_vpa",
    "device_change",
    "location_mismatch",
    "vpa_age_days_log",
    "amount_to_avg_ratio",
    # V2: interaction & risk signals
    "velocity_amount_risk",
    "night_flag",
    "receiver_risk",
    "multi_risk_score",
    # V3: real-world signals
    "failed_attempts_24h",
    "amount_deviation",
    "is_recurring",
]

# ── Policy thresholds ──────────────────────────────────
THRESHOLD_ALLOW = 0.55     # below → ALLOW (tuned for ~95% precision)
THRESHOLD_ALERT = 0.80     # between ALLOW and this → ALERT
# above ALERT → BLOCK

# ── Ensemble weights ──────────────────────────────────
# XGBoost (supervised) dominates — it learned what fraud looks like.
# IsolationForest (unsupervised) is a weak tiebreaker only.
WEIGHT_ISO = 0.05
WEIGHT_XGB = 0.75
WEIGHT_RULE = 0.20

# ── Groq (LLM) ────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "llama-3.1-8b-instant"

# ── Twilio (WhatsApp) ─────────────────────────────────
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "")
TWILIO_WHATSAPP_FROM = "whatsapp:+14155238886"  # Twilio sandbox

# ── Dataset generation ────────────────────────────────
NUM_TRANSACTIONS = 100_000
FRAUD_RATE = 0.02  # ~2%
