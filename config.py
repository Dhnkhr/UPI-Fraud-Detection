"""
144_Hz UPI Fraud Copilot — Configuration
"""

import os

# ── Paths ──────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
DATASET_PATH = os.path.join(DATA_DIR, "synthetic_txns.csv")
BLACKLIST_PATH = os.path.join(DATA_DIR, "blacklist.json")
ISO_MODEL_PATH = os.path.join(MODEL_DIR, "iso_forest.pkl")
XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# ── Feature columns used by the ML pipeline ────────────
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
]

# ── Policy thresholds ──────────────────────────────────
THRESHOLD_ALLOW = 0.45     # below → ALLOW
THRESHOLD_ALERT = 0.75     # between ALLOW and this → ALERT
# above ALERT → BLOCK

# ── Ensemble weights ──────────────────────────────────
WEIGHT_ISO = 0.3
WEIGHT_XGB = 0.5
WEIGHT_RULE = 0.2

# ── Groq (LLM) ────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = "llama3-8b-8192"

# ── Twilio (WhatsApp) ─────────────────────────────────
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "")
TWILIO_WHATSAPP_FROM = "whatsapp:+14155238886"  # Twilio sandbox

# ── Dataset generation ────────────────────────────────
NUM_TRANSACTIONS = 50_000
FRAUD_RATE = 0.02  # ~2%
