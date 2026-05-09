"""
Merge real-world Kaggle data + synthetic 100K dataset for robust training.
Uses both distributions so the model generalizes across data sources.
"""
import os, sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

def merge_and_prepare():
    print("=" * 60)
    print("  Merging Kaggle + Synthetic Datasets")
    print("=" * 60)

    # ── Load Kaggle data ──────────────────────────────────
    print("\n[1] Loading Kaggle dataset...")
    txns = pd.read_csv("dataset/transactions.csv")
    day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
               "Friday": 4, "Saturday": 5, "Sunday": 6}

    kaggle = pd.DataFrame()
    kaggle["vpa"] = txns["user_id"]
    kaggle["amount"] = txns["amount"]
    kaggle["hour_of_day"] = txns["hour_of_day"]
    kaggle["day_of_week"] = txns["day_of_week"].map(day_map).fillna(0).astype(int)
    kaggle["is_new_vpa"] = (txns["user_kyc_status"] != "Verified").astype(int)
    kaggle["txn_velocity"] = txns["transaction_velocity"].fillna(0).astype(int)
    kaggle["device_change"] = txns["new_device_flag"].fillna(0).astype(int)
    kaggle["location_mismatch"] = txns["ip_location_mismatch"].fillna(0).astype(int)
    kaggle["vpa_age_days"] = (txns["user_loyalty_score"].fillna(0.5) * 1800).astype(int)
    kaggle["receiver_txn_count"] = txns["user_avg_monthly_txn"].fillna(20).astype(int)
    kaggle["historical_avg_amount"] = txns["user_avg_txn_value"].fillna(kaggle["amount"])
    kaggle["failed_attempts_24h"] = txns["failed_attempts_last_24h"].fillna(0).astype(int)
    kaggle["amount_deviation"] = txns["amount_deviation_score"].fillna(0).astype(float)
    kaggle["is_recurring"] = txns["recurring_payment_flag"].fillna(0).astype(int)
    kaggle["is_fraud"] = txns["is_fraud"]
    kaggle["device_id"] = txns["device_type"].fillna("unknown")
    kaggle["phone"] = "0000000000"

    print(f"    Kaggle: {len(kaggle):,} rows ({kaggle['is_fraud'].sum()} fraud = {kaggle['is_fraud'].mean()*100:.1f}%)")

    # ── Load synthetic data ───────────────────────────────
    print("[2] Loading synthetic 100K dataset...")
    synth = pd.read_csv("upi_train_100k.csv")
    # Add V3 columns with defaults
    synth["failed_attempts_24h"] = 0
    synth["amount_deviation"] = 0.0
    synth["is_recurring"] = 0
    # historical_avg_amount: use amount itself as proxy
    if "historical_avg_amount" not in synth.columns:
        synth["historical_avg_amount"] = synth["amount"]

    print(f"    Synthetic: {len(synth):,} rows ({synth['is_fraud'].sum()} fraud = {synth['is_fraud'].mean()*100:.1f}%)")

    # ── Merge ─────────────────────────────────────────────
    print("[3] Merging datasets...")
    common_cols = [c for c in kaggle.columns if c in synth.columns]
    merged = pd.concat([synth[common_cols], kaggle[common_cols]], ignore_index=True)
    merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"    Merged: {len(merged):,} rows ({merged['is_fraud'].sum()} fraud = {merged['is_fraud'].mean()*100:.1f}%)")

    # ── Save ──────────────────────────────────────────────
    out_path = os.path.join(os.path.dirname(__file__), "data", "merged_train.csv")
    merged.to_csv(out_path, index=False)
    print(f"    Saved to: {out_path}")

    return out_path


if __name__ == "__main__":
    out = merge_and_prepare()

    # Update config
    import config
    config.DATASET_PATH = out

    # Train
    print("\n[4] Training...")
    from train import train
    train()

    # Convert to ONNX
    print("\n[5] Converting to ONNX...")
    os.system("python convert_to_onnx.py")
    print("\n  Done! Restart the server.")
