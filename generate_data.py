"""
144_Hz Copilot — Synthetic UPI Transaction Dataset Generator
Generates ~50,000 realistic UPI transactions with ~2% fraud rate.
"""

import os
import random
import numpy as np
import pandas as pd
from faker import Faker

fake = Faker("en_IN")
Faker.seed(42)
random.seed(42)
np.random.seed(42)

NUM_TRANSACTIONS = 50_000
FRAUD_RATE = 0.02

# ── VPA pools ──────────────────────────────────────────
LEGIT_VPAS = [f"{fake.first_name().lower()}.{fake.last_name().lower()}@{random.choice(['ybl','paytm','oksbi','axl','ibl'])}"
              for _ in range(5000)]
FRAUD_VPAS = ["crypto.trader@ybl", "casino.chips@icici", "urgent.medical.fund@paytm",
              "unverified.store@oksbi", "telegram.bets@axl"]

DEVICE_IDS = [fake.uuid4() for _ in range(8000)]


def generate_transaction(idx: int, is_fraud: bool) -> dict:
    """Generate a single transaction row."""

    if is_fraud:
        # Fraud patterns — mix of signals
        pattern = random.choice(["high_amt", "velocity", "device", "night", "combo"])

        historical_avg_amount = random.uniform(500, 5000)

        amount = {
            "high_amt": historical_avg_amount * random.uniform(5, 20), # 5-20x their usual
            "velocity": historical_avg_amount * random.uniform(0.5, 3),
            "device":   historical_avg_amount * random.uniform(1, 10),
            "night":    historical_avg_amount * random.uniform(2, 8),
            "combo":    historical_avg_amount * random.uniform(5, 25),
        }[pattern]
        amount = min(amount, 99999) # cap at 1L

        hour = {
            "high_amt": random.choice([*range(0, 6), *range(22, 24)]),
            "velocity": random.randint(0, 23),
            "device":   random.randint(0, 23),
            "night":    random.choice(range(1, 5)),
            "combo":    random.choice(range(0, 5)),
        }[pattern]

        txn_velocity = {
            "high_amt": random.randint(0, 3),
            "velocity": random.randint(5, 15),
            "device":   random.randint(0, 4),
            "night":    random.randint(0, 5),
            "combo":    random.randint(4, 12),
        }[pattern]

        is_new_vpa       = 1 if pattern in ("high_amt", "combo") else random.choice([0, 1])
        device_change    = 1 if pattern in ("device", "combo") else random.choice([0, 1])
        location_mismatch = 1 if pattern in ("device", "combo", "night") else random.choice([0, 1])
        vpa_age_days     = random.randint(0, 30) if pattern == "combo" else random.randint(0, 180)
        receiver_txn_count = random.randint(0, 5)
        vpa = random.choice(FRAUD_VPAS) if random.random() < 0.15 else random.choice(LEGIT_VPAS)
    else:
        # Normal transaction patterns
        # The user has a usual spending habit
        historical_avg_amount = np.random.lognormal(mean=6.5, sigma=1.2)  # median ~₹665
        historical_avg_amount = min(max(historical_avg_amount, 50), 80000)
        
        # Current amount is somewhere around their average (0.1x to 2x)
        amount = historical_avg_amount * random.uniform(0.1, 2.0)
        amount = min(max(amount, 10), 100000)

        hour = int(np.random.normal(loc=14, scale=4)) % 24  # peak around 2pm
        txn_velocity = np.random.poisson(lam=1)  # usually 0-3
        is_new_vpa = 1 if random.random() < 0.15 else 0
        device_change = 1 if random.random() < 0.03 else 0
        location_mismatch = 1 if random.random() < 0.02 else 0
        vpa_age_days = random.randint(30, 1800)
        receiver_txn_count = random.randint(5, 500)
        vpa = random.choice(LEGIT_VPAS)

    return {
        "txn_id": f"TXN{idx:06d}",
        "vpa": vpa,
        "amount": round(amount, 2),
        "historical_avg_amount": round(historical_avg_amount, 2),
        "hour_of_day": hour,
        "day_of_week": random.randint(0, 6),
        "is_new_vpa": is_new_vpa,
        "txn_velocity": txn_velocity,
        "device_change": device_change,
        "location_mismatch": location_mismatch,
        "vpa_age_days": vpa_age_days,
        "receiver_txn_count": receiver_txn_count,
        "device_id": random.choice(DEVICE_IDS),
        "is_fraud": 1 if is_fraud else 0,
    }


def generate_dataset(n: int = NUM_TRANSACTIONS) -> pd.DataFrame:
    """Generate full synthetic dataset."""
    n_fraud = int(n * FRAUD_RATE)
    n_legit = n - n_fraud

    rows = []
    # Generate fraud transactions
    for i in range(n_fraud):
        rows.append(generate_transaction(i, is_fraud=True))
    # Generate legitimate transactions
    for i in range(n_legit):
        rows.append(generate_transaction(n_fraud + i, is_fraud=False))

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    return df


if __name__ == "__main__":
    print("🔄 Generating synthetic UPI transaction dataset...")
    df = generate_dataset()

    os.makedirs(os.path.join(os.path.dirname(__file__), "data"), exist_ok=True)
    out_path = os.path.join(os.path.dirname(__file__), "data", "synthetic_txns.csv")
    df.to_csv(out_path, index=False)

    fraud_count = df["is_fraud"].sum()
    total = len(df)
    print(f"✅ Generated {total:,} transactions ({fraud_count} fraud = {fraud_count/total*100:.1f}%)")
    print(f"   Saved to: {out_path}")

    # Quick stats
    print(f"\n📊 Amount stats:")
    print(f"   Legit mean: ₹{df[df.is_fraud==0]['amount'].mean():,.0f}")
    print(f"   Fraud mean: ₹{df[df.is_fraud==1]['amount'].mean():,.0f}")
    print(f"   Legit median: ₹{df[df.is_fraud==0]['amount'].median():,.0f}")
    print(f"   Fraud median: ₹{df[df.is_fraud==1]['amount'].median():,.0f}")
