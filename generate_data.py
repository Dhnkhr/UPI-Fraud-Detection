"""
144_Hz Copilot -- Synthetic UPI Transaction Dataset Generator
Generates ~50,000 realistic UPI transactions with ~2% fraud rate.

V2: Improved realism -- fraud signals are distributed across multiple features
rather than being separable by a single feature (vpa_age_days).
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

# -- VPA pools --
LEGIT_VPAS = [f"{fake.first_name().lower()}.{fake.last_name().lower()}@{random.choice(['ybl','paytm','oksbi','axl','ibl'])}"
              for _ in range(5000)]
FRAUD_VPAS = ["crypto.trader@ybl", "casino.chips@icici", "urgent.medical.fund@paytm",
              "unverified.store@oksbi", "telegram.bets@axl"]

DEVICE_IDS = [fake.uuid4() for _ in range(8000)]


def generate_transaction(idx: int, is_fraud: bool) -> dict:
    """Generate a single transaction row."""

    if is_fraud:
        # Fraud patterns -- diverse multi-signal attack vectors
        pattern = random.choice(["high_amt", "velocity", "device", "night", "combo"])

        # Fraud happens at ALL spending tiers — historical avg overlaps with legit
        historical_avg_amount = random.choice([
            random.uniform(100, 1000),     # low-tier user
            random.uniform(500, 5000),     # mid-tier user
            random.uniform(2000, 20000),   # high-tier user
            random.uniform(10000, 80000),  # premium user
        ])

        # Fraud amount = abnormal DEVIATION from user's own history
        amount = {
            "high_amt": historical_avg_amount * random.uniform(8, 30),
            "velocity": historical_avg_amount * random.uniform(0.5, 3),
            "device":   historical_avg_amount * random.uniform(3, 15),
            "night":    historical_avg_amount * random.uniform(4, 12),
            "combo":    historical_avg_amount * random.uniform(10, 40),
        }[pattern]
        amount = min(amount, 99999)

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

        # V2 FIX: VPA age for fraud OVERLAPS significantly with legitimate
        # Some fraud happens on established accounts (account takeover)
        if pattern == "combo":
            vpa_age_days = random.randint(0, 60)
        elif pattern in ("device", "night"):
            # Account takeover -- established accounts
            vpa_age_days = random.randint(30, 900)
        elif pattern == "velocity":
            vpa_age_days = random.randint(10, 600)
        else:
            # high_amt -- mix of new and old
            vpa_age_days = random.choice([
                random.randint(0, 60),      # 40% new accounts
                random.randint(60, 1200),    # 60% established
            ] if random.random() < 0.4 else [
                random.randint(60, 1200),
            ])

        # V2: receiver_txn_count overlaps with legit (account takeover on established receivers)
        receiver_txn_count = random.choice([
            random.randint(0, 10),       # 30% obviously suspicious
            random.randint(10, 100),     # 40% moderate
            random.randint(100, 400),    # 30% established receiver (ATO)
        ])
        vpa = random.choice(FRAUD_VPAS) if random.random() < 0.15 else random.choice(LEGIT_VPAS)
    else:
        # Normal transaction patterns — realistic UPI range ₹50 to ₹1,00,000
        # Multi-tier spending: small daily, medium shopping, large rent/EMI
        tier = random.choices(
            ["micro", "small", "medium", "large", "high_value"],
            weights=[15, 30, 30, 15, 10],
            k=1
        )[0]
        historical_avg_amount = {
            "micro":      random.uniform(50, 500),       # chai, auto, recharge
            "small":      random.uniform(200, 2000),      # groceries, food
            "medium":     random.uniform(1000, 10000),    # shopping, bills
            "large":      random.uniform(5000, 50000),    # rent, EMI, electronics
            "high_value": random.uniform(20000, 100000),  # jewelry, tuition, car
        }[tier]

        # Normal variance: 0.3x to 3x of historical average
        amount = historical_avg_amount * random.uniform(0.3, 3.0)
        amount = min(max(amount, 10), 100000)

        hour = int(np.random.normal(loc=14, scale=4)) % 24

        txn_velocity = np.random.poisson(lam=1)
        is_new_vpa = 1 if random.random() < 0.15 else 0
        device_change = 1 if random.random() < 0.03 else 0
        location_mismatch = 1 if random.random() < 0.02 else 0

        # V2 FIX: Broader VPA age range for legit, with some new accounts
        if is_new_vpa:
            vpa_age_days = random.randint(0, 90)   # new VPAs are genuinely new
        else:
            vpa_age_days = random.randint(15, 1800)

        # V2: some legit users also send to new/low-count receivers
        if random.random() < 0.15:
            receiver_txn_count = random.randint(0, 20)   # 15% first-time receivers
        else:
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
    for i in range(n_fraud):
        rows.append(generate_transaction(i, is_fraud=True))
    for i in range(n_legit):
        rows.append(generate_transaction(n_fraud + i, is_fraud=False))

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df


if __name__ == "__main__":
    print("Generating synthetic UPI transaction dataset (V2)...")
    df = generate_dataset()

    os.makedirs(os.path.join(os.path.dirname(__file__), "data"), exist_ok=True)
    out_path = os.path.join(os.path.dirname(__file__), "data", "synthetic_txns.csv")
    df.to_csv(out_path, index=False)

    fraud_count = df["is_fraud"].sum()
    total = len(df)
    print(f"Generated {total:,} transactions ({fraud_count} fraud = {fraud_count/total*100:.1f}%)")
    print(f"   Saved to: {out_path}")

    # Quick stats
    print(f"\nAmount stats:")
    print(f"   Legit mean:   Rs.{df[df.is_fraud==0]['amount'].mean():,.0f}")
    print(f"   Fraud mean:   Rs.{df[df.is_fraud==1]['amount'].mean():,.0f}")
    print(f"   Legit median: Rs.{df[df.is_fraud==0]['amount'].median():,.0f}")
    print(f"   Fraud median: Rs.{df[df.is_fraud==1]['amount'].median():,.0f}")

    # V2: Check VPA age overlap
    print(f"\nVPA Age Distribution:")
    print(f"   Legit mean:   {df[df.is_fraud==0]['vpa_age_days'].mean():.0f} days")
    print(f"   Fraud mean:   {df[df.is_fraud==1]['vpa_age_days'].mean():.0f} days")
    print(f"   Legit median: {df[df.is_fraud==0]['vpa_age_days'].median():.0f} days")
    print(f"   Fraud median: {df[df.is_fraud==1]['vpa_age_days'].median():.0f} days")
    print(f"   Overlap (fraud vpa_age > 100): {(df[(df.is_fraud==1) & (df.vpa_age_days > 100)].shape[0] / fraud_count * 100):.0f}%")
