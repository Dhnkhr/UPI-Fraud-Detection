"""
144_Hz Copilot — In-Memory Feature Store
Maintains per-user (device_id / VPA) historical statistics for sub-millisecond
feature lookups, replacing the need for real-time SQL aggregations.

Z-Score Architecture:
  Instead of a simple average (vulnerable to outlier skew), we maintain a
  rolling window of the last 50 transaction amounts per user and compute:
    Z = (Amount - Mean) / (StdDev + ε)
  This provides statistically robust anomaly detection that adapts to each
  user's spending variance — tight σ for consistent spenders, wide σ for
  naturally erratic users.

Production equivalent: Redis / Aerospike with async pipeline updates.
Hackathon implementation: Python defaultdict + numpy (O(1) RAM lookups, ~0.1ms).
"""

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ── Constants ──────────────────────────────────────────
ROLLING_WINDOW_SIZE = 50   # last N transaction amounts for Z-Score
EPSILON = 1e-6             # prevents division-by-zero on zero-variance users


@dataclass
class UserProfile:
    """Rolling statistics for a single user/device."""
    amount_history: deque = field(default_factory=lambda: deque(maxlen=ROLLING_WINDOW_SIZE))
    recent_timestamps: list = field(default_factory=list)  # last N timestamps
    last_device_id: Optional[str] = None

    MAX_TIMESTAMPS = 20  # keep last 20 txn timestamps for velocity calc

    @property
    def txn_count(self) -> int:
        """Number of transactions observed (up to rolling window size)."""
        return len(self.amount_history)

    @property
    def avg_amount(self) -> float:
        """Rolling mean transaction amount over the window."""
        if not self.amount_history:
            return 0.0
        return float(np.mean(self.amount_history))

    @property
    def std_amount(self) -> float:
        """Rolling standard deviation of transaction amounts."""
        if len(self.amount_history) < 2:
            return 0.0
        return float(np.std(self.amount_history, ddof=0))

    def z_score(self, amount: float) -> float:
        """
        Compute Z-Score for a given amount against this user's history.

        Z = (Amount - Mean) / (StdDev + ε)

        Returns 0.0 for new users (no history → no anomaly signal).
        """
        if len(self.amount_history) < 2:
            return 0.0
        mean = self.avg_amount
        std = self.std_amount
        return (amount - mean) / (std + EPSILON)

    @property
    def velocity(self) -> int:
        """Number of transactions in the last 60 seconds."""
        if not self.recent_timestamps:
            return 0
        now = time.time()
        cutoff = now - 60.0  # 60-second window
        return sum(1 for ts in self.recent_timestamps if ts > cutoff)


class FeatureStore:
    """
    In-Memory Feature Store for real-time transaction enrichment.

    Keyed by sender VPA (primary) with device_id as secondary signal.
    Provides O(1) lookups for:
      - historical_avg_amount  (rolling mean over last 50 txns)
      - amount_zscore          (Z-Score: how many σ from the mean)
      - txn_velocity           (transactions in last 60s window)
      - device_change          (1 if device_id differs from last seen)

    Z-Score computation: ~0.05ms (numpy on 50-element array)
    Total latency budget: <0.3ms per lookup + update.
    """

    def __init__(self):
        self._profiles: dict[str, UserProfile] = defaultdict(UserProfile)
        self._stats = {
            "total_lookups": 0,
            "total_updates": 0,
            "unique_users": 0,
        }

    @property
    def size(self) -> int:
        """Number of unique user profiles stored."""
        return len(self._profiles)

    @property
    def stats(self) -> dict:
        """Feature store operational statistics."""
        self._stats["unique_users"] = self.size
        return self._stats.copy()

    def lookup(self, vpa: str, amount: float = 0.0, device_id: Optional[str] = None) -> dict:
        """
        Look up pre-computed features for a VPA.

        Args:
            vpa: User's Virtual Payment Address
            amount: Current transaction amount (needed for Z-Score calculation)
            device_id: Current device identifier

        Returns dict with:
          - historical_avg_amount: float  (rolling mean, 0.0 if new user)
          - amount_zscore: float          (Z-Score, 0.0 if <2 txns)
          - txn_velocity: int             (txns in last 60s)
          - device_change: int            (1 if device differs from last)
          - is_known_user: bool           (True if VPA seen before)

        Latency: ~0.1ms (dict lookup + numpy mean/std on 50 floats)
        """
        self._stats["total_lookups"] += 1

        profile = self._profiles[vpa]

        # Detect device change
        device_changed = 0
        if device_id and profile.last_device_id is not None:
            if device_id != profile.last_device_id:
                device_changed = 1

        # Compute Z-Score for the current transaction amount
        z_score = profile.z_score(amount)

        return {
            "historical_avg_amount": profile.avg_amount,
            "amount_zscore": round(z_score, 4),
            "txn_velocity": profile.velocity,
            "device_change": device_changed,
            "is_known_user": profile.txn_count > 0,
        }

    def update(self, vpa: str, amount: float, device_id: Optional[str] = None) -> None:
        """
        Update user profile after a transaction completes.
        Called synchronously (no I/O, pure RAM — effectively instant).

        The amount is appended to the rolling deque (auto-evicts oldest
        when window exceeds ROLLING_WINDOW_SIZE).

        In production, this would be handled by an async Kafka/Flink pipeline
        to keep writes off the critical path.
        """
        self._stats["total_updates"] += 1

        profile = self._profiles[vpa]
        profile.amount_history.append(amount)
        profile.recent_timestamps.append(time.time())

        # Prune old timestamps to bound memory
        if len(profile.recent_timestamps) > UserProfile.MAX_TIMESTAMPS:
            profile.recent_timestamps = profile.recent_timestamps[-UserProfile.MAX_TIMESTAMPS:]

        # Track device
        if device_id:
            profile.last_device_id = device_id

    def seed_from_dataframe(self, df) -> int:
        """
        Seed the feature store from the training CSV to simulate
        pre-existing user history. Groups by VPA and populates the
        rolling amount window with actual per-user transaction amounts.

        Returns: number of profiles seeded.
        """
        seeded = 0

        # Group by VPA and collect individual amounts for the rolling window
        for vpa, group in df.groupby("vpa"):
            profile = self._profiles[vpa]
            # Take the last ROLLING_WINDOW_SIZE amounts for this user
            amounts = group["amount"].values[-ROLLING_WINDOW_SIZE:]
            for amt in amounts:
                profile.amount_history.append(float(amt))
            seeded += 1

        return seeded

    def get_profile(self, vpa: str) -> dict:
        """
        Return the full user profile for the Fraud Investigator view.
        Includes the raw rolling amount window for chart visualization.
        """
        if vpa not in self._profiles:
            return {"exists": False, "vpa": vpa}

        profile = self._profiles[vpa]
        amounts = list(profile.amount_history)

        return {
            "exists": True,
            "vpa": vpa,
            "txn_count": profile.txn_count,
            "avg_amount": round(profile.avg_amount, 2),
            "std_amount": round(profile.std_amount, 2),
            "amount_history": amounts,
            "velocity": profile.velocity,
            "last_device_id": profile.last_device_id,
        }

    def reset(self) -> None:
        """Clear all profiles (useful for testing)."""
        self._profiles.clear()
        self._stats = {
            "total_lookups": 0,
            "total_updates": 0,
            "unique_users": 0,
        }


# ── Module-level singleton ────────────────────────────────
feature_store = FeatureStore()
