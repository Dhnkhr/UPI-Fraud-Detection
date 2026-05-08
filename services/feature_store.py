"""
144_Hz Copilot — In-Memory Feature Store
Maintains per-user (device_id / VPA) historical statistics for sub-millisecond
feature lookups, replacing the need for real-time SQL aggregations.

Production equivalent: Redis / Aerospike with async pipeline updates.
Hackathon implementation: Python defaultdict (O(1) RAM lookups, ~0.01ms).
"""

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class UserProfile:
    """Rolling statistics for a single user/device."""
    total_amount: float = 0.0
    txn_count: int = 0
    recent_timestamps: list = field(default_factory=list)  # last N timestamps
    last_device_id: Optional[str] = None

    MAX_TIMESTAMPS = 20  # keep last 20 txn timestamps for velocity calc

    @property
    def avg_amount(self) -> float:
        """Historical average transaction amount."""
        if self.txn_count == 0:
            return 0.0
        return self.total_amount / self.txn_count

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
      - historical_avg_amount  (rolling mean of past transaction amounts)
      - txn_velocity           (transactions in last 60s window)
      - device_change          (1 if device_id differs from last seen)

    Latency budget: <0.2ms per lookup + update.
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

    def lookup(self, vpa: str, device_id: Optional[str] = None) -> dict:
        """
        Look up pre-computed features for a VPA.

        Returns dict with:
          - historical_avg_amount: float  (0.0 if new user)
          - txn_velocity: int             (txns in last 60s)
          - device_change: int            (1 if device differs from last)
          - is_known_user: bool           (True if VPA seen before)

        Latency: ~0.01ms (pure dict lookup + simple arithmetic)
        """
        self._stats["total_lookups"] += 1

        profile = self._profiles[vpa]

        # Detect device change
        device_changed = 0
        if device_id and profile.last_device_id is not None:
            if device_id != profile.last_device_id:
                device_changed = 1

        return {
            "historical_avg_amount": profile.avg_amount,
            "txn_velocity": profile.velocity,
            "device_change": device_changed,
            "is_known_user": profile.txn_count > 0,
        }

    def update(self, vpa: str, amount: float, device_id: Optional[str] = None) -> None:
        """
        Update user profile after a transaction completes.
        Called synchronously (no I/O, pure RAM — effectively instant).

        In production, this would be handled by an async Kafka/Flink pipeline
        to keep writes off the critical path.
        """
        self._stats["total_updates"] += 1

        profile = self._profiles[vpa]
        profile.total_amount += amount
        profile.txn_count += 1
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
        pre-existing user history. Groups by VPA and computes
        aggregate stats.

        Returns: number of profiles seeded.
        """
        import pandas as pd

        grouped = df.groupby("vpa").agg(
            total_amount=("amount", "sum"),
            txn_count=("amount", "count"),
            avg_amount=("amount", "mean"),
        )

        for vpa, row in grouped.iterrows():
            profile = self._profiles[vpa]
            profile.total_amount = float(row["total_amount"])
            profile.txn_count = int(row["txn_count"])
            # No timestamps to seed (they're synthetic), velocity starts at 0

        return len(grouped)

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
