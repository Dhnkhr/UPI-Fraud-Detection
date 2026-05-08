"""
144_Hz Copilot — Layer 1: Rule Engine
Deterministic, instant fraud detection for obvious patterns.
Target latency: < 3ms
"""

import json
import os

_BLACKLIST: set = set()


def load_blacklist(path: str = None):
    """Load blacklisted VPAs into memory."""
    global _BLACKLIST
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "blacklist.json")
    with open(path, "r") as f:
        _BLACKLIST = set(json.load(f))
    return _BLACKLIST


def rule_engine(txn: dict) -> float | None:
    """
    Apply deterministic rules.
    Returns a risk score (0-1) if a rule matches, or None to pass to ML layers.
    """
    vpa = txn.get("vpa", "")
    amount = float(txn.get("amount", 0))
    hour = int(txn.get("hour_of_day", txn.get("hour", 12)))
    is_new_vpa = int(txn.get("is_new_vpa", 0))
    txn_velocity = int(txn.get("txn_velocity", 0))
    device_change = int(txn.get("device_change", 0))
    location_mismatch = int(txn.get("location_mismatch", 0))

    # Rule 1: Blacklisted VPA → instant block
    if vpa in _BLACKLIST:
        return 1.0

    hist_avg = float(txn.get("historical_avg_amount", amount))
    amount_ratio = amount / (hist_avg + 1.0)

    # Rule 2: Very high amount + new recipient + highly unusual for user
    if amount > 50000 and is_new_vpa and amount_ratio > 3.0:
        return 0.9

    # Rule 3: Large late-night transaction + highly unusual for user
    if hour in range(1, 5) and amount > 10000 and amount_ratio > 2.5:
        return 0.85

    # Rule 4: Extreme velocity
    if txn_velocity > 8:
        return 0.8

    # Rule 5: Device change + location mismatch + significant amount
    if device_change and location_mismatch and amount > 5000:
        return 0.75

    # No rule matched — pass to ML layers
    return None
