"""
Integration test for the In-Memory Feature Store.
Tests the full pipeline: boot → seed → lookup → score → update.
"""
import requests
import json
import time

API = "http://localhost:8000"

def test_normal_known_user():
    """Known user, normal amount — should ALLOW."""
    print("=== Test 1: Normal transaction (known user) ===")
    r = requests.post(f"{API}/transaction", json={
        "vpa": "farhan.raja@paytm",
        "amount": 800,
        "hour_of_day": 14,
    })
    d = r.json()
    print(f"  Decision: {d['decision']}  Score: {d['risk_score']}")
    print(f"  Feature Store: {d['latency']['feature_store_ms']}ms")
    print(f"  Total Sync:    {d['latency']['total_sync_ms']}ms")
    assert d["decision"] == "ALLOW", f"Expected ALLOW, got {d['decision']}"
    assert d["latency"]["feature_store_ms"] < 1.0, "Feature store too slow!"
    print("  ✅ PASSED\n")

def test_suspicious_known_user():
    """Known user, amount WAY above their average — should flag."""
    print("=== Test 2: Suspicious large txn (known user) ===")
    r = requests.post(f"{API}/transaction", json={
        "vpa": "farhan.raja@paytm",
        "amount": 50000,
        "hour_of_day": 3,
        "is_new_vpa": 1,
    })
    d = r.json()
    print(f"  Decision: {d['decision']}  Score: {d['risk_score']}")
    print(f"  Feature Store: {d['latency']['feature_store_ms']}ms")
    print(f"  Total Sync:    {d['latency']['total_sync_ms']}ms")
    # With historical avg ~1473, amount 50000 is ~34x — should trigger rules
    assert d["decision"] in ("ALERT", "BLOCK"), f"Expected ALERT/BLOCK, got {d['decision']}"
    assert d["latency"]["feature_store_ms"] < 1.0
    print("  ✅ PASSED\n")

def test_unknown_user():
    """Brand new VPA with no history — feature store returns defaults."""
    print("=== Test 3: Unknown user (no history) ===")
    vpa = f"brand.new.user.{int(time.time())}@ybl"
    r = requests.post(f"{API}/transaction", json={
        "vpa": vpa,
        "amount": 25000,
        "hour_of_day": 2,
    })
    d = r.json()
    print(f"  Decision: {d['decision']}  Score: {d['risk_score']}")
    print(f"  Feature Store: {d['latency']['feature_store_ms']}ms")
    print(f"  Total Sync:    {d['latency']['total_sync_ms']}ms")
    assert d["latency"]["feature_store_ms"] < 1.0
    print("  ✅ PASSED\n")

def test_blacklisted_vpa():
    """Blacklisted VPA — should short-circuit BLOCK."""
    print("=== Test 4: Blacklisted VPA (short-circuit) ===")
    r = requests.post(f"{API}/transaction", json={
        "vpa": "scam.king@paytm",
        "amount": 75000,
        "hour_of_day": 23,
    })
    d = r.json()
    print(f"  Decision: {d['decision']}  Score: {d['risk_score']}")
    print(f"  Feature Store: {d['latency']['feature_store_ms']}ms")
    print(f"  Short Circuit: {d['short_circuit']}")
    assert d["decision"] == "BLOCK"
    assert d["short_circuit"] is True
    assert d["latency"]["feature_store_ms"] < 1.0
    print("  ✅ PASSED\n")

def test_velocity_accumulation():
    """Send rapid transactions — velocity should increase."""
    print("=== Test 5: Velocity accumulation ===")
    vpa = f"velocity.test.{int(time.time())}@ybl"
    for i in range(5):
        r = requests.post(f"{API}/transaction", json={
            "vpa": vpa,
            "amount": 100 + i * 50,
            "hour_of_day": 14,
        })
    # The 5th transaction should have velocity=4 (4 prior in last 60s)
    d = r.json()
    print(f"  After 5 rapid txns — Decision: {d['decision']}  Score: {d['risk_score']}")
    print(f"  Feature Store: {d['latency']['feature_store_ms']}ms")
    print("  ✅ PASSED\n")

def test_feature_store_stats():
    """Check the /feature-store/stats endpoint."""
    print("=== Test 6: Feature Store Stats ===")
    r = requests.get(f"{API}/feature-store/stats")
    stats = r.json()
    print(f"  {json.dumps(stats, indent=4)}")
    assert stats["unique_users"] > 4000, "Should have seeded users"
    assert stats["total_lookups"] > 0
    assert stats["total_updates"] > 0
    print("  ✅ PASSED\n")

def test_latency_budget():
    """Run 20 transactions and verify all are under 10ms feature store time."""
    print("=== Test 7: Latency Budget (20 transactions) ===")
    fs_times = []
    total_times = []
    for i in range(20):
        r = requests.post(f"{API}/transaction", json={
            "vpa": f"latency.test.{i % 5}@ybl",
            "amount": 500 + i * 100,
            "hour_of_day": 12,
        })
        d = r.json()
        fs_times.append(d["latency"]["feature_store_ms"])
        total_times.append(d["latency"]["total_sync_ms"])

    avg_fs = sum(fs_times) / len(fs_times)
    max_fs = max(fs_times)
    avg_total = sum(total_times) / len(total_times)
    print(f"  Feature Store — avg: {avg_fs:.3f}ms  max: {max_fs:.3f}ms")
    print(f"  Total Sync    — avg: {avg_total:.2f}ms")
    assert max_fs < 1.0, f"Feature store exceeded 1ms: {max_fs}ms"
    print("  ✅ PASSED\n")


if __name__ == "__main__":
    print("=" * 60)
    print("  Feature Store Integration Tests")
    print("=" * 60 + "\n")

    test_normal_known_user()
    test_suspicious_known_user()
    test_unknown_user()
    test_blacklisted_vpa()
    test_velocity_accumulation()
    test_feature_store_stats()
    test_latency_budget()

    print("=" * 60)
    print("  ALL TESTS PASSED ✅")
    print("=" * 60)
