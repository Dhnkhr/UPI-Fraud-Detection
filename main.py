"""
144_Hz Copilot — FastAPI Application
Endpoints: POST /transaction, POST /batch-audit, GET /transactions, GET /metrics, GET /feature-store/stats, WebSocket /ws
"""

import asyncio
import json
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from io import StringIO
from typing import List, Optional

import numpy as np
import pandas as pd
import fastapi
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from startup import load_all, store
from services.scorer import score_transaction
from services.explainer import explain_sync
from services.whatsapp import send_whatsapp_alert
from services.feature_store import feature_store


# ── Transaction log (in-memory for demo) ──────────────
txn_log: deque = deque(maxlen=500)

# ── WebSocket connections ─────────────────────────────
ws_clients: set = set()


# ── Pydantic Models ───────────────────────────────────
class TransactionInput(BaseModel):
    vpa: str = "unknown@ybl"
    amount: float = 100.0
    hour_of_day: int = 12
    day_of_week: int = 2
    is_new_vpa: int = 0
    # These fields are now OPTIONAL — the feature store provides them
    # if not supplied. Frontend can still override for testing.
    txn_velocity: Optional[int] = None
    device_change: Optional[int] = None
    location_mismatch: int = 0
    vpa_age_days: int = 365
    receiver_txn_count: int = 50
    phone: Optional[str] = None   # for WhatsApp alerts
    device_id: Optional[str] = None  # for feature store device tracking
    # V3: Real-world features (optional, defaults to 0)
    failed_attempts_24h: int = 0
    amount_deviation: float = 0.0
    is_recurring: int = 0


# ── Lifespan ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_all()
    yield


# ── App ───────────────────────────────────────────────
app = FastAPI(
    title="144_Hz UPI Fraud Copilot",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# ── GET /sample-vpas ──────────────────────────────────
@app.get("/sample-vpas")
async def sample_vpas():
    """Return a random sample of VPAs from the feature store for realistic simulation."""
    import random
    all_vpas = list(feature_store._profiles.keys())
    sample = random.sample(all_vpas, min(30, len(all_vpas))) if all_vpas else []
    return {"vpas": sample}


# ── POST /transaction ─────────────────────────────────
@app.post("/transaction")
async def process_transaction(txn: TransactionInput):
    """Score a UPI transaction and return decision + risk score."""
    t_start = time.perf_counter()
    txn_dict = txn.model_dump()
    txn_id = str(uuid.uuid4())[:8]
    txn_dict["txn_id"] = txn_id

    # ── Feature Store enrichment ──────────────────────────
    t_fs = time.perf_counter()
    fs_features = feature_store.lookup(
        vpa=txn_dict["vpa"],
        amount=txn_dict["amount"],
        device_id=txn_dict.get("device_id"),
    )
    fs_lookup_ms = round((time.perf_counter() - t_fs) * 1000, 3)

    # Inject feature store values — only if frontend didn't override
    if txn_dict.get("txn_velocity") is None:
        txn_dict["txn_velocity"] = fs_features["txn_velocity"]
    if txn_dict.get("device_change") is None:
        txn_dict["device_change"] = fs_features["device_change"]

    # Always use feature store for historical_avg_amount (backend owns this)
    txn_dict["historical_avg_amount"] = fs_features["historical_avg_amount"]

    # Z-Score: statistical anomaly signal (backend-computed, not overridable)
    txn_dict["amount_zscore"] = fs_features["amount_zscore"]

    # Attach feature store metadata for observability
    txn_dict["fs_is_known_user"] = fs_features["is_known_user"]

    # ── Sync scoring path ──────────────────────────────
    result = score_transaction(txn_dict, store.iso_model, store.xgb_model)

    total_sync_ms = round((time.perf_counter() - t_start) * 1000, 2)
    result["latency"]["feature_store_ms"] = fs_lookup_ms
    result["latency"]["total_sync_ms"] = total_sync_ms
    result["txn_id"] = txn_id
    result["amount_zscore"] = fs_features["amount_zscore"]
    result["explanation"] = "Generating..." if result["decision"] != "ALLOW" else None

    # ── Update Feature Store (post-scoring) ────────────────
    feature_store.update(
        vpa=txn_dict["vpa"],
        amount=txn_dict["amount"],
        device_id=txn_dict.get("device_id"),
    )

    # Store in log
    log_entry = {**txn_dict, **result, "timestamp": time.time()}
    txn_log.appendleft(log_entry)

    # ── Async path: LLM + WhatsApp (fire-and-forget) ──
    if result["decision"] in ("ALERT", "BLOCK"):
        asyncio.create_task(
            _async_explain_and_notify(txn_dict, result, txn_id)
        )

    # ── Broadcast to WebSocket clients ─────────────────
    asyncio.create_task(_broadcast(log_entry))

    return result


async def _async_explain_and_notify(txn_dict: dict, result: dict, txn_id: str):
    """Run LLM explanation + WhatsApp alert async (non-blocking)."""
    loop = asyncio.get_event_loop()

    # LLM explanation (blocking call in executor)
    llm_result = await loop.run_in_executor(
        None, explain_sync, txn_dict, result["risk_score"]
    )

    explanation = llm_result["explanation"]

    # Update the log entry with the real explanation
    for entry in txn_log:
        if entry.get("txn_id") == txn_id:
            entry["explanation"] = explanation
            entry["llm_latency_ms"] = llm_result["latency_ms"]
            entry["llm_source"] = llm_result["source"]
            break

    # Send WhatsApp only on BLOCK (not ALERT — don't spam the user)
    phone = txn_dict.get("phone")
    whatsapp_result = None
    if phone and result["decision"] == "BLOCK":
        whatsapp_result = await loop.run_in_executor(
            None, send_whatsapp_alert,
            phone, txn_dict, result["risk_score"], result["decision"], explanation,
        )

    # Broadcast updated explanation to dashboard
    await _broadcast({
        "type": "explanation_update",
        "txn_id": txn_id,
        "explanation": explanation,
        "llm_latency_ms": llm_result["latency_ms"],
        "llm_source": llm_result["source"],
        "whatsapp": whatsapp_result,
    })


# ── GET /transactions ─────────────────────────────────
@app.get("/transactions")
async def get_transactions(limit: int = 50):
    """Get the last N transaction results."""
    return list(txn_log)[:limit]


# ── GET /metrics ──────────────────────────────────────
@app.get("/metrics")
async def get_metrics():
    """Return model accuracy metrics."""
    # Add live stats from txn_log
    total = len(txn_log)
    blocked = sum(1 for t in txn_log if t.get("decision") == "BLOCK")
    alerted = sum(1 for t in txn_log if t.get("decision") == "ALERT")
    allowed = sum(1 for t in txn_log if t.get("decision") == "ALLOW")
    amount_saved = sum(t.get("amount", 0) for t in txn_log if t.get("decision") in ("BLOCK", "ALERT"))

    return {
        "model_metrics": store.metrics,
        "live_stats": {
            "total_transactions": total,
            "blocked": blocked,
            "alerted": alerted,
            "allowed": allowed,
            "amount_saved": round(amount_saved, 2),
        },
    }


# ── GET /feature-store/stats ──────────────────────────
@app.get("/feature-store/stats")
async def get_feature_store_stats():
    """Return feature store operational statistics."""
    return feature_store.stats


# ── WebSocket /ws ─────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.add(ws)
    try:
        while True:
            await ws.receive_text()  # keep alive
    except WebSocketDisconnect:
        ws_clients.discard(ws)


async def _broadcast(data: dict):
    """Broadcast data to all connected WebSocket clients."""
    dead = set()
    msg = json.dumps(data, default=str)
    for ws in ws_clients:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.add(ws)
    for d in dead:
        ws_clients.discard(d)


# ── POST /batch-audit ─────────────────────────────────
@app.post("/batch-audit")
async def batch_audit(transactions: List[TransactionInput] = None):
    """
    Batch-audit a list of transactions.
    Reuses the single-transaction scorer (which handles ONNX correctly).
    """
    if not transactions or len(transactions) == 0:
        return {"error": "No transactions provided", "results": []}

    t_start = time.perf_counter()
    results = []

    for i, txn in enumerate(transactions):
        txn_dict = txn.model_dump()

        # Feature store enrichment — use CSV values first, feature store as fallback
        fs = feature_store.lookup(
            vpa=txn_dict["vpa"],
            amount=txn_dict["amount"],
            device_id=txn_dict.get("device_id"),
        )
        if txn_dict.get("txn_velocity") is None:
            txn_dict["txn_velocity"] = fs["txn_velocity"]
        if txn_dict.get("device_change") is None:
            txn_dict["device_change"] = fs["device_change"]

        # Use feature store historical data ONLY if user is known
        # Otherwise use the transaction's own amount as baseline (no anomaly signal)
        if fs["is_known_user"] and fs["historical_avg_amount"] > 0:
            txn_dict["historical_avg_amount"] = fs["historical_avg_amount"]
            txn_dict["amount_zscore"] = fs["amount_zscore"]
        else:
            # Unknown user: set historical avg = current amount (ratio ~1.0, z-score ~0)
            txn_dict.setdefault("historical_avg_amount", txn_dict["amount"])
            txn_dict.setdefault("amount_zscore", 0.0)

        # Score using the same path as single /transaction endpoint
        result = score_transaction(txn_dict, store.iso_model, store.xgb_model)

        results.append({
            "index": i,
            "vpa": txn_dict.get("vpa", "unknown"),
            "amount": float(txn_dict["amount"]),
            "risk_score": result["risk_score"],
            "decision": result["decision"],
            "amount_zscore": round(float(txn_dict.get("amount_zscore", 0)), 4),
            "components": result["components"],
        })

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    n_total = len(results)
    n_blocked = sum(1 for r in results if r["decision"] == "BLOCK")
    n_alerted = sum(1 for r in results if r["decision"] == "ALERT")
    n_allowed = sum(1 for r in results if r["decision"] == "ALLOW")
    flagged = [r for r in results if r["decision"] in ("BLOCK", "ALERT")]

    return {
        "summary": {
            "total": n_total,
            "blocked": n_blocked,
            "alerted": n_alerted,
            "allowed": n_allowed,
            "total_ms": total_ms,
            "ml_inference_ms": total_ms,
            "throughput": f"{n_total} txns in {total_ms}ms",
        },
        "flagged": flagged,
        "all_results": results,
    }


# ── POST /batch-audit/csv ─────────────────────────────
@app.post("/batch-audit/csv")
async def batch_audit_csv(file: UploadFile = File(...)):
    """
    Batch-audit from a CSV file upload.
    Parses CSV into TransactionInput objects and delegates to batch_audit.
    """
    try:
        content = await file.read()
        text = content.decode("utf-8")
        # Force string columns so pandas doesn't mangle phone numbers
        df = pd.read_csv(StringIO(text), dtype={"phone": str, "device_id": str, "vpa": str})

        # Extract ground truth labels if present
        ground_truth = None
        if "is_fraud" in df.columns:
            ground_truth = df["is_fraud"].values.astype(int).tolist()

        # Map CSV columns to TransactionInput fields
        txn_list = []
        for idx, row in df.iterrows():
            txn_data = {}
            for field_name in TransactionInput.model_fields:
                if field_name in row.index and pd.notna(row[field_name]):
                    val = row[field_name]
                    # Skip 'nan' strings
                    if isinstance(val, str) and val.lower() == 'nan':
                        continue
                    # Force string fields
                    if field_name in ("vpa", "phone", "device_id"):
                        val = str(val)
                    # Force int fields
                    elif field_name in ("hour_of_day", "day_of_week", "is_new_vpa",
                                         "txn_velocity", "device_change",
                                         "location_mismatch", "vpa_age_days",
                                         "receiver_txn_count"):
                        val = int(float(val))  # int(float()) handles "3.0" strings
                    # Force float fields
                    elif field_name == "amount":
                        val = float(val)
                    txn_data[field_name] = val
            txn_list.append(TransactionInput(**txn_data))

        result = await batch_audit(txn_list)

        # If ground truth labels exist, compute precision/recall/F1
        if ground_truth and result.get("all_results"):
            predictions = [1 if r["decision"] in ("BLOCK", "ALERT") else 0
                           for r in result["all_results"]]
            tp = sum(1 for p, g in zip(predictions, ground_truth) if p == 1 and g == 1)
            fp = sum(1 for p, g in zip(predictions, ground_truth) if p == 1 and g == 0)
            tn = sum(1 for p, g in zip(predictions, ground_truth) if p == 0 and g == 0)
            fn = sum(1 for p, g in zip(predictions, ground_truth) if p == 0 and g == 1)

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            accuracy = (tp + tn) / len(ground_truth) if len(ground_truth) > 0 else 0.0

            result["evaluation"] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
                "accuracy": round(accuracy, 4),
                "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
                "total_fraud": sum(ground_truth),
                "total_legit": len(ground_truth) - sum(ground_truth),
            }

        return result
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": f"CSV processing failed: {str(e)}", "flagged": [], "summary": None}


# ── GET /user/{vpa}/profile ───────────────────────────
@app.get("/user/{vpa}/profile")
async def get_user_profile(vpa: str):
    """
    Fraud Investigator endpoint — returns full user profile
    with spending history for chart visualization.
    """
    profile = feature_store.get_profile(vpa)

    # Also gather recent transactions for this VPA from the log
    recent_txns = [
        {
            "txn_id": t.get("txn_id"),
            "amount": t.get("amount"),
            "decision": t.get("decision"),
            "risk_score": t.get("risk_score"),
            "hour_of_day": t.get("hour_of_day"),
        }
        for t in txn_log if t.get("vpa") == vpa
    ][:20]

    return {**profile, "recent_transactions": recent_txns}


# ── POST /webhook/whatsapp — Twilio incoming webhook ──
@app.post("/webhook/whatsapp")
async def whatsapp_webhook(
    From: str = fastapi.Form(""),
    Body: str = fastapi.Form(""),
):
    """
    Twilio calls this when a user replies to a WhatsApp alert.
    Handles YES (approve) / NO (confirm block) overrides.
    """
    from services.whatsapp import handle_reply, send_reply

    loop = asyncio.get_event_loop()

    # Process the reply
    result = handle_reply(From, Body)

    # Send confirmation back to user
    await loop.run_in_executor(
        None, send_reply, From, result["reply_message"]
    )

    # If the user approved a blocked transaction, update the log
    if result["action"] == "approved":
        txn_id = result["txn_id"]
        for entry in txn_log:
            if entry.get("txn_id") == txn_id:
                entry["decision"] = "ALLOW"
                entry["overridden"] = True
                entry["override_source"] = "whatsapp"
                break

        # Broadcast the override to all dashboard clients
        await _broadcast({
            "type": "override_update",
            "txn_id": txn_id,
            "new_decision": "ALLOW",
            "source": "whatsapp",
            "message": f"User approved transaction #{txn_id} via WhatsApp",
        })

    elif result["action"] == "confirmed_block":
        txn_id = result["txn_id"]
        # Broadcast confirmation to dashboard
        await _broadcast({
            "type": "override_update",
            "txn_id": txn_id,
            "new_decision": "BLOCK",
            "source": "whatsapp",
            "message": f"User confirmed block on transaction #{txn_id} via WhatsApp",
        })

    # Return TwiML empty response (Twilio expects this)
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(
        content="<Response></Response>",
        media_type="application/xml",
    )


# ── POST /override/{txn_id} — Dashboard override ─────
class OverrideInput(BaseModel):
    new_decision: str = "ALLOW"
    source: str = "dashboard"

@app.post("/override/{txn_id}")
async def override_transaction(txn_id: str, override: OverrideInput):
    """
    Override a blocked/alerted transaction from the dashboard.
    Updates the log and broadcasts to all WebSocket clients.
    """
    found = False
    for entry in txn_log:
        if entry.get("txn_id") == txn_id:
            entry["decision"] = override.new_decision
            entry["overridden"] = True
            entry["override_source"] = override.source
            found = True
            break

    if not found:
        return {"status": "error", "message": f"Transaction {txn_id} not found"}

    # Broadcast the override to all dashboard clients
    await _broadcast({
        "type": "override_update",
        "txn_id": txn_id,
        "new_decision": override.new_decision,
        "source": override.source,
        "message": f"Transaction #{txn_id} overridden to {override.new_decision} via {override.source}",
    })

    return {"status": "ok", "txn_id": txn_id, "new_decision": override.new_decision}


# ── Health ────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_ready": store.ready,
        "feature_store_users": feature_store.size,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
