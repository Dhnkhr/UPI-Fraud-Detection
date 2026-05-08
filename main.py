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

    # Send WhatsApp if phone provided
    phone = txn_dict.get("phone")
    whatsapp_result = None
    if phone:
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
    Batch-audit a list of transactions using vectorised ML inference.
    Accepts a JSON array of TransactionInput objects.
    Returns per-transaction decisions with aggregate statistics.
    """
    from services.feature_eng import extract_features_df
    from models.rule_engine import rule_engine
    from config import THRESHOLD_ALLOW, THRESHOLD_ALERT, WEIGHT_ISO, WEIGHT_XGB
    from services.scorer import normalize_iso_score

    if not transactions or len(transactions) == 0:
        return {"error": "No transactions provided", "results": []}

    t_start = time.perf_counter()

    # Convert to list of dicts
    rows = [t.model_dump() for t in transactions]

    # Enrich with feature store (per-transaction for Z-Score accuracy)
    for row in rows:
        fs = feature_store.lookup(
            vpa=row["vpa"],
            amount=row["amount"],
            device_id=row.get("device_id"),
        )
        if row.get("txn_velocity") is None:
            row["txn_velocity"] = fs["txn_velocity"]
        if row.get("device_change") is None:
            row["device_change"] = fs["device_change"]
        row["historical_avg_amount"] = fs["historical_avg_amount"]
        row["amount_zscore"] = fs["amount_zscore"]
        row["fs_is_known_user"] = fs["is_known_user"]

    df = pd.DataFrame(rows)

    # Ensure required columns exist with defaults
    defaults = {
        "hour_of_day": 12, "day_of_week": 2, "is_new_vpa": 0,
        "txn_velocity": 0, "device_change": 0, "location_mismatch": 0,
        "vpa_age_days": 365, "receiver_txn_count": 50,
        "historical_avg_amount": 0.0, "amount_zscore": 0.0,
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default

    # ── Layer 1: Rule engine (per-row) ────────────────────
    rule_scores = []
    for _, row in df.iterrows():
        rule_scores.append(rule_engine(row.to_dict()))
    df["rule_score"] = rule_scores

    # ── Layer 2+3: Vectorised ML inference ────────────────
    t_ml = time.perf_counter()
    X = extract_features_df(df)

    iso_raw = store.iso_model.decision_function(X)
    iso_scores = np.array([normalize_iso_score(s) for s in iso_raw])

    xgb_scores = store.xgb_model.predict_proba(X)[:, 1]
    ml_ms = round((time.perf_counter() - t_ml) * 1000, 2)

    # ── Ensemble scoring ──────────────────────────────────
    results = []
    for i, row in df.iterrows():
        rs = row["rule_score"]
        iso_s = float(iso_scores[i])
        xgb_s = float(xgb_scores[i])

        if rs is not None and rs >= 0.9:
            final = float(rs)
            decision = "BLOCK"
        elif rs is not None:
            final = float(WEIGHT_ISO * iso_s + WEIGHT_XGB * xgb_s + 0.2 * rs)
            final = max(0.0, min(1.0, final))
            decision = "BLOCK" if final >= THRESHOLD_ALERT else "ALERT" if final >= THRESHOLD_ALLOW else "ALLOW"
        else:
            wt = WEIGHT_ISO + WEIGHT_XGB
            final = float((WEIGHT_ISO / wt) * iso_s + (WEIGHT_XGB / wt) * xgb_s)
            final = max(0.0, min(1.0, final))
            decision = "BLOCK" if final >= THRESHOLD_ALERT else "ALERT" if final >= THRESHOLD_ALLOW else "ALLOW"

        results.append({
            "index": int(i),
            "vpa": row.get("vpa", "unknown"),
            "amount": float(row["amount"]),
            "risk_score": round(final, 4),
            "decision": decision,
            "amount_zscore": round(float(row.get("amount_zscore", 0)), 4),
            "components": {
                "rule_engine": round(float(rs), 4) if rs is not None else None,
                "isolation_forest": round(iso_s, 4),
                "xgboost": round(xgb_s, 4),
            },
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
            "ml_inference_ms": ml_ms,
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
    content = await file.read()
    text = content.decode("utf-8")
    df = pd.read_csv(StringIO(text))

    # Map CSV columns to TransactionInput fields
    txn_list = []
    for _, row in df.iterrows():
        txn_data = {}
        for field_name in TransactionInput.model_fields:
            if field_name in row.index and pd.notna(row[field_name]):
                txn_data[field_name] = row[field_name]
        txn_list.append(TransactionInput(**txn_data))

    return await batch_audit(txn_list)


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
