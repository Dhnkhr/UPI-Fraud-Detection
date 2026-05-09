"""
144_Hz Copilot — WhatsApp Alert Service (Twilio)
Sends fraud alerts via WhatsApp sandbox.
Supports user overrides: reply YES to approve, NO to confirm block.
"""

import os

_client = None

# ── Pending overrides store ──────────────────────────────
# Maps normalized phone → { txn_id, vpa, amount, decision, timestamp }
pending_overrides: dict = {}


def _get_client():
    global _client
    if _client is None:
        from config import TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN
        if not TWILIO_ACCOUNT_SID or not TWILIO_AUTH_TOKEN:
            return None
        from twilio.rest import Client
        _client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    return _client


def normalize_phone(phone: str) -> str:
    """Normalize phone to international format (+91...)."""
    phone = phone.strip()
    if len(phone) == 10 and phone.isdigit():
        phone = f"+91{phone}"
    elif not phone.startswith("+"):
        phone = f"+{phone}"
    return phone


def send_whatsapp_alert(phone: str, txn: dict, score: float, decision: str, explanation: str) -> dict:
    """
    Send a WhatsApp fraud alert and register the transaction for override.
    Returns status dict.
    """
    import time
    client = _get_client()
    phone = normalize_phone(phone)

    txn_id = txn.get("txn_id", "unknown")

    # Mask VPA for privacy
    vpa = txn.get("vpa", "unknown@upi")
    masked_vpa = vpa[:3] + "***" + vpa[vpa.index("@"):] if "@" in vpa else vpa[:3] + "***"

    # Extract explanation text for the message
    if isinstance(explanation, dict):
        explain_text = explanation.get("english", str(explanation))
    else:
        explain_text = str(explanation)

    message_body = f"""🚨 UPI Fraud Alert | 144_Hz Copilot

Transaction #{txn_id} of Rs.{txn.get('amount', 0):,.0f} to {masked_vpa} flagged.
Risk Score: {score:.2f}/1.0 — {'AUTO BLOCKED' if decision == 'BLOCK' else 'NEEDS REVIEW'}

Reason: {explain_text}

Reply YES to approve this payment.
Reply NO to confirm the block."""

    # Register for override (latest blocked txn per phone)
    pending_overrides[phone] = {
        "txn_id": txn_id,
        "vpa": vpa,
        "amount": txn.get("amount", 0),
        "decision": decision,
        "timestamp": time.time(),
    }

    if client is None:
        return {
            "status": "skipped",
            "reason": "Twilio credentials not configured",
            "message": message_body,
        }

    try:
        from config import TWILIO_WHATSAPP_FROM
        from_number = TWILIO_WHATSAPP_FROM
        msg = client.messages.create(
            from_=from_number,
            to=f"whatsapp:{phone}",
            body=message_body,
        )
        return {"status": "sent", "sid": msg.sid, "message": message_body}
    except Exception as e:
        return {"status": "error", "error": str(e), "message": message_body}


def handle_reply(from_phone: str, body: str) -> dict:
    """
    Handle a user's WhatsApp reply (YES/NO).
    Returns a dict with override result and a reply message to send back.
    """
    phone = normalize_phone(from_phone.replace("whatsapp:", ""))
    reply = body.strip().upper()

    pending = pending_overrides.get(phone)

    if not pending:
        return {
            "action": "no_pending",
            "reply_message": "ℹ️ No pending flagged transaction found for your number. No action needed.",
        }

    txn_id = pending["txn_id"]
    amount = pending["amount"]
    vpa = pending["vpa"]

    if reply in ("YES", "Y", "APPROVE", "ALLOW"):
        # User approves the transaction
        del pending_overrides[phone]
        return {
            "action": "approved",
            "txn_id": txn_id,
            "new_decision": "ALLOW",
            "reply_message": f"✅ Transaction #{txn_id} of Rs.{amount:,.0f} has been APPROVED by you. Payment will proceed.",
        }
    elif reply in ("NO", "N", "BLOCK", "DENY"):
        # User confirms the block
        del pending_overrides[phone]
        return {
            "action": "confirmed_block",
            "txn_id": txn_id,
            "new_decision": "BLOCK",
            "reply_message": f"🛑 Transaction #{txn_id} of Rs.{amount:,.0f} remains BLOCKED. Your account is safe.",
        }
    else:
        return {
            "action": "unknown",
            "txn_id": txn_id,
            "reply_message": f"⚠️ Sorry, I didn't understand \"{body}\". Please reply YES to approve or NO to block transaction #{txn_id}.",
        }


def send_reply(to_phone: str, message: str) -> dict:
    """Send a reply message back to the user on WhatsApp."""
    client = _get_client()
    phone = normalize_phone(to_phone.replace("whatsapp:", ""))

    if client is None:
        return {"status": "skipped", "message": message}

    try:
        from config import TWILIO_WHATSAPP_FROM
        msg = client.messages.create(
            from_=TWILIO_WHATSAPP_FROM,
            to=f"whatsapp:{phone}",
            body=message,
        )
        return {"status": "sent", "sid": msg.sid}
    except Exception as e:
        return {"status": "error", "error": str(e)}
