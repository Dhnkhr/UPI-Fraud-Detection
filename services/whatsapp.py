"""
144_Hz Copilot — WhatsApp Alert Service (Twilio)
Sends fraud alerts via WhatsApp sandbox.
"""

import os

_client = None


def _get_client():
    global _client
    if _client is None:
        sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
        token = os.environ.get("TWILIO_AUTH_TOKEN", "")
        if not sid or not token:
            return None
        from twilio.rest import Client
        _client = Client(sid, token)
    return _client


def send_whatsapp_alert(phone: str, txn: dict, score: float, decision: str, explanation: str) -> dict:
    """
    Send a WhatsApp fraud alert.
    Returns status dict.
    """
    client = _get_client()

    # Mask VPA for privacy
    vpa = txn.get("vpa", "unknown@upi")
    masked_vpa = vpa[:3] + "***" + vpa[vpa.index("@"):] if "@" in vpa else vpa[:3] + "***"

    message_body = f"""🚨 UPI Fraud Alert | 144_Hz Copilot

Transaction of Rs.{txn.get('amount', 0):,.0f} to {masked_vpa} flagged.
Risk Score: {score:.2f}/1.0 — {'AUTO BLOCKED' if decision == 'BLOCK' else 'NEEDS REVIEW'}

Reason: {explanation}

Reply YES to approve | NO to confirm block"""

    if client is None:
        return {
            "status": "skipped",
            "reason": "Twilio credentials not configured",
            "message": message_body,
        }

    try:
        from_number = os.environ.get("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886")
        msg = client.messages.create(
            from_=from_number,
            to=f"whatsapp:{phone}",
            body=message_body,
        )
        return {"status": "sent", "sid": msg.sid, "message": message_body}
    except Exception as e:
        return {"status": "error", "error": str(e), "message": message_body}
