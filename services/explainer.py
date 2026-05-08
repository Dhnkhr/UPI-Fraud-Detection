"""
144_Hz Copilot — LLM Explainer (Groq / Llama-3)
Generates Hinglish fraud explanations asynchronously.
"""

import os
import time

# Groq client — initialised lazily
_client = None


def _get_client():
    global _client
    if _client is None:
        from groq import Groq
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key:
            return None
        _client = Groq(api_key=api_key)
    return _client


def explain_sync(txn: dict, score: float) -> dict:
    """
    Generate a Hinglish explanation for a flagged transaction.
    Returns the explanation text and latency.
    Falls back to a template if Groq is unavailable.
    """
    t0 = time.perf_counter()

    client = _get_client()

    if client is None:
        # Fallback — template-based explanation
        explanation = _template_explanation(txn, score)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        return {"explanation": explanation, "latency_ms": latency, "source": "template"}

    prompt = f"""You are a fraud analyst for a UPI payment system. A transaction was flagged with risk score {score:.2f}/1.00.

Transaction context (PII removed):
- Amount: Rs.{txn.get('amount', 0):,.0f}
- Time: {txn.get('hour_of_day', txn.get('hour', 12))}:00 hrs
- New recipient: {'Yes' if txn.get('is_new_vpa') else 'No'}
- Transactions in last 10 min: {txn.get('txn_velocity', 0)}
- Device change detected: {'Yes' if txn.get('device_change') else 'No'}
- Location mismatch: {'Yes' if txn.get('location_mismatch') else 'No'}
- VPA age: {txn.get('vpa_age_days', 0)} days

In exactly 2 sentences, explain in simple Hindi+English (Hinglish) why this was flagged.
Start with: "Aapka transaction rok diya gaya kyunki..."
Keep it under 50 words. Be specific about which signals triggered the flag."""

    try:
        response = client.chat.completions.create(
            model=os.environ.get("GROQ_MODEL", "llama3-8b-8192"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0.3,
        )
        explanation = response.choices[0].message.content.strip()
        latency = round((time.perf_counter() - t0) * 1000, 2)
        return {"explanation": explanation, "latency_ms": latency, "source": "groq"}
    except Exception as e:
        explanation = _template_explanation(txn, score)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        return {"explanation": explanation, "latency_ms": latency, "source": "template", "error": str(e)}


def _template_explanation(txn: dict, score: float) -> str:
    """Fallback Hinglish explanation when LLM is unavailable."""
    reasons = []
    amount = float(txn.get("amount", 0))
    hour = int(txn.get("hour_of_day", txn.get("hour", 12)))

    if amount > 20000:
        reasons.append(f"Rs.{amount:,.0f} ki badi amount detect hui")
    if txn.get("is_new_vpa"):
        reasons.append("nayi VPA ko pehli baar payment")
    if hour in range(1, 5):
        reasons.append(f"raat {hour} baje unusual time pe transaction")
    if txn.get("device_change"):
        reasons.append("naya device detect hua")
    if txn.get("location_mismatch"):
        reasons.append("aapki usual location se alag jagah se")
    if int(txn.get("txn_velocity", 0)) > 4:
        reasons.append(f"10 minute mein {txn['txn_velocity']} transactions")

    if not reasons:
        reasons.append("multiple risk signals combine hue")

    joined = ", ".join(reasons[:3])
    return f"Aapka transaction rok diya gaya kyunki {joined}. Risk score {score:.2f}/1.00 hai — safety ke liye block kiya gaya."
