"""
144_Hz Copilot — LLM Explainer (Groq / Llama-3)
Generates bilingual (English + Hindi) fraud explanations asynchronously.
Returns a dict with 'english' and 'hindi' keys for frontend language toggle.
"""

import json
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
    Generate bilingual (English + Hindi) explanation for a flagged transaction.
    Returns dict with 'explanation' (dict with 'english'/'hindi'), latency, source.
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
- Z-Score: {txn.get('amount_zscore', 0)}

Generate an explanation in exactly two sentences. Be specific about the triggers.
Return the result strictly as a JSON object with two keys:
1. "english": Professional English explanation (2 sentences, under 50 words).
2. "hindi": Pure Hindi explanation in Devanagari script (2 sentences, under 50 words). Do NOT use Romanized Hindi.

Return ONLY the JSON object, no markdown formatting."""

    try:
        response = client.chat.completions.create(
            model=os.environ.get("GROQ_MODEL", "llama3-8b-8192"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=250,
            temperature=0.3,
        )
        raw = response.choices[0].message.content.strip()

        # Parse the JSON response from LLM
        explanation = _parse_bilingual(raw, txn, score)

        latency = round((time.perf_counter() - t0) * 1000, 2)
        return {"explanation": explanation, "latency_ms": latency, "source": "groq"}
    except Exception as e:
        explanation = _template_explanation(txn, score)
        latency = round((time.perf_counter() - t0) * 1000, 2)
        return {"explanation": explanation, "latency_ms": latency, "source": "template", "error": str(e)}


def _parse_bilingual(raw: str, txn: dict, score: float) -> dict:
    """
    Attempt to parse bilingual JSON from LLM output.
    Falls back to template if parsing fails.
    """
    try:
        # Strip potential markdown code fences
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        if text.startswith("json"):
            text = text[4:].strip()

        parsed = json.loads(text)
        if isinstance(parsed, dict) and "english" in parsed and "hindi" in parsed:
            return {
                "english": str(parsed["english"]).strip(),
                "hindi": str(parsed["hindi"]).strip(),
            }
    except (json.JSONDecodeError, KeyError, TypeError):
        pass

    # If JSON parsing failed, use raw text as English and generate Hindi template
    template = _template_explanation(txn, score)
    return {
        "english": raw,
        "hindi": template["hindi"],
    }


def _template_explanation(txn: dict, score: float) -> dict:
    """Fallback bilingual explanation when LLM is unavailable."""
    amount = float(txn.get("amount", 0))
    hour = int(txn.get("hour_of_day", txn.get("hour", 12)))

    # English reasons
    en_reasons = []
    hi_reasons = []

    if amount > 20000:
        en_reasons.append(f"a high-value transfer of Rs.{amount:,.0f}")
        hi_reasons.append(f"Rs.{amount:,.0f} की बड़ी राशि का लेन-देन")
    if txn.get("is_new_vpa"):
        en_reasons.append("payment to an unrecognized recipient")
        hi_reasons.append("एक अपरिचित प्राप्तकर्ता को भुगतान")
    if hour in range(1, 5):
        en_reasons.append(f"unusual activity at {hour}:00 AM")
        hi_reasons.append(f"रात {hour} बजे असामान्य समय पर लेन-देन")
    if txn.get("device_change"):
        en_reasons.append("a new device was detected")
        hi_reasons.append("एक नया उपकरण पाया गया")
    if txn.get("location_mismatch"):
        en_reasons.append("location mismatch with usual patterns")
        hi_reasons.append("सामान्य स्थान से अलग जगह से लेन-देन")
    if int(txn.get("txn_velocity", 0)) > 4:
        en_reasons.append(f"{txn['txn_velocity']} transactions in rapid succession")
        hi_reasons.append(f"तेज़ी से {txn['txn_velocity']} लेन-देन")

    if not en_reasons:
        en_reasons.append("multiple risk signals were triggered simultaneously")
        hi_reasons.append("एक साथ कई जोखिम संकेत सक्रिय हुए")

    en_joined = ", ".join(en_reasons[:3])
    hi_joined = ", ".join(hi_reasons[:3])

    return {
        "english": f"This transaction was blocked due to {en_joined}. Risk score: {score:.2f}/1.00 — blocked for your safety.",
        "hindi": f"यह लेन-देन रोक दिया गया क्योंकि {hi_joined}। जोखिम स्कोर {score:.2f}/1.00 है — आपकी सुरक्षा के लिए रोका गया।",
    }
