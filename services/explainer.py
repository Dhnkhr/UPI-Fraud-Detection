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
        from config import GROQ_API_KEY
        if not GROQ_API_KEY:
            return None
        _client = Groq(api_key=GROQ_API_KEY)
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

    # Translate technical signals into human-friendly descriptions
    zscore = float(txn.get('amount_zscore', 0))
    amount = float(txn.get('amount', 0))
    hour = int(txn.get('hour_of_day', txn.get('hour', 12)))
    velocity = int(txn.get('txn_velocity', 0))

    triggers = []
    if zscore > 2:
        triggers.append(f"this amount (Rs.{amount:,.0f}) is unusually large compared to your normal spending pattern")
    if txn.get('is_new_vpa'):
        triggers.append("you are sending money to someone you have never paid before")
    if hour in range(0, 6):
        triggers.append(f"this payment was made at an unusual hour ({hour}:00 AM)")
    if velocity > 3:
        triggers.append(f"you made {velocity} payments in a very short time")
    if txn.get('device_change'):
        triggers.append("this payment was made from a new or different device")
    if txn.get('location_mismatch'):
        triggers.append("this payment came from an unusual location")

    if not triggers:
        triggers.append("multiple safety checks were triggered at the same time")

    trigger_summary = "; ".join(triggers[:3])

    prompt = f"""You are a banking safety assistant explaining a flagged UPI payment to an everyday user.

Why this payment was flagged: {trigger_summary}.
Amount: Rs.{amount:,.0f} | Risk score: {score:.2f}/1.00

IMPORTANT RULES:
- Write like you are talking to a regular person, NOT a tech expert.
- NEVER use technical terms like "Z-Score", "anomaly", "velocity", "VPA age", "deviation", "threshold", or "statistical".
- Use simple words like "unusually large", "first time", "too many payments", "odd timing", "new phone/device".
- Be warm and reassuring — explain WHY it was blocked and that it is for their safety.

Generate exactly 2 short sentences.
Return the result strictly as a JSON object with two keys:
1. "english": Simple English explanation (2 sentences, under 50 words). A 10th-grader should understand it.
2. "hindi": Simple Hindi explanation in Devanagari script (2 sentences, under 50 words). Do NOT use Romanized Hindi or English words.

Return ONLY the JSON object, no markdown formatting."""

    try:
        from config import GROQ_MODEL
        response = client.chat.completions.create(
            model=GROQ_MODEL,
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
