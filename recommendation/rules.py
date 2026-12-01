"""Rule-based agricultural recommendations with multilingual support (en, hi, pa).
By design NO pesticide names, dosages, or application schedules are generated:
chemical control must come from verified, locally approved agricultural guidance."""
import json
import os

_DB_PATH = os.path.join(os.path.dirname(__file__), "disease_database.json")
with open(_DB_PATH, encoding="utf-8") as _f:
    DB = json.load(_f)

_DISCLAIMERS = {
    "en": "A photo cannot give a definitive diagnosis. Confirm with a local agricultural expert.",
    "hi": "केवल फोटो से अंतिम निदान संभव नहीं है। स्थानीय कृषि विशेषज्ञ से पुष्टि करें।",
    "pa": "ਕੇਵਲ ਫੋਟੋ ਨਾਲ ਪੱਕਾ ਨਿਦਾਨ ਸੰਭਵ ਨਹੀਂ ਹੈ। ਸਥਾਨਕ ਖੇਤੀਬਾੜੀ ਮਾਹਿਰ ਤੋਂ ਪੁਸ਼ਟੀ ਕਰੋ।",
}

_HIGH_SEVERITY_NOTE = {
    "en": "Visible damage is high: act soon and consult local agricultural guidance on approved management options.",
    "hi": "पत्ती पर नुकसान अधिक दिख रहा है: शीघ्र कार्रवाई करें और अनुमोदित प्रबंधन के लिए स्थानीय कृषि सलाह लें।",
    "pa": "ਪੱਤੇ 'ਤੇ ਨੁਕਸਾਨ ਜ਼ਿਆਦਾ ਦਿਖ ਰਿਹਾ ਹੈ: ਜਲਦੀ ਕਦਮ ਚੁੱਕੋ ਅਤੇ ਪ੍ਰਮਾਣਿਤ ਪ੍ਰਬੰਧਨ ਲਈ ਸਥਾਨਕ ਖੇਤੀ ਸਲਾਹ ਲਓ।",
}

_WEATHER_NOTE = {
    "en": "Current weather favours disease spread; re-inspect the crop every 1-2 days.",
    "hi": "वर्तमान मौसम रोग के फैलाव के अनुकूल है; हर 1-2 दिन में फसल की दोबारा जांच करें।",
    "pa": "ਮੌਜੂਦਾ ਮੌਸਮ ਬਿਮਾਰੀ ਦੇ ਫੈਲਣ ਲਈ ਅਨੁਕੂਲ ਹੈ; ਹਰ 1-2 ਦਿਨਾਂ ਵਿੱਚ ਫ਼ਸਲ ਦੀ ਦੁਬਾਰਾ ਜਾਂਚ ਕਰੋ।",
}


def recommend(disease_key: str, severity_level: str, risk: dict | None = None, lang: str = "en") -> dict:
    """Return structured, localized disease information and safe next steps."""
    lang = lang if lang in ("en", "hi", "pa") else "en"
    info = DB.get(disease_key, DB["_default"])
    healthy = disease_key.endswith("healthy")

    localized = info.get(lang) if lang != "en" else None
    name = localized["name"] if localized else info["name"]
    symptoms = localized["symptoms"] if localized else info["symptoms"]
    steps = list(localized["steps"] if localized else info["steps"])

    if not healthy and severity_level == "High":
        steps.insert(0, _HIGH_SEVERITY_NOTE[lang])
    if risk and risk.get("level") in ("Elevated", "High") and not healthy:
        steps.append(_WEATHER_NOTE[lang])

    return {
        "crop": info.get("crop", "Unknown"),
        "disease": name,
        "cause": info.get("cause", "Unknown"),
        "symptoms": symptoms,
        "steps": steps,
        "language": lang,
        "healthy": healthy,
        "disclaimer": _DISCLAIMERS[lang],
    }


def list_diseases() -> list[dict]:
    """Return summary metadata for all diseases in the knowledge base."""
    items = []
    for key, info in DB.items():
        if key == "_default":
            continue
        items.append({
            "key": key,
            "crop": info.get("crop", "Unknown"),
            "name": info["name"],
            "cause": info.get("cause", "-"),
            "symptoms": info.get("symptoms", "-"),
            "healthy": key.endswith("healthy"),
        })
    return items
