"""Heuristic blight-style weather risk score (NOT a validated forecast), plus optional
live weather lookup via Open-Meteo (no API key required). Replace heuristic with a
trained RandomForest/XGBoost/LSTM on labelled weather+disease history for research."""
from __future__ import annotations

import requests


def weather_risk(temp_c: float | None = None, humidity: float | None = None, rain_mm: float | None = None) -> dict | None:
    """Estimate heuristic disease-favouring weather risk from temperature, humidity, and rain."""
    if temp_c is None or humidity is None:
        return None
    rain = rain_mm or 0.0
    score = (
        (2 if 18 <= temp_c <= 30 else 0)
        + (3 if humidity >= 85 else 1 if humidity >= 70 else 0)
        + (1 if rain >= 5 else 0)
    )
    level = "High" if score >= 5 else "Elevated" if score >= 3 else "Low"
    advisory = {
        "High": "Warm/humid/wet conditions strongly favour fungal and oomycete spread. Inspect leaves every 1-2 days.",
        "Elevated": "Moderately favourable conditions for foliar disease. Monitor lower canopy regularly.",
        "Low": "Current conditions are less favourable for rapid foliar disease spread.",
    }[level]
    return {
        "level": level,
        "score": score,
        "advisory": advisory,
        "inputs": {"temp_c": round(float(temp_c), 1), "humidity": round(float(humidity), 1), "rain_mm": round(float(rain), 1)},
    }


def fetch_live_weather(city: str | None = None, lat: float | None = None, lon: float | None = None) -> dict:
    """Fetch current temperature, humidity, and rain from Open-Meteo."""
    location_label = None
    if city and (lat is None or lon is None):
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        geo.raise_for_status()
        results = geo.json().get("results") or []
        if not results:
            raise ValueError(f"Location '{city}' not found")
        top = results[0]
        lat, lon = top["latitude"], top["longitude"]
        location_label = f"{top['name']}, {top.get('country', '')}".strip(", ")

    if lat is None or lon is None:
        raise ValueError("Provide either city or lat/lon")

    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,rain",
        },
        timeout=6,
    )
    resp.raise_for_status()
    cur = resp.json().get("current", {})
    temp_c = cur.get("temperature_2m")
    humidity = cur.get("relative_humidity_2m")
    rain_mm = cur.get("rain", 0.0)
    return {
        "location": location_label or f"{lat:.2f}, {lon:.2f}",
        "temp_c": temp_c,
        "humidity": humidity,
        "rain_mm": rain_mm,
        "risk": weather_risk(temp_c, humidity, rain_mm),
    }
