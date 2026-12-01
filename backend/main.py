"""FastAPI backend for Crop Disease Detection & Recommendation System.
Run: uvicorn backend.main:app --reload   (open http://localhost:8000)"""
from __future__ import annotations

import base64
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.database.db import HistoryStore
from models.preprocessing import check_image_quality
from models.severity.estimate import estimate
from recommendation.rules import list_diseases, recommend
from recommendation.weather import fetch_live_weather, weather_risk

try:
    from models.classification.predict import load_if_exists as load_clf
    clf = load_clf()
except Exception:
    clf = None

try:
    from models.segmentation.predict import load_if_exists as load_unet
    unet = load_unet()
except Exception:
    unet = None

ROOT = os.path.dirname(os.path.dirname(__file__))
FRONTEND_DIR = os.path.join(ROOT, "frontend")

app = FastAPI(title="Crop Disease AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

store = HistoryStore()


def _encode_png(bgr: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf).decode("ascii")


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "classifier_loaded": clf is not None,
        "unet_loaded": unet is not None,
        "db_backend": store.backend,
    }


@app.get("/api/diseases")
def diseases():
    return {"diseases": list_diseases()}


@app.get("/api/weather")
def live_weather(
    city: str | None = Query(None),
    lat: float | None = Query(None),
    lon: float | None = Query(None),
):
    try:
        return fetch_live_weather(city=city, lat=lat, lon=lon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Weather lookup failed: {exc}") from exc


@app.get("/api/history")
def history(limit: int = Query(50, ge=1, le=200)):
    return {"items": store.list_recent(limit=limit), "stats": store.stats()}


@app.delete("/api/history")
def clear_history():
    store.clear()
    return {"cleared": True}


@app.post("/predict")
@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    temp_c: float | None = Form(None),
    humidity: float | None = Form(None),
    rain_mm: float | None = Form(None),
    lang: str = Form("en"),
    crop_hint: str = Form("Auto"),
):
    raw = await file.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not read image")

    quality = check_image_quality(img)
    sev = estimate(img, unet_predict=unet)
    risk = weather_risk(temp_c, humidity, rain_mm)

    gradcam_b64 = None
    model_notice = None
    if clf is not None:
        trained_crops = {c.split("___")[0].split(",")[0] for c in clf.classes}
        if crop_hint != "Auto" and crop_hint not in trained_crops:
            key, conf, alts = "_default", None, []
            model_notice = (
                f"The loaded classifier is only trained on {', '.join(sorted(trained_crops))}. "
                f"Showing segmentation & severity only for {crop_hint}."
            )
        else:
            top, cam_img = clf.predict_with_gradcam(img, k=3)
            key, conf = top[0]
            alts = [{"class": c, "p": round(p, 3)} for c, p in top]
            gradcam_b64 = _encode_png(cam_img)
            has_healthy = any(c.endswith("healthy") for c in clf.classes)
            if conf < 0.75:
                model_notice = (
                    f"Low classification confidence ({conf * 100:.1f}%). "
                    "This image may be a different crop, a healthy leaf, or outside the trained classes."
                )
                key = "_default"
            elif sev["severity_pct"] < 1.0 and not has_healthy:
                model_notice = (
                    "Very low visible lesion area (<1%). Because the current model has no 'healthy' "
                    "training class, the diagnosis is marked unconfirmed."
                )
                key = "_default"
    else:
        key, conf, alts = "_default", None, []

    rec = recommend(key, sev["severity_level"], risk, lang=lang)
    resized_orig = cv2.resize(img, (256, 256))

    saved = store.save({
        "filename": file.filename or "leaf.jpg",
        "crop": rec["crop"],
        "class": key,
        "disease_name": rec["disease"],
        "confidence": round(conf, 3) if conf is not None else None,
        "severity_pct": sev["severity_pct"],
        "severity_level": sev["severity_level"],
        "weather_risk_level": risk["level"] if risk else None,
        "language": rec["language"],
    })

    return {
        "id": saved.get("id"),
        "classifier_loaded": clf is not None,
        "unet_loaded": unet is not None,
        "segmentation_method": sev["segmentation_method"],
        "class": key,
        "confidence": round(conf, 3) if conf is not None else None,
        "top3": alts,
        "severity_pct": sev["severity_pct"],
        "severity_level": sev["severity_level"],
        "leaf_pixels": sev["leaf_pixels"],
        "lesion_pixels": sev["lesion_pixels"],
        "quality": quality,
        "model_notice": model_notice,
        "weather_risk": risk,
        "recommendation": rec,
        "original_png_b64": _encode_png(resized_orig),
        "overlay_png_b64": _encode_png(sev["overlay"]),
        "gradcam_png_b64": gradcam_b64,
    }
