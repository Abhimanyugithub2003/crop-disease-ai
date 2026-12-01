import asyncio
import os
import tempfile
import cv2
import httpx
import numpy as np
import torch

from backend.database.db import HistoryStore
from backend.main import app
from models.classification.gradcam import GradCAM
from models.classification.model import build, target_layer
from models.preprocessing import check_image_quality, preprocess_for_classifier
from models.segmentation.unet import UNet
from models.severity.estimate import estimate
from recommendation.rules import list_diseases, recommend
from recommendation.weather import weather_risk


def synth_leaf() -> np.ndarray:
    im = np.full((256, 256, 3), 40, np.uint8)
    cv2.ellipse(im, (128, 128), (90, 110), 0, 0, 360, (40, 160, 60), -1)
    cv2.circle(im, (120, 120), 25, (20, 50, 90), -1)
    return im


def test_quality_and_preprocess():
    im = synth_leaf()
    q = check_image_quality(im)
    assert "metrics" in q and q["metrics"]["width"] == 256
    arr = preprocess_for_classifier(im)
    assert arr.shape == (1, 3, 224, 224) and arr.dtype == np.float32


def test_severity():
    r = estimate(synth_leaf())
    assert 3 < r["severity_pct"] < 30
    assert r["leaf_pixels"] > r["lesion_pixels"] > 0


def test_models_and_gradcam():
    for arch in ("efficientnet_b0", "mobilenet_v3", "resnet50"):
        m = build(4, pretrained=False, arch=arch)
        m.eval()
        x = torch.randn(1, 3, 224, 224)
        out = m(x)
        assert out.shape == (1, 4)

    m = build(4, pretrained=False, arch="mobilenet_v3")
    m.eval()
    cam = GradCAM(m, target_layer(m, "mobilenet_v3"))
    x = torch.randn(1, 3, 224, 224, requires_grad=True)
    overlay = cam.generate(x, synth_leaf(), class_idx=0)
    assert overlay.shape == (256, 256, 3)

    u = UNet()
    u_out = u(torch.randn(1, 3, 256, 256))
    assert u_out.shape == (1, 2, 256, 256)


def test_recommendations_and_multilingual():
    assert len(list_diseases()) >= 14
    en = recommend("Tomato___Early_blight", "High", weather_risk(25, 90, 10), lang="en")
    hi = recommend("Tomato___Early_blight", "High", lang="hi")
    pa = recommend("Tomato___Early_blight", "High", lang="pa")
    assert "consult" in " ".join(en["steps"]).lower()
    assert hi["language"] == "hi" and hi["disease"] != en["disease"]
    assert pa["language"] == "pa" and pa["disease"] != en["disease"]


def test_weather():
    assert weather_risk(25, 90, 10)["level"] == "High"
    assert weather_risk() is None


def test_history_store_and_api():
    with tempfile.TemporaryDirectory() as tmp:
        db = HistoryStore(sqlite_path=os.path.join(tmp, "test.db"))
        db.save({"crop": "Tomato", "class": "Tomato___Early_blight", "disease_name": "Early blight", "severity_pct": 12.5, "severity_level": "Moderate"})
        assert db.stats()["total_scans"] == 1
        db.clear()
        assert db.stats()["total_scans"] == 0

    async def _check_api():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            assert (await client.get("/api/health")).status_code == 200
            assert len((await client.get("/api/diseases")).json()["diseases"]) >= 14

            ok, buf = cv2.imencode(".png", synth_leaf())
            assert ok
            res = await client.post(
                "/api/predict",
                files={"file": ("leaf.png", buf.tobytes(), "image/png")},
                data={"temp_c": "26", "humidity": "88", "rain_mm": "12", "lang": "en"},
            )
            assert res.status_code == 200
            body = res.json()
            assert "severity_pct" in body and "overlay_png_b64" in body
            assert body["weather_risk"]["level"] == "High"

            res_untrained_crop = await client.post(
                "/api/predict",
                files={"file": ("leaf.png", buf.tobytes(), "image/png")},
                data={"crop_hint": "Potato", "lang": "en"},
            )
            assert res_untrained_crop.status_code == 200
            assert res_untrained_crop.json()["class"] == "_default"
            assert await client.delete("/api/history") is not None

    asyncio.run(_check_api())
