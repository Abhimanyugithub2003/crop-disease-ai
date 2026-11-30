# Crop Disease AI (Tomato / Potato / Pepper)
# Crop Disease AI (Tomato / Potato / Pepper)

Deep Learning-based crop disease detection, U-Net / HSV lesion segmentation, severity estimation, Grad-CAM visual explanations, weather-based disease risk assessment, and multilingual (English / Hindi / Punjabi) agricultural recommendations, served by FastAPI.

## Features
- **Classification**: Transfer learning with EfficientNet-B0, MobileNetV3, or ResNet50 (`models/classification/`).
- **Explainability**: Grad-CAM heatmaps highlighting leaf regions driving the prediction (`models/classification/gradcam.py`).
- **Segmentation & Severity**: U-Net (`models/segmentation/`) with classical HSV fallback (`models/severity/estimate.py`) to compute affected leaf area percentage (`Low 0-5%`, `Moderate 5-20%`, `High >20%`).
- **Image Quality Checks**: Blur, brightness, and resolution checks before diagnosis (`models/preprocessing.py`).
- **Recommendation Engine**: Verified cultural/sanitation guidance for 15 Tomato, Potato, and Bell Pepper classes in English, Hindi, and Punjabi (`recommendation/disease_database.json`, `recommendation/rules.py`).
- **Weather Risk**: Heuristic blight-risk scoring with optional live weather lookup via Open-Meteo (`recommendation/weather.py`).
- **History & Analytics**: Prediction persistence with MongoDB (`MONGO_URI`) and automatic SQLite fallback (`backend/database/db.py`).

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the web app immediately (works in severity + segmentation mode even before training):
   ```bash
   uvicorn backend.main:app --reload
   ```
   Open http://localhost:8000

## Training & Evaluation (PlantVillage / PlantDoc)
1. Place PlantVillage class folders in `dataset/raw/` and split:
   ```bash
   python prepare_data.py dataset/raw dataset/processed --crops Tomato Potato Pepper
   ```
2. Train classifier (`efficientnet_b0`, `mobilenet_v3`, or `resnet50`):
   ```bash
   python -m models.classification.train --data dataset/processed --epochs 8 --arch efficientnet_b0
   ```
3. (Optional) Train U-Net segmentation:
   ```bash
   python -m models.segmentation.train --data dataset/processed/train --epochs 15
   ```
4. Evaluate generalisation on PlantVillage test or real-world PlantDoc photos:
   ```bash
   python -m models.classification.evaluate --data dataset/processed/test --weights weights/classifier.pt
   ```

## Tests
```bash
pytest -q
```

## Honest Limits
- Severity thresholds (`0-5%`, `5-20%`, `>20%`) are illustrative and should be calibrated with expert annotations.
- Weather risk is a heuristic, not a validated epidemiological forecast.
- No pesticide names, dosages, or spray schedules are generated; always consult locally approved agricultural extension guidance.
