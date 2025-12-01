from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os
import numpy as np

# Путь к модели и порядку признаков
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
FEATURES_ORDER_PATH = os.path.join(BASE_DIR, "features_order.txt")

# Загружаем модель
model = joblib.load(MODEL_PATH)

# Читаем порядок признаков (для отчётности, но в коде используем вручную заданный порядок)
with open(FEATURES_ORDER_PATH, "r", encoding="utf-8") as f:
    FEATURE_COLS = [line.strip() for line in f if line.strip()]

app = FastAPI(
    title="DevOps Final Project: ML API",
    version="0.1.0",
    description="FastAPI-сервис с ML-моделью для итогового DevOps-проекта."
)

# ВНИМАНИЕ:
# В датасете breast_cancer первые 5 признаков:
# ['mean radius', 'mean texture', 'mean perimeter', 'mean area', 'mean smoothness']
# В Pydantic нельзя использовать пробелы, поэтому делаем поля с подчёркиваниями.

class Features(BaseModel):
    mean_radius: float
    mean_texture: float
    mean_perimeter: float
    mean_area: float
    mean_smoothness: float

def features_to_array(features: Features) -> np.ndarray:
    # Порядок строго соответствует порядку признаков при обучении модели
    values = [
        features.mean_radius,
        features.mean_texture,
        features.mean_perimeter,
        features.mean_area,
        features.mean_smoothness,
    ]
    return np.array([values])

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(features: Features):
    X = features_to_array(features)
    y_pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0].tolist()
    return {
        "prediction": int(y_pred),
        "proba": proba,
    }
