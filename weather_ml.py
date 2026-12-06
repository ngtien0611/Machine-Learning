"""Load the trained weather model and prepare one location forecast for inference."""

from __future__ import annotations

import json
from datetime import date
from math import cos, pi, sin
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "weather_high_model.joblib"
METRICS_PATH = ROOT / "reports" / "weather_model_metrics.json"
NUMERIC_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max",
    "latitude",
    "longitude",
    "day_sin",
    "day_cos",
]
FEATURE_COLUMNS = [*NUMERIC_FEATURES, "weather_code"]


def load_weather_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Chưa có model tại {MODEL_PATH}. Hãy chạy `python train_weather_model.py`."
        )
    return joblib.load(MODEL_PATH)


def load_model_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def make_feature_frame(
    daily: dict,
    day_index: int,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    forecast_day = date.fromisoformat(daily["time"][day_index])
    angle = 2 * pi * forecast_day.timetuple().tm_yday / 365.25
    row = {
        "temperature_2m_max": float(daily["temperature_2m_max"][day_index]),
        "temperature_2m_min": float(daily["temperature_2m_min"][day_index]),
        "precipitation_sum": float(daily["precipitation_sum"][day_index]),
        "weather_code": str(int(daily["weather_code"][day_index])),
        "wind_speed_10m_max": float(daily["wind_speed_10m_max"][day_index]),
        "latitude": float(latitude),
        "longitude": float(longitude),
        "day_sin": sin(angle),
        "day_cos": cos(angle),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_next_day_high(model, daily: dict, latitude: float, longitude: float) -> float:
    features = make_feature_frame(daily, 0, latitude, longitude)
    return float(model.predict(features)[0])
