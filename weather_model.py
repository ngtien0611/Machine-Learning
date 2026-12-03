from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2hsv
from skimage.feature import hog

IMAGE_SIZE = 128
CLASS_NAMES = ["Cloudy", "Foggy", "Rainy", "Shine", "Sunrise", "Sunset"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def extract_features(image: Image.Image) -> np.ndarray:
    """Resize/standardize an image, then compute HOG and color-histogram features."""
    image = ImageOps.exif_transpose(image).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    hsv = rgb2hsv(rgb)
    color_features = np.concatenate(
        [np.histogram(hsv[:, :, channel], bins=16, range=(0, 1), density=True)[0] for channel in range(3)]
    )
    return np.concatenate([hog_features, color_features]).astype(np.float32)


def load_model(path: str | Path):
    return joblib.load(path)


def predict_image(model, image: Image.Image) -> tuple[str, dict[str, float]]:
    features = extract_features(image).reshape(1, -1)
    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    result = {str(label): float(probabilities[i]) for i, label in enumerate(classes)}
    return str(classes[int(np.argmax(probabilities))]), result
