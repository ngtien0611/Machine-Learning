"""Module suy luận dùng chung cho ứng dụng Streamlit (CNN, Custom CNN, SVM, KNN)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

from src.config import (
    CLASS_METADATA,
    CNN_CUSTOM_PATH,
    CNN_MOBILENET_PATH,
    FEATURE_PIPELINE_PATH,
    IMAGE_SIZE,
    KNN_MODEL_PATH,
    LABELS_PATH,
    REPORTS_DIR,
    SVM_MODEL_PATH,
)
from src.features import extract_handcrafted_features

MODEL_KEYS = [
    "CNN (MobileNetV2)",
    "Custom CNN",
    "SVM",
    "KNN",
]


def load_labels_metadata() -> dict:
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy tệp nhãn tại {LABELS_PATH}. Vui lòng chạy `python train.py` trước."
        )
    return json.loads(LABELS_PATH.read_text(encoding="utf-8"))


def load_all_artifacts() -> dict:
    """Nạp toàn bộ mô hình CNN, SVM, KNN và pipeline tiền xử lý vào bộ nhớ."""
    labels_meta = load_labels_metadata()
    required_paths = [
        CNN_MOBILENET_PATH,
        CNN_CUSTOM_PATH,
        SVM_MODEL_PATH,
        KNN_MODEL_PATH,
        FEATURE_PIPELINE_PATH,
    ]
    missing = [str(p) for p in required_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Thiếu tệp mô hình đã huấn luyện:\n" + "\n".join(missing) + "\nHãy chạy `python train.py`."
        )

    mobilenet_model = keras.models.load_model(CNN_MOBILENET_PATH)
    custom_model = keras.models.load_model(CNN_CUSTOM_PATH)

    mobilenet_fn = tf.function(lambda x: mobilenet_model(x, training=False), reduce_retracing=True)
    custom_fn = tf.function(lambda x: custom_model(x, training=False), reduce_retracing=True)

    # Làm nóng đồ thị suy luận một lần để dự đoán trên UI phản hồi nhanh
    dummy_tensor = tf.constant(np.zeros((1, *IMAGE_SIZE, 3), dtype=np.float32))
    _ = mobilenet_fn(dummy_tensor)
    _ = custom_fn(dummy_tensor)

    return {
        "labels": labels_meta["classes"],
        "labels_meta": labels_meta,
        "CNN (MobileNetV2)": mobilenet_fn,
        "Custom CNN": custom_fn,
        "SVM": joblib.load(SVM_MODEL_PATH),
        "KNN": joblib.load(KNN_MODEL_PATH),
        "feature_pipeline": joblib.load(FEATURE_PIPELINE_PATH),
    }


def load_reports_bundle() -> dict:
    """Đọc các tệp JSON kết quả EDA và Evaluation phục vụ hiển thị trong Streamlit."""
    eda_path = REPORTS_DIR / "eda_summary.json"
    eval_path = REPORTS_DIR / "evaluation_results.json"
    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    return {"eda": eda, "evaluation": evaluation}


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Chuyển ảnh Pillow sang mảng BGR chuẩn OpenCV."""
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _prepare_cnn_tensor(image_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.expand_dims(resized, axis=0)


def predict_single_model(artifacts: dict, model_key: str, pil_image: Image.Image) -> dict:
    """Dự đoán thời tiết trên 1 ảnh bằng một mô hình cụ thể, trả về nhãn, xác suất và thời gian."""
    class_names: list[str] = artifacts["labels"]
    image_bgr = pil_to_bgr(pil_image)

    start_time = time.perf_counter()
    if model_key in ("CNN (MobileNetV2)", "Custom CNN"):
        tensor = tf.constant(_prepare_cnn_tensor(image_bgr))
        probs = artifacts[model_key](tensor).numpy()[0]
    elif model_key in ("SVM", "KNN"):
        raw_feat = extract_handcrafted_features(image_bgr).reshape(1, -1)
        pca_feat = artifacts["feature_pipeline"].transform(raw_feat)
        probs = artifacts[model_key].predict_proba(pca_feat)[0]
    else:
        raise ValueError(f"Mô hình không hợp lệ: {model_key}")
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.maximum(probs.sum(), 1e-12)
    best_idx = int(np.argmax(probs))
    pred_label = class_names[best_idx]
    meta = CLASS_METADATA.get(pred_label, {"vi": pred_label, "en": pred_label, "description": ""})

    prob_rows = [
        {
            "label": cls_name,
            "label_vi": CLASS_METADATA.get(cls_name, {}).get("vi", cls_name),
            "probability": float(probs[i]),
        }
        for i, cls_name in enumerate(class_names)
    ]
    prob_rows.sort(key=lambda r: r["probability"], reverse=True)

    return {
        "model_name": model_key,
        "predicted_label": pred_label,
        "predicted_vi": meta["vi"],
        "predicted_en": meta["en"],
        "description": meta["description"],
        "confidence": float(probs[best_idx]),
        "inference_ms": round(elapsed_ms, 2),
        "probabilities": prob_rows,
    }


def predict_all_models(artifacts: dict, pil_image: Image.Image, model_keys: list[str] | None = None) -> list[dict]:
    """Chạy so sánh nhiều mô hình trên cùng một ảnh đầu vào."""
    keys = model_keys or MODEL_KEYS
    return [predict_single_model(artifacts, key, pil_image) for key in keys]


def list_sample_images(samples_dir: Path) -> list[Path]:
    """Liệt kê danh sách ảnh mẫu có sẵn trong thư mục data/samples."""
    if not samples_dir.exists():
        return []
    return sorted([p for p in samples_dir.iterdir() if p.is_file()])
