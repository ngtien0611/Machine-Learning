"""Xây dựng và huấn luyện các kiến trúc CNN (Custom CNN & Transfer Learning MobileNetV2)."""

from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import BATCH_SIZE, IMAGE_SIZE, RANDOM_SEED, ROOT_DIR
from src.dataset import read_bgr_image


def load_rgb_image_array(image_path: str, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Đọc ảnh thành tensor RGB float32 trong khoảng [0, 255] với kích thước chuẩn."""
    bgr = read_bgr_image(image_path)
    if bgr is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, image_size, interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def load_image_tensor_batch(filepaths: list[str], image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """Nạp toàn bộ danh sách ảnh thành mảng 4D (N, H, W, 3) float32 [0, 255]."""
    images = [load_rgb_image_array(str(ROOT_DIR / p), image_size=image_size) for p in filepaths]
    return np.stack(images, axis=0)


def make_tf_dataset(
    x_images: np.ndarray,
    y_labels: np.ndarray,
    training: bool = False,
    batch_size: int = BATCH_SIZE,
) -> tf.data.Dataset:
    """Tạo tf.data.Dataset tối ưu cho bước huấn luyện hoặc đánh giá."""
    ds = tf.data.Dataset.from_tensor_slices((x_images, y_labels))
    if training:
        ds = ds.shuffle(buffer_size=len(x_images), seed=RANDOM_SEED, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_augmentation_block() -> keras.Sequential:
    """Tạo tầng Data Augmentation chỉ kích hoạt trong pha training của CNN."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=RANDOM_SEED),
            layers.RandomRotation(0.08, seed=RANDOM_SEED),
            layers.RandomZoom(0.10, seed=RANDOM_SEED),
            layers.RandomContrast(0.10, seed=RANDOM_SEED),
        ],
        name="weather_augmentation",
    )


def build_custom_cnn(num_classes: int, input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3)) -> keras.Model:
    """
    Kiến trúc Custom CNN xây dựng từ đầu để minh họa trực tiếp cơ chế trích xuất đặc trưng:
    4 khối Conv2D + BatchNormalization + MaxPooling2D -> GlobalAveragePooling2D -> Dropout -> Dense.
    """
    inputs = keras.Input(shape=input_shape, name="rgb_input")
    x = build_augmentation_block()(inputs)
    x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(x)

    for block_idx, filters in enumerate([32, 64, 128, 192], start=1):
        x = layers.Conv2D(filters, kernel_size=3, padding="same", use_bias=False, name=f"conv_{block_idx}a")(x)
        x = layers.BatchNormalization(name=f"bn_{block_idx}a")(x)
        x = layers.Activation("relu", name=f"relu_{block_idx}a")(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"pool_{block_idx}")(x)
        if block_idx >= 3:
            x = layers.Dropout(0.15, name=f"drop_conv_{block_idx}")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(128, activation="relu", name="fc_128")(x)
    x = layers.Dropout(0.35, name="drop_fc")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="weather_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="CustomWeatherCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenetv2_cnn(
    num_classes: int,
    input_shape: tuple[int, int, int] = (*IMAGE_SIZE, 3),
) -> tuple[keras.Model, keras.Model]:
    """
    Mô hình ưu tiên: CNN Transfer Learning dùng backbone MobileNetV2 (ImageNet weights).
    Trả về (full_model, base_model) để hỗ trợ huấn luyện 2 giai đoạn: Feature Extraction -> Fine-Tuning.
    """
    inputs = keras.Input(shape=input_shape, name="rgb_input")
    x = build_augmentation_block()(inputs)
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(x)

    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.30, name="head_dropout_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.20, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="weather_probs")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2WeatherCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def merge_histories(hist_a: dict, hist_b: dict) -> dict:
    """Ghép lịch sử 2 giai đoạn huấn luyện của Transfer Learning thành một chuỗi liên tục."""
    merged = {}
    for key in set(hist_a.keys()) | set(hist_b.keys()):
        merged[key] = list(hist_a.get(key, [])) + list(hist_b.get(key, []))
    return merged
