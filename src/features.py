"""Tiền xử lý ảnh và trích xuất HOG dùng chung cho train.py và app.py."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.feature import hog


@dataclass(frozen=True)
class HOGConfig:
    """Các tham số đầu vào ảnh và HOG; lưu cùng model để suy luận nhất quán."""

    image_width: int = 128
    image_height: int = 128
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (8, 8)
    cells_per_block: tuple[int, int] = (2, 2)
    block_norm: str = "L2-Hys"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict | None) -> "HOGConfig":
        values = values or {}
        for key in ("pixels_per_cell", "cells_per_block"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


def preprocess_bgr(image_bgr: np.ndarray, config: HOGConfig) -> tuple[np.ndarray, np.ndarray]:
    """Resize ảnh BGR và chuyển sang ảnh xám uint8 để HOG xử lý."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Ảnh đầu vào rỗng hoặc không đọc được.")
    resized = cv2.resize(
        image_bgr,
        (config.image_width, config.image_height),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    return resized, gray


def extract_hog_features(image_bgr: np.ndarray, config: HOGConfig) -> np.ndarray:
    """Trả về vector HOG float32 cho một ảnh BGR."""
    _, gray = preprocess_bgr(image_bgr, config)
    vector = hog(
        gray,
        orientations=config.orientations,
        pixels_per_cell=config.pixels_per_cell,
        cells_per_block=config.cells_per_block,
        block_norm=config.block_norm,
        visualize=False,
        feature_vector=True,
        channel_axis=None,
    )
    return np.asarray(vector, dtype=np.float32)


def extract_hog_visualization(image_bgr: np.ndarray, config: HOGConfig) -> tuple[np.ndarray, np.ndarray]:
    """Trả ảnh xám đã resize và bản đồ HOG tăng tương phản để hiển thị trong UI."""
    _, gray = preprocess_bgr(image_bgr, config)
    _, hog_image = hog(
        gray,
        orientations=config.orientations,
        pixels_per_cell=config.pixels_per_cell,
        cells_per_block=config.cells_per_block,
        block_norm=config.block_norm,
        visualize=True,
        feature_vector=True,
        channel_axis=None,
    )
    hog_image = np.asarray(hog_image, dtype=np.float32)
    low, high = float(hog_image.min()), float(hog_image.max())
    if high > low:
        hog_image = (hog_image - low) / (high - low)
    return gray, hog_image
