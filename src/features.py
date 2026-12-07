"""Trích xuất đặc trưng ảnh bằng OpenCV + NumPy cho các mô hình SVM và KNN."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def _compute_hog_64x64(gray_img: np.ndarray) -> np.ndarray:
    """Tính vector đặc trưng HOG chuẩn hóa khối trên ảnh xám 64x64 (không phụ thuộc cv2.HOGDescriptor)."""
    resized = cv2.resize(gray_img, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    orientation = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0  # Unsigned [0, 180)

    # Chia thành lưới 8x8 ô (mỗi ô 8x8 pixel), 9 bin góc (mỗi bin 20 độ) -> (8, 8, 9)
    n_cells = 8
    cell_size = 8
    n_bins = 9
    bin_width = 180.0 / n_bins
    cell_hist = np.zeros((n_cells, n_cells, n_bins), dtype=np.float32)

    bin_idx = np.clip((orientation / bin_width).astype(np.int32), 0, n_bins - 1)
    for cy in range(n_cells):
        y0, y1 = cy * cell_size, (cy + 1) * cell_size
        for cx in range(n_cells):
            x0, x1 = cx * cell_size, (cx + 1) * cell_size
            mag_patch = magnitude[y0:y1, x0:x1].ravel()
            bin_patch = bin_idx[y0:y1, x0:x1].ravel()
            cell_hist[cy, cx] = np.bincount(bin_patch, weights=mag_patch, minlength=n_bins)

    # Chuẩn hóa khối 2x2 với bước trượt 2 ô (4x4 khối không chồng lấn -> 4*4*36 = 576, dùng bước 2 gọn nhẹ)
    blocks = []
    eps = 1e-6
    for by in range(0, n_cells, 2):
        for bx in range(0, n_cells, 2):
            block = cell_hist[by : by + 2, bx : bx + 2].ravel()
            norm = np.sqrt(np.sum(block**2) + eps)
            blocks.append(block / norm)
    return np.concatenate(blocks).astype(np.float32)  # 4 * 4 * 36 = 576 chiều


def extract_handcrafted_features(image_bgr: np.ndarray) -> np.ndarray:
    """
    Trích xuất vector đặc trưng đa miền cho một ảnh BGR:
    1. HSV Color Histogram 3D (8x4x4 = 128 chiều) - nắm bắt phân bố màu sắc bầu trời & ánh sáng.
    2. Color Moments BGR + HSV (mean, std mỗi kênh = 12 chiều) - độ sáng tổng thể và độ bão hòa.
    3. Edge & Blur Texture (Sobel mag/ori hist + Canny edge density + Laplacian var = 18 chiều)
       - phân biệt sương mù độ nét thấp với nắng/mây tương phản cao.
    4. Spatial 4x4 Color Grid (16 vùng x 6 kênh BGR/HSV = 96 chiều) - bố cục vùng trời/chân trời.
    5. HOG 64x64 (576 chiều) - cấu trúc hình khối đám mây và đường nét cảnh quan.
    Tổng cộng: 830 đặc trưng.
    """
    resized = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 1. HSV Histogram chuẩn hóa (8x4x4 = 128)
    hsv_hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256])
    hsv_hist = cv2.normalize(hsv_hist, hsv_hist).flatten().astype(np.float32)

    # 2. Color Moments trên BGR và HSV (12)
    bgr_norm = resized.astype(np.float32) / 255.0
    hsv_norm = hsv.astype(np.float32) / np.array([180.0, 255.0, 255.0], dtype=np.float32)
    moments = np.concatenate(
        [
            bgr_norm.mean(axis=(0, 1)),
            bgr_norm.std(axis=(0, 1)),
            hsv_norm.mean(axis=(0, 1)),
            hsv_norm.std(axis=(0, 1)),
        ]
    ).astype(np.float32)

    # 3. Gradient, Edge Density & Sharpness (18)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ori = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0

    mag_hist, _ = np.histogram(mag, bins=8, range=(0.0, 360.0))
    mag_hist = mag_hist.astype(np.float32) / (mag_hist.sum() + 1e-6)

    ori_hist, _ = np.histogram(ori, bins=8, range=(0.0, 180.0), weights=mag)
    ori_hist = ori_hist.astype(np.float32) / (ori_hist.sum() + 1e-6)

    edges = cv2.Canny(gray, 80, 160)
    edge_density = np.float32(np.mean(edges > 0))
    laplacian_var = np.float32(np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()))
    texture_feats = np.concatenate([mag_hist, ori_hist, [edge_density, laplacian_var]]).astype(np.float32)

    # 4. Spatial 4x4 Color Grid (96)
    grid_bgr = cv2.resize(bgr_norm, (4, 4), interpolation=cv2.INTER_AREA).flatten()
    grid_hsv = cv2.resize(hsv_norm, (4, 4), interpolation=cv2.INTER_AREA).flatten()
    spatial_feats = np.concatenate([grid_bgr, grid_hsv]).astype(np.float32)

    # 5. HOG 64x64 (576)
    hog_feats = _compute_hog_64x64(gray)

    return np.concatenate([hsv_hist, moments, texture_feats, spatial_feats, hog_feats]).astype(np.float32)


def extract_feature_matrix(image_paths: list[str], read_fn) -> np.ndarray:
    """Trích xuất ma trận đặc trưng cho danh sách đường dẫn ảnh."""
    features = []
    for path in image_paths:
        bgr = read_fn(path)
        if bgr is None:
            raise ValueError(f"Không thể đọc ảnh: {path}")
        features.append(extract_handcrafted_features(bgr))
    return np.vstack(features)


@dataclass
class ClassicalFeaturePipeline:
    """Bộ tiền xử lý đặc trưng gồm StandardScaler và PCA cho SVM & KNN."""

    scaler: StandardScaler
    pca: PCA
    raw_feature_dim: int
    pca_feature_dim: int
    explained_variance_ratio_sum: float

    @classmethod
    def fit_transform_train(cls, x_train_raw: np.ndarray, variance_threshold: float = 0.95, random_state: int = 42):
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_train_raw)

        pca = PCA(n_components=variance_threshold, random_state=random_state)
        x_pca = pca.fit_transform(x_scaled)

        pipeline = cls(
            scaler=scaler,
            pca=pca,
            raw_feature_dim=int(x_train_raw.shape[1]),
            pca_feature_dim=int(x_pca.shape[1]),
            explained_variance_ratio_sum=float(np.sum(pca.explained_variance_ratio_)),
        )
        return pipeline, x_pca

    def transform(self, x_raw: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(x_raw))
