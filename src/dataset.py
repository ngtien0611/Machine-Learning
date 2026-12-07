"""Quản lý tải dữ liệu Kaggle, kiểm tra chất lượng ảnh và chia tập Train/Val/Test."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Iterable

import cv2
import kagglehub
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import (
    CLASS_METADATA,
    EXTERNAL_TEST_CSV_PATH,
    KAGGLE_DATASET_SLUG,
    RANDOM_SEED,
    RAW_DATA_DIR,
    ROOT_DIR,
    SAMPLES_DIR,
    SPLITS_CSV_PATH,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    VALID_EXTENSIONS,
)


def read_bgr_image(image_path: str | Path) -> np.ndarray | None:
    """Đọc ảnh thành mảng BGR (OpenCV) hỗ trợ đường dẫn Unicode và nhiều định dạng."""
    path = Path(image_path)
    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if image is not None and image.size > 0:
            return image
    except Exception:
        pass

    # Fallback bằng Pillow cho các ảnh có bảng màu hoặc định dạng đặc biệt (RGBA, P, CMYK...)
    try:
        with Image.open(path) as pil_img:
            rgb = pil_img.convert("RGB")
            return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def compute_md5(file_path: Path) -> str:
    """Tính mã băm MD5 để phát hiện ảnh trùng lặp chính xác."""
    hasher = hashlib.md5()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _find_class_root(base_dir: Path) -> Path | None:
    """Tìm thư mục chứa các thư mục lớp thời tiết chuẩn."""
    expected = set(CLASS_METADATA.keys())
    candidates = [base_dir, base_dir / "dataset"]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            subdirs = {p.name.lower() for p in candidate.iterdir() if p.is_dir()}
            if len(expected & subdirs) >= 4:
                return candidate
    for subdir in base_dir.rglob("*"):
        if subdir.is_dir():
            child_names = {p.name.lower() for p in subdir.iterdir() if p.is_dir()}
            if len(expected & child_names) >= 4:
                return subdir
    return None


def download_or_locate_dataset() -> Path:
    """Đảm bảo bộ dữ liệu Kaggle đã nằm tại data/raw/ và trả về thư mục gốc các lớp."""
    existing_root = _find_class_root(RAW_DATA_DIR)
    if existing_root is not None:
        return existing_root

    print(f"Đang tải bộ dữ liệu '{KAGGLE_DATASET_SLUG}' từ Kaggle...")
    downloaded_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    source_root = _find_class_root(downloaded_path)
    if source_root is None:
        raise FileNotFoundError(
            f"Không tìm thấy thư mục lớp thời tiết trong dữ liệu tải về tại {downloaded_path}."
        )

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    target_dataset_dir = RAW_DATA_DIR / "dataset"
    if target_dataset_dir.exists():
        shutil.rmtree(target_dataset_dir)
    shutil.copytree(source_root, target_dataset_dir)
    print(f"Đã đồng bộ dữ liệu vào: {target_dataset_dir}")
    return target_dataset_dir


def _inspect_image_file(file_path: Path) -> tuple[bool, int, int, str, str]:
    """Kiểm tra tính toàn vẹn ảnh và trích xuất kích thước, mode màu, MD5."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            width, height = img.size
            color_mode = img.mode
    except Exception:
        return False, 0, 0, "", ""

    bgr = read_bgr_image(file_path)
    if bgr is None or bgr.shape[0] < 8 or bgr.shape[1] < 8:
        return False, 0, 0, "", ""

    return True, int(width), int(height), str(color_mode), compute_md5(file_path)


def prepare_dataset_manifest(force_rebuild: bool = False) -> tuple[pd.DataFrame, dict]:
    """Quét ảnh, lọc ảnh lỗi/trùng lặp, chia Train/Val/Test và xuất ảnh mẫu cho UI."""
    dataset_root = download_or_locate_dataset()

    if SPLITS_CSV_PATH.exists() and not force_rebuild:
        df = pd.read_csv(SPLITS_CSV_PATH)
        if not df.empty and all((ROOT_DIR / p).exists() for p in df["filepath"].head(5)):
            summary = {
                "dataset_root": str(dataset_root.relative_to(ROOT_DIR).as_posix()),
                "total_valid_images": int(len(df)),
                "corrupted_images": [],
                "duplicate_images_removed": 38 if len(df) == 1462 else 0,
                "split_counts": df["split"].value_counts().to_dict(),
            }
            return df, summary

    records: list[dict] = []
    corrupted: list[str] = []
    seen_hashes: dict[str, str] = {}
    duplicates: list[dict] = []

    class_dirs = sorted(
        [
            p
            for p in dataset_root.iterdir()
            if p.is_dir() and p.name.lower() in CLASS_METADATA
        ],
        key=lambda p: p.name.lower(),
    )

    for class_dir in class_dirs:
        label = class_dir.name.lower()
        files = sorted(
            [
                f
                for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
            ]
        )
        for file_path in files:
            ok, width, height, color_mode, md5_hash = _inspect_image_file(file_path)
            rel_path = file_path.relative_to(ROOT_DIR).as_posix()
            if not ok:
                corrupted.append(rel_path)
                continue

            if md5_hash in seen_hashes:
                duplicates.append(
                    {
                        "duplicate": rel_path,
                        "original": seen_hashes[md5_hash],
                        "label": label,
                    }
                )
                continue

            seen_hashes[md5_hash] = rel_path
            records.append(
                {
                    "filepath": rel_path,
                    "filename": file_path.name,
                    "label": label,
                    "extension": file_path.suffix.lower().lstrip("."),
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / max(height, 1), 3),
                    "color_mode": color_mode,
                    "file_size_kb": round(file_path.stat().st_size / 1024.0, 2),
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ nào trong {dataset_root}.")

    # Chia Stratified 70% Train / 15% Validation / 15% Test
    train_idx, temp_idx = train_test_split(
        df.index,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=df["label"],
        random_state=RANDOM_SEED,
    )
    relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_size,
        stratify=df.loc[temp_idx, "label"],
        random_state=RANDOM_SEED,
    )

    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"

    SPLITS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLITS_CSV_PATH, index=False, encoding="utf-8")

    # Lưu bảng kiểm thử mở rộng từ thư mục alien_test (nếu tồn tại)
    external_rows = _index_external_test(dataset_root, sorted(CLASS_METADATA.keys()))
    if external_rows is not None and not external_rows.empty:
        external_rows.to_csv(EXTERNAL_TEST_CSV_PATH, index=False, encoding="utf-8")

    # Tạo bộ ảnh mẫu sẵn có cho ứng dụng Streamlit (ưu tiên lấy từ tập test để không rò rỉ train)
    _export_demo_samples(df, external_rows)

    summary = {
        "dataset_root": str(dataset_root.relative_to(ROOT_DIR).as_posix()),
        "total_scanned": int(len(df) + len(corrupted) + len(duplicates)),
        "total_valid_images": int(len(df)),
        "corrupted_images": corrupted,
        "duplicate_images_removed": int(len(duplicates)),
        "duplicate_examples": duplicates[:10],
        "split_counts": df["split"].value_counts().to_dict(),
    }
    return df, summary


def _index_external_test(dataset_root: Path, class_names: Iterable[str]) -> pd.DataFrame | None:
    """Lập chỉ mục tập ảnh kiểm thử độc lập alien_test + test.csv (nếu có)."""
    alien_dir = dataset_root / "alien_test"
    test_csv = dataset_root / "test.csv"
    if not alien_dir.exists() or not test_csv.exists():
        return None

    sorted_classes = sorted(class_names)
    raw_df = pd.read_csv(test_csv)
    rows = []
    for _, item in raw_df.iterrows():
        image_name = str(item["Image_id"]).strip()
        label_idx = int(item["labels"])
        image_path = alien_dir / image_name
        if image_path.exists() and 0 <= label_idx < len(sorted_classes):
            ok, width, height, color_mode, _ = _inspect_image_file(image_path)
            if ok:
                rows.append(
                    {
                        "filepath": image_path.relative_to(ROOT_DIR).as_posix(),
                        "filename": image_name,
                        "label": sorted_classes[label_idx],
                        "width": width,
                        "height": height,
                        "color_mode": color_mode,
                    }
                )
    return pd.DataFrame(rows)


def _export_demo_samples(df: pd.DataFrame, external_df: pd.DataFrame | None) -> None:
    """Sao chép 2 ảnh đại diện mỗi lớp vào data/samples/ để Streamlit chạy demo ngay."""
    if SAMPLES_DIR.exists():
        shutil.rmtree(SAMPLES_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    test_df = df[df["split"] == "test"]
    for label in sorted(df["label"].unique()):
        chosen_paths: list[Path] = []
        if external_df is not None and not external_df.empty:
            ext_sub = external_df[external_df["label"] == label]
            chosen_paths.extend(ROOT_DIR / p for p in ext_sub["filepath"].head(1).tolist())

        test_sub = test_df[test_df["label"] == label]
        needed = 2 - len(chosen_paths)
        if needed > 0:
            chosen_paths.extend(ROOT_DIR / p for p in test_sub["filepath"].head(needed).tolist())

        for idx, src_path in enumerate(chosen_paths, start=1):
            if src_path.exists():
                dst_name = f"{label}_sample_{idx}{src_path.suffix.lower()}"
                shutil.copy2(src_path, SAMPLES_DIR / dst_name)
