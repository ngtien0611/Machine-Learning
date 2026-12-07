"""Huấn luyện, so sánh và lưu mô hình phân loại thời tiết bằng HOG + scikit-learn.

Chạy nhanh: python train.py
Tùy chỉnh: python train.py --image-width 160 --image-height 160 --random-state 123
           python train.py --svm-c 5 --knn-neighbors 7 --tree-depth 18
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "outputs" / ".mplconfig"))

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import CLASS_METADATA
from src.features import HOGConfig, extract_hog_features

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Đọc cấu hình huấn luyện từ dòng lệnh."""
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình phân loại thời tiết với HOG.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR / "raw")
    parser.add_argument("--image-width", type=int, default=128)
    parser.add_argument("--image-height", type=int, default=128)
    parser.add_argument("--orientations", type=int, default=9)
    parser.add_argument("--pixels-per-cell", type=int, nargs=2, default=(8, 8), metavar=("Y", "X"))
    parser.add_argument("--cells-per-block", type=int, nargs=2, default=(2, 2), metavar=("Y", "X"))
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--svm-c", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--svm-kernel", choices=("rbf", "linear"), default="rbf")
    parser.add_argument("--knn-neighbors", type=int, default=5)
    parser.add_argument("--knn-weights", choices=("uniform", "distance"), default="distance")
    parser.add_argument("--tree-depth", type=int, default=None, help="Độ sâu cây; bỏ trống để không giới hạn.")
    parser.add_argument("--tree-min-samples-leaf", type=int, default=2)
    return parser.parse_args()


def read_bgr(path: Path) -> np.ndarray | None:
    """Đọc ảnh bằng OpenCV, hỗ trợ tên/đường dẫn Unicode trên Windows."""
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def find_class_root(data_dir: Path) -> Path:
    """Tìm thư mục có các thư mục lớp, hỗ trợ cả data/raw/dataset/..."""
    expected = {name.lower() for name in CLASS_METADATA}
    candidates = [data_dir, *[p for p in data_dir.rglob("*") if p.is_dir()]]
    for candidate in candidates:
        try:
            subdirs = {p.name.lower() for p in candidate.iterdir() if p.is_dir()}
        except OSError:
            continue
        if len(expected.intersection(subdirs)) >= 2:
            return candidate
    raise FileNotFoundError(
        f"Không tìm thấy thư mục lớp trong {data_dir}. Hãy đặt ảnh vào data/raw/<ten_lop>/ "
        "hoặc data/raw/dataset/<ten_lop>/."
    )


def collect_images(data_dir: Path) -> pd.DataFrame:
    """Lập danh sách ảnh hợp lệ, không lấy alien_test làm dữ liệu huấn luyện."""
    class_root = find_class_root(data_dir)
    rows: list[dict] = []
    for class_dir in sorted(class_root.iterdir()):
        label = class_dir.name.lower()
        if not class_dir.is_dir() or label not in CLASS_METADATA:
            continue
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = read_bgr(image_path)
            if image is not None and image.size:
                rows.append({"path": image_path, "label": label,
                             "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                             "file": image_path.relative_to(class_root).as_posix()})
            else:
                print(f"Bỏ qua ảnh không đọc được: {image_path}")
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"Không tìm thấy ảnh hợp lệ trong {class_root}.")
    counts = frame["label"].value_counts()
    if counts.min() < 2:
        raise ValueError("Mỗi lớp cần ít nhất 2 ảnh để chia train/test theo nhãn.")
    return frame


def build_feature_matrix(frame: pd.DataFrame, config: HOGConfig) -> np.ndarray:
    """Tiền xử lý và trích xuất HOG cho mọi ảnh trong danh sách."""
    vectors = []
    total = len(frame)
    started = time.perf_counter()
    for index, path in enumerate(frame["path"], start=1):
        image = read_bgr(path)
        if image is None:
            raise RuntimeError(f"Ảnh không đọc được sau khi lập danh sách: {path}")
        vectors.append(extract_hog_features(image, config))
        if index % 100 == 0 or index == total:
            print(f"  Đã trích xuất HOG: {index}/{total}")
    print(f"Trích xuất hoàn tất trong {time.perf_counter() - started:.1f} giây.")
    return np.vstack(vectors).astype(np.float32)


def atomic_joblib_dump(value, destination: Path) -> None:
    """Ghi artifact vào file tạm cạnh đích rồi thay thế nguyên tử."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        descriptor, temp_name = tempfile.mkstemp(dir=destination.parent, suffix=".joblib")
        os.close(descriptor)
        temp_path = Path(temp_name)
        joblib.dump(value, temp_path, compress=3)
        # Windows Defender/indexer đôi lúc giữ file mới ghi trong chốc lát.
        for attempt in range(8):
            try:
                os.replace(temp_path, destination)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.25 * (attempt + 1))
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except PermissionError:
                pass


def save_confusion_matrices(y_test, predictions: dict, class_names: list[str]) -> Path:
    """Vẽ confusion matrix của ba thuật toán để kiểm tra trong outputs/."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for axis, (name, y_pred) in zip(axes, predictions.items()):
        matrix = confusion_matrix(y_test, y_pred, labels=class_names)
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=class_names, yticklabels=class_names, ax=axis,
        )
        axis.set_title(name)
        axis.set_xlabel("Dự đoán")
        axis.set_ylabel("Thực tế")
        axis.tick_params(axis="x", rotation=35)
        axis.tick_params(axis="y", rotation=0)
    fig.suptitle("Confusion Matrix — Weather Classification", fontsize=14)
    output_path = OUTPUTS_DIR / "confusion_matrices.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    if min(args.test_size, args.val_size) <= 0 or args.test_size + args.val_size >= 1:
        raise ValueError("Tỉ lệ validation và test phải dương, với tổng nhỏ hơn 1.")
    if args.knn_neighbors < 1 or min(args.svm_c) <= 0:
        raise ValueError("KNN neighbors và SVM C phải lớn hơn 0.")

    config = HOGConfig(
        image_width=args.image_width,
        image_height=args.image_height,
        orientations=args.orientations,
        pixels_per_cell=tuple(args.pixels_per_cell),
        cells_per_block=tuple(args.cells_per_block),
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = collect_images(args.data_dir)
    dataset = raw.drop_duplicates("sha256").reset_index(drop=True)
    class_names = sorted(dataset["label"].unique())
    if set(class_names) != set(CLASS_METADATA):
        raise ValueError("Cần có đủ năm lớp thời tiết.")
    if raw.groupby("sha256")["label"].nunique().max() > 1:
        raise ValueError("Ảnh trùng có nhãn mâu thuẫn. Kiểm tra nhãn trước khi chia tập.")
    train_df, holdout = train_test_split(
        dataset, test_size=args.test_size + args.val_size,
        random_state=args.random_state, stratify=dataset["label"],
    )
    val_df, test_df = train_test_split(
        holdout, test_size=args.test_size / (args.test_size + args.val_size),
        random_state=args.random_state, stratify=holdout["label"],
    )
    manifest = pd.concat([df.assign(split=split) for df, split in
                          [(train_df, "train"), (val_df, "val"), (test_df, "test")]])
    manifest[["file", "label", "sha256", "split"]].sort_values("file").to_csv(
        OUTPUTS_DIR / "experiment_split.csv", index=False
    )
    features = build_feature_matrix(dataset, config)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_df.index])
    y_train = train_df["label"].to_numpy()
    x_val = scaler.transform(features[val_df.index])
    validation = []
    for c in sorted(set(args.svm_c)):
        candidate = SVC(C=c, kernel=args.svm_kernel)
        candidate.fit(x_train, y_train)
        pred = candidate.predict(x_val)
        validation.append({"C": c, "accuracy": accuracy_score(val_df["label"], pred),
                           "f1_macro": f1_score(val_df["label"], pred, average="macro")})
    selected_c = max(validation, key=lambda row: (row["f1_macro"], -row["C"]))["C"]
    pd.DataFrame(validation).to_csv(OUTPUTS_DIR / "svm_validation.csv", index=False)
    # Giữ nguyên tập train để đối chiếu tác dụng của tham số và tách hẳn validation.
    x_test = scaler.transform(features[test_df.index])
    y_test = test_df["label"].to_numpy()
    model_configs = {
        "SVM": SVC(C=selected_c, kernel=args.svm_kernel, probability=True, random_state=args.random_state),
        "KNN": KNeighborsClassifier(n_neighbors=min(args.knn_neighbors, len(y_train)), weights=args.knn_weights),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=args.tree_depth,
            min_samples_leaf=args.tree_min_samples_leaf,
            random_state=args.random_state,
        ),
    }
    model_files = {"SVM": "svm_model.joblib", "KNN": "knn_model.joblib", "Decision Tree": "dt_model.joblib"}
    fitted_models = {}
    predictions = {}
    rows = []

    for name, model in model_configs.items():
        print(f"\nHuấn luyện {name}...")
        start = time.perf_counter()
        model.fit(x_train, y_train)
        training_seconds = time.perf_counter() - start
        start = time.perf_counter()
        y_pred = model.predict(x_test)
        predict_seconds = time.perf_counter() - start
        predictions[name] = y_pred
        fitted_models[name] = model
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=class_names, average="macro", zero_division=0
        )
        rows.append({
            "model": name,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "training_seconds": training_seconds,
            "prediction_seconds_total": predict_seconds,
            "prediction_ms_per_image": predict_seconds * 1000 / len(y_test),
        })
        print(classification_report(y_test, y_pred, labels=class_names, zero_division=0))
        print(
            f"{name}: Accuracy={rows[-1]['accuracy']:.4f} | Macro F1={f1:.4f} | "
            f"Train={training_seconds:.2f}s | Predict={rows[-1]['prediction_ms_per_image']:.2f}ms/ảnh"
        )
        atomic_joblib_dump(model, MODELS_DIR / model_files[name])

    # Đối chứng ngoại tuyến với quy tắc của web cũ, dùng chính ba mô hình vừa fit.
    scores = []
    labels = []
    for model in fitted_models.values():
        probabilities = model.predict_proba(x_test)
        scores.append(probabilities.max(axis=1))
        labels.append(model.classes_[probabilities.argmax(axis=1)])
    winner = np.argmax(scores, axis=0)
    previous_rule = np.asarray(labels)[winner, np.arange(len(y_test))]
    audit = test_df[["file", "label"]].copy()
    for name, prediction in predictions.items():
        audit[name] = prediction
    audit["previous_rule"] = previous_rule
    audit["previous_rule_model"] = np.array(list(fitted_models))[winner]
    audit.to_csv(OUTPUTS_DIR / "test_predictions.csv", index=False)
    result_frame = pd.DataFrame(rows)
    best_name = "SVM"
    best_model = fitted_models[best_name]
    trained_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    info = {
        "model_name": best_name,
        "trained_at": trained_at,
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "selection_metric": "Macro F1 trên validation (tham số C)",
        "val_samples": len(val_df),
        "duplicates_removed": len(raw) - len(dataset),
        "class_names": class_names,
        "image_size": [config.image_width, config.image_height],
        "hog_config": config.to_dict(),
        "feature_count": int(x_train.shape[1]),
        "random_state": args.random_state,
        "test_size": args.test_size,
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "model_parameters": {
            "SVM": {"C": selected_c, "kernel": args.svm_kernel, "probability": True},
            "KNN": {"n_neighbors": min(args.knn_neighbors, len(y_train)), "weights": args.knn_weights},
            "Decision Tree": {"max_depth": args.tree_depth, "min_samples_leaf": args.tree_min_samples_leaf},
        },
        "results": rows,
    }

    # Best model và các phụ trợ được thay thế bằng file tạm + rename để tránh file dở dang.
    atomic_joblib_dump(best_model, MODELS_DIR / "best_model.joblib")
    atomic_joblib_dump(scaler, MODELS_DIR / "scaler.joblib")
    atomic_joblib_dump(class_names, MODELS_DIR / "class_names.joblib")
    atomic_joblib_dump(info, MODELS_DIR / "model_info.joblib")
    # Bundle duy nhất được app đọc, publish cuối để tránh trộn model với scaler khác phiên bản.
    atomic_joblib_dump(
        {
            "model": best_model,
            "scaler": scaler,
            "class_names": class_names,
            "model_info": info,
        },
        MODELS_DIR / "inference_bundle.joblib",
    )
    result_frame.to_csv(OUTPUTS_DIR / "model_metrics.csv", index=False, encoding="utf-8-sig")
    (OUTPUTS_DIR / "classification_reports.txt").write_text(
        "\n\n".join(
            f"===== {name} =====\n" + classification_report(y_test, pred, labels=class_names, zero_division=0)
            for name, pred in predictions.items()
        ),
        encoding="utf-8",
    )
    matrix_path = save_confusion_matrices(y_test, predictions, class_names)

    print("\nTổng hợp đánh giá (cùng một tập test):")
    print(result_frame.to_string(index=False, formatters={
        "accuracy": "{:.4f}".format,
        "precision_macro": "{:.4f}".format,
        "recall_macro": "{:.4f}".format,
        "f1_macro": "{:.4f}".format,
        "training_seconds": "{:.2f}".format,
        "prediction_ms_per_image": "{:.2f}".format,
    }))
    print(f"\nMô hình triển khai: {best_name} ({info['version']})")
    print(f"Artifact: {MODELS_DIR}")
    print(f"Báo cáo: {OUTPUTS_DIR} | Confusion matrix: {matrix_path}")


if __name__ == "__main__":
    main()
