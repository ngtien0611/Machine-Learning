from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from weather_model import CLASS_NAMES, IMAGE_SUFFIXES, extract_features


def collect_images(root: Path):
    classes = [name for name in CLASS_NAMES if (root / name).is_dir()]
    if len(classes) < 2:
        raise SystemExit(f"Cần ít nhất hai thư mục lớp trong {root}: {', '.join(CLASS_NAMES)}")
    records = []
    for class_id, name in enumerate(classes):
        paths = sorted(p for p in (root / name).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        records.extend((path, class_id) for path in paths)
    counts = Counter(label for _, label in records)
    too_small = [classes[i] for i in range(len(classes)) if counts[i] < 10]
    if too_small:
        raise SystemExit(f"Mỗi lớp cần ít nhất 10 ảnh để chia train/validation/test. Thiếu ở: {', '.join(too_small)}")
    return records, classes


def features_for(records):
    features, labels = [], []
    for index, (path, label) in enumerate(records, 1):
        try:
            with Image.open(path) as image:
                features.append(extract_features(image))
            labels.append(label)
        except Exception as exc:
            print(f"Skipping unreadable image {path}: {exc}")
        if index % 100 == 0 or index == len(records):
            print(f"Processed {index}/{len(records)} images")
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện SVM phân loại ảnh thời tiết")
    parser.add_argument("--data", type=Path, default=Path("data/cleaned_dataset"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/weather_svm.joblib"))
    parser.add_argument("--report", type=Path, default=Path("reports/evaluation.json"))
    args = parser.parse_args()

    records, classes = collect_images(args.data)
    counts_before = Counter(label for _, label in records)
    print("Image counts by class:", {classes[i]: counts_before[i] for i in range(len(classes))})
    x, numeric_y = features_for(records)
    y = np.asarray([classes[int(label)] for label in numeric_y])
    counts = Counter(y.tolist())
    if len(counts) != len(classes) or min(counts.values()) < 10:
        raise SystemExit("Sau khi bỏ ảnh lỗi, mỗi lớp cần còn ít nhất 10 ảnh.")

    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(indices, test_size=0.15, random_state=args.seed, stratify=y)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.1765, random_state=args.seed, stratify=y[train_val_idx])
    model = Pipeline([
        ("scale", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced", probability=True, random_state=args.seed)),
    ])

    start = time.perf_counter()
    model.fit(x[train_idx], y[train_idx])
    fit_seconds = time.perf_counter() - start
    val_pred = model.predict(x[val_idx])
    print(f"Validation accuracy: {accuracy_score(y[val_idx], val_pred):.3f}")

    y_true = y[test_idx]
    y_pred = model.predict(x[test_idx])
    probabilities = model.predict_proba(x[test_idx])
    report = classification_report(y_true, y_pred, labels=classes, target_names=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    # Save plots for the project's data visualization and model evaluation sections.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(classes, [counts_before[i] for i in range(len(classes))], color="#3685b5")
    ax.set(title="Weather image count by class", xlabel="Class", ylabel="Images")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(args.report.parent / "class_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)), xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="Actual", title="Test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2 if cm.size else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center", color="white" if cm[row, col] > threshold else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(args.report.parent / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    result = {
        "algorithm": "SVM (RBF)", "features": "HOG + HSV color histograms", "classes": classes,
        "class_counts": {classes[i]: counts_before[i] for i in range(len(classes))},
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "validation_accuracy": float(accuracy_score(y[val_idx], val_pred)),
        "test_samples": int(len(test_idx)), "seed": args.seed,
        "feature_count": int(x.shape[1]), "fit_seconds": round(fit_seconds, 2),
        "confusion_matrix": cm.tolist(), "classification_report": report,
        "split_sizes": {"train": int(len(train_idx)), "validation": int(len(val_idx)), "test": int(len(test_idx))},
    }
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTest accuracy: {result['accuracy']:.3f} | macro F1: {result['macro_f1']:.3f}")
    print(f"Saved model: {args.output.resolve()}\nSaved evaluation: {args.report.resolve()}")


if __name__ == "__main__":
    main()
