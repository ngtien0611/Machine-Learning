from __future__ import annotations

import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SOURCE = Path("data/dataset")
DESTINATION = Path("data/cleaned_dataset")
REPORT = Path("reports/cleaning_report.json")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_NAMES = {"cloudy": "Cloudy", "foggy": "Foggy", "rainy": "Rainy", "shine": "Shine", "sunrise": "Sunrise"}


def inspect(path: Path):
    """Verify an image and return a hash of its orientation-corrected RGB pixels."""
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        if width < 32 or height < 32:
            return None, (width, height), "too_small"
        digest = hashlib.sha256(f"{width}x{height}".encode() + image.tobytes()).hexdigest()
        return digest, (width, height), None


def main():
    if not SOURCE.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục dữ liệu: {SOURCE.resolve()}")
    if DESTINATION.exists():
        raise SystemExit(f"Thư mục {DESTINATION} đã tồn tại; không ghi đè dữ liệu sạch trước đó.")

    classes = [(folder, CLASS_NAMES[folder.name.lower()]) for folder in SOURCE.iterdir() if folder.is_dir() and folder.name.lower() in CLASS_NAMES]
    if len(classes) < 2:
        raise SystemExit("Không tìm đủ thư mục lớp Cloudy/Foggy/Rainy/Shine/Sunrise trong data/dataset.")

    valid, rejected = [], []
    signatures = defaultdict(list)
    original_counts = Counter()
    dimensions = defaultdict(list)
    all_paths = []
    for folder, class_name in classes:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                all_paths.append((path, class_name))
    print(f"Checking {len(all_paths)} images...")

    for index, (path, class_name) in enumerate(all_paths, 1):
        original_counts[class_name] += 1
        try:
            digest, size, reason = inspect(path)
            if reason:
                rejected.append({"path": str(path), "class": class_name, "reason": reason, "size": list(size)})
                continue
            item = {"path": path, "class": class_name, "digest": digest, "size": size}
            valid.append(item)
            signatures[digest].append(item)
            dimensions[class_name].append(size)
        except Exception as exc:
            rejected.append({"path": str(path), "class": class_name, "reason": "unreadable_or_corrupt", "detail": str(exc)})
        if index % 200 == 0 or index == len(all_paths):
            print(f"Checked {index}/{len(all_paths)}")

    keep, duplicates = [], []
    for group in signatures.values():
        if len(group) == 1:
            keep.append(group[0])
        elif len({item["class"] for item in group}) > 1:
            # Conflicting labels are ambiguous, so exclude every copy from training.
            duplicates.extend({"path": str(item["path"]), "class": item["class"], "reason": "same_image_in_multiple_classes"} for item in group)
        else:
            ordered = sorted(group, key=lambda item: str(item["path"]).lower())
            keep.append(ordered[0])
            duplicates.extend({"path": str(item["path"]), "class": item["class"], "reason": "duplicate_within_class"} for item in ordered[1:])

    kept_counts = Counter(item["class"] for item in keep)
    too_small = [name for _, name in classes if kept_counts[name] < 10]
    if too_small:
        raise SystemExit(f"Sau làm sạch, các lớp này có dưới 10 ảnh: {', '.join(too_small)}")

    DESTINATION.mkdir(parents=True)
    for item in keep:
        target = DESTINATION / item["class"] / item["path"].name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target = target.with_name(f"{item['path'].stem}_{item['digest'][:8]}{item['path'].suffix}")
        shutil.copy2(item["path"], target)

    result = {
        "source": str(SOURCE),
        "cleaned_copy": str(DESTINATION),
        "original_counts": dict(original_counts),
        "cleaned_counts": dict(kept_counts),
        "total_images_scanned": len(all_paths),
        "total_kept": len(keep),
        "corrupt_or_too_small": rejected,
        "duplicates_removed": duplicates,
        "notes": [
            "Original dataset was not modified.",
            "alien_test and test.csv were preserved in the source folder and excluded from training classes.",
            "Exact duplicates were detected by matching orientation-corrected decoded RGB pixels and dimensions.",
            "Semantic label errors and near-duplicate photos need visual review and are not automatically relabeled.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nOriginal image counts:", dict(original_counts))
    print("Cleaned image counts:", dict(kept_counts))
    print(f"Corrupt/small excluded: {len(rejected)} | duplicate copies excluded: {len(duplicates)}")
    print(f"Cleaned copy: {DESTINATION.resolve()}")
    print(f"Report: {REPORT.resolve()}")


if __name__ == "__main__":
    main()
