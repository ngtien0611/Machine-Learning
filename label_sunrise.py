from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "cleaned_dataset" / "Sunrise"
LABEL_FILE = ROOT / "reports" / "sunrise_labels.json"
OUTPUT = ROOT / "data" / "weather_labeled"
REPORT = ROOT / "reports" / "sunrise_split_report.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

st.set_page_config(page_title="Tách nhãn bình minh / hoàng hôn", page_icon="🌅", layout="centered")
st.title("Tách ảnh bình minh và hoàng hôn")
st.write("Bộ Kaggle đang gom cả hai vào thư mục `Sunrise`. Xem từng ảnh và chọn nhãn phù hợp. Nếu ảnh không thể xác định chỉ bằng hình ảnh, chọn **Không chắc** để bỏ ảnh đó khỏi lần huấn luyện.")
st.info("Một số ảnh mặt trời ở sát đường chân trời có thể không cho biết đó là bình minh hay hoàng hôn. Không cần đoán; dùng ‘Không chắc’ nếu chưa rõ.")

if not SOURCE.is_dir():
    st.error("Chưa có data/cleaned_dataset/Sunrise. Trước tiên hãy chạy `python clean_data.py`.")
    st.stop()

files = sorted(p for p in SOURCE.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
if not files:
    st.error("Không tìm thấy ảnh trong thư mục Sunrise của bản dữ liệu sạch.")
    st.stop()

LABELS = {"Sunrise": "Bình minh", "Sunset": "Hoàng hôn", "Unsure": "Không chắc"}


def read_labels():
    if not LABEL_FILE.exists():
        return {}
    try:
        return json.loads(LABEL_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def save_choice(value):
    labels = read_labels()
    index = st.session_state.image_index
    labels[files[index].name] = value
    LABEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    LABEL_FILE.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    st.session_state.image_index = min(index + 1, len(files) - 1)


def step(delta):
    st.session_state.image_index = max(0, min(st.session_state.image_index + delta, len(files) - 1))


labels = read_labels()
st.session_state.setdefault("image_index", 0)
current_index = st.slider("Ảnh", 0, len(files) - 1, key="image_index", format="%d")
current = files[current_index]
saved = labels.get(current.name)
counts = Counter(labels.get(path.name, "Unlabeled") for path in files)
st.progress(sum(counts.get(key, 0) for key in LABELS) / len(files), text=f"Đã xem {sum(counts.get(key, 0) for key in LABELS)}/{len(files)} ảnh")
st.caption(f"Bình minh: {counts['Sunrise']} · Hoàng hôn: {counts['Sunset']} · Không chắc: {counts['Unsure']}")
if saved:
    st.caption(f"Nhãn đã lưu: **{LABELS[saved]}**")
else:
    st.caption("Ảnh này chưa được gán nhãn.")
st.image(Image.open(current).convert("RGB"), caption=current.name, use_container_width=True)

cols = st.columns(3)
cols[0].button("🌄 Bình minh", use_container_width=True, on_click=save_choice, args=("Sunrise",))
cols[1].button("🌇 Hoàng hôn", use_container_width=True, on_click=save_choice, args=("Sunset",))
cols[2].button("? Không chắc", use_container_width=True, on_click=save_choice, args=("Unsure",))
nav = st.columns(2)
nav[0].button("← Ảnh trước", use_container_width=True, on_click=step, args=(-1,))
nav[1].button("Ảnh tiếp →", use_container_width=True, on_click=step, args=(1,))

st.divider()
all_reviewed = all(path.name in labels for path in files)
if not all_reviewed:
    st.caption("Khi xem xong các ảnh, nút tạo dữ liệu đã tách nhãn sẽ được bật. Tiến độ được lưu tự động; có thể đóng và mở lại công cụ.")
elif OUTPUT.exists():
    st.warning(f"{OUTPUT.relative_to(ROOT)} đã tồn tại; công cụ sẽ không ghi đè lên thư mục này.")
elif counts["Sunrise"] < 10 or counts["Sunset"] < 10:
    st.error("Mỗi lớp cần ít nhất 10 ảnh đã gán nhãn để huấn luyện. Hãy xem lại các lựa chọn.")
else:
    if st.button("Tạo bộ dữ liệu có hai nhãn", type="primary", use_container_width=True):
        OUTPUT.mkdir(parents=True)
        for class_name in ("Cloudy", "Foggy", "Rainy", "Shine"):
            source_class = ROOT / "data" / "cleaned_dataset" / class_name
            shutil.copytree(source_class, OUTPUT / class_name)
        for class_name in ("Sunrise", "Sunset"):
            (OUTPUT / class_name).mkdir()
        for path in files:
            label = labels[path.name]
            if label in {"Sunrise", "Sunset"}:
                shutil.copy2(path, OUTPUT / label / path.name)
        report = {
            "source_images": len(files),
            "counts": {"Sunrise": counts["Sunrise"], "Sunset": counts["Sunset"], "Unsure_excluded": counts["Unsure"]},
            "output_dataset": str(OUTPUT.relative_to(ROOT)),
            "label_file": str(LABEL_FILE.relative_to(ROOT)),
            "notes": "Original and cleaned source images were kept unchanged. Unsure images are excluded from training.",
        }
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        st.success(f"Đã tạo {OUTPUT.relative_to(ROOT)}. Huấn luyện bằng `python train.py --data data/weather_labeled`.")
