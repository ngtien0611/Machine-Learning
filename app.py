from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
from PIL import Image

from weather_model import load_model, predict_image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "weather_svm.joblib"
REPORT_PATH = ROOT / "reports" / "evaluation.json"
NAMES = {"Cloudy": "Nhiều mây", "Foggy": "Sương mù", "Rainy": "Mưa", "Shine": "Nắng", "Sunrise": "Bình minh / hoàng hôn", "Sunset": "Hoàng hôn"}

st.set_page_config(page_title="Nhận diện thời tiết", page_icon="🌦️", layout="centered")
st.markdown("""
<style>
.stApp { background: linear-gradient(145deg,#f4f8ff,#f8fbff 58%,#eaf5ff); }
[data-testid="stHeader"] { background: transparent; }
.hero { padding: 1.45rem 1.7rem; border-radius: 22px; color: white;
  background: linear-gradient(115deg,#163c73,#2679a8 58%,#55a8c8);
  box-shadow: 0 12px 30px #1d47721f; margin: .6rem 0 1.2rem; }
.hero h1 { color:white; margin:0 0 .35rem; font-size:2rem; }
.hero p { color:#e8f5ff; margin:0; }
div[data-testid="stMetric"] { background:white; padding:14px 18px; border-radius:16px; border:1px solid #dfebf6; }
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🌦️ Nhận diện thời tiết qua ảnh</h1><p>Tải một ảnh để model SVM phân loại điều kiện thời tiết.</p></div>', unsafe_allow_html=True)
st.write("Chọn một ảnh thời tiết. Ứng dụng tự chuẩn hóa ảnh, trích xuất đặc trưng HOG và màu sắc, rồi dùng model machine learning đã huấn luyện để dự đoán.")

if not MODEL_PATH.exists():
    st.warning("Chưa có model đã huấn luyện. Hãy đặt dữ liệu vào data/dataset theo hướng dẫn trong README.md, rồi chạy `python train.py`.")
else:
    uploaded = st.file_uploader("Chọn ảnh thời tiết", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if uploaded:
        try:
            image = Image.open(uploaded)
            label, probabilities = predict_image(load_model(MODEL_PATH), image)
            left, right = st.columns([1, 1.1])
            with left:
                st.image(image, caption="Ảnh bạn đã chọn", use_container_width=True)
            with right:
                st.markdown("#### Kết quả nhận diện")
                st.markdown(f"## {NAMES.get(label, label)}")
                st.metric("Độ tin cậy của model", f"{probabilities[label]:.1%}")
                st.progress(probabilities[label])
                st.caption("Model phân loại nội dung thời tiết nhìn thấy trong ảnh; đây không phải dự báo thời tiết tương lai.")
        except Exception as exc:
            st.error(f"Không xử lý được ảnh này: {exc}")

with st.expander("Thông tin model"):
    st.write("Thuật toán: Support Vector Machine (SVM) với kernel RBF.")
    st.write("Tiền xử lý và đặc trưng: đổi kích thước ảnh, HOG mô tả đường biên/texture, histogram HSV mô tả màu sắc, sau đó chuẩn hóa đặc trưng.")
    if REPORT_PATH.exists():
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        st.caption(f"Đánh giá test: accuracy {report['accuracy']:.1%} · macro F1 {report['macro_f1']:.3f}")
        st.caption(f"Đã đánh giá trên {report['test_samples']} ảnh test. Kết quả có thể khác với ảnh mới ngoài dataset.")
