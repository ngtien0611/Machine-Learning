"""Ứng dụng Streamlit minh họa Phân loại thời tiết từ hình ảnh (UI Xanh - Trắng hiện đại)."""

from __future__ import annotations

from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import CLASS_METADATA, MODEL_COLORS, REPORTS_DIR, SAMPLES_DIR
from src.predictor import (
    MODEL_KEYS,
    list_sample_images,
    load_all_artifacts,
    load_reports_bundle,
    predict_all_models,
    predict_single_model,
)

st.set_page_config(
    page_title="Phân loại thời tiết thông minh | Weather Vision ML",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# SVG Icons (tối giản, đồng nhất tông xanh dương)
# ---------------------------------------------------------------------------
ICON_CLOUD_SUN = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M12 2v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="M20 12h2"/><path d="m19.07 4.93-1.41 1.41"/>
  <path d="M15.947 12.65a4 4 0 0 0-5.925-4.128"/><path d="M13 22H7a5 5 0 1 1 4.9-6H13a3 3 0 0 1 0 6Z"/>
</svg>
"""

ICON_SPARK = """
<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1m0-12.8-2.1 2.1M7.7 16.3l-2.1 2.1"/>
</svg>
"""

# ---------------------------------------------------------------------------
# CSS Design System: Blue & White Theme (Contrast >= 4.5:1)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    :root {
      --blue-950: #0A2A4A;
      --blue-900: #0F4C81;
      --blue-800: #16609D;
      --blue-700: #1D75BA;
      --blue-600: #2B8CBE;
      --blue-200: #C6E0F5;
      --blue-100: #E4F2FD;
      --blue-50:  #F4F9FF;
      --surface:  #FFFFFF;
      --ink:      #122D46;
      --muted:    #4A657E;
      --line:     #D5E6F5;
      --shadow-sm: 0 4px 16px rgba(15, 76, 129, 0.06);
      --shadow-md: 0 12px 30px rgba(15, 76, 129, 0.11);
    }

    html, body, [class*="css"] {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      color: var(--ink);
    }

    h1, h2, h3, h4 {
      font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
      letter-spacing: -0.02em;
      color: var(--blue-950) !important;
    }

    code {
      background: #EAF4FD !important;
      color: #0F4C81 !important;
      padding: 0.14rem 0.4rem !important;
      border-radius: 6px !important;
      font-weight: 600;
      border: 1px solid #CEE4F7;
    }

    .stApp {
      background:
        radial-gradient(ellipse at 10% 0%, #FFFFFF 0%, transparent 45%),
        radial-gradient(ellipse at 92% 8%, #E1F1FF 0%, transparent 40%),
        linear-gradient(160deg, #F3F8FE 0%, #FFFFFF 55%, #ECF5FF 100%);
    }

    [data-testid="stHeader"] {
      background: rgba(255, 255, 255, 0.85);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid #E2EFF9;
    }

    /* Native bordered containers styled as Blue-White Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
      background: var(--surface);
      border: 1px solid var(--line) !important;
      border-radius: 18px !important;
      padding: 0.45rem 0.55rem !important;
      box-shadow: var(--shadow-sm);
    }

    /* Sidebar Xanh Navy */
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #0D3B66 0%, #092847 100%);
      border-right: 1px solid #1E4F7D;
    }

    [data-testid="stSidebar"] * {
      color: #E7F3FF;
    }

    [data-testid="stSidebar"] .stRadio > label {
      color: #B9D8F2 !important;
      font-size: 0.76rem !important;
      font-weight: 700 !important;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label {
      background: rgba(255, 255, 255, 0.06);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      padding: 0.58rem 0.78rem;
      margin-bottom: 0.35rem;
      transition: background 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
      background: rgba(255, 255, 255, 0.15);
      border-color: rgba(120, 200, 245, 0.5);
      transform: translateX(2px);
    }

    .sidebar-brand {
      display: flex;
      align-items: center;
      gap: 0.78rem;
      padding: 0.25rem 0 1.1rem;
      margin-bottom: 1.15rem;
      border-bottom: 1px solid rgba(255, 255, 255, 0.16);
    }

    .sidebar-brand-icon {
      display: grid;
      place-items: center;
      width: 42px;
      height: 42px;
      border-radius: 12px;
      background: linear-gradient(135deg, #2B8CBE 0%, #16609D 100%);
      color: #FFFFFF;
      box-shadow: 0 6px 16px rgba(0, 0, 0, 0.2);
      flex-shrink: 0;
    }

    .sidebar-brand-title {
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 1.03rem;
      font-weight: 800;
      color: #FFFFFF !important;
      line-height: 1.2;
      margin: 0;
    }

    .sidebar-brand-sub {
      font-size: 0.7rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #9CC9EC !important;
      margin: 0.18rem 0 0;
    }

    .sidebar-note {
      margin-top: 1.1rem;
      padding: 0.85rem 0.95rem;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.08);
      border: 1px solid rgba(255, 255, 255, 0.14);
      font-size: 0.8rem;
      line-height: 1.55;
      color: #DCEEFF !important;
    }

    /* Container chính */
    [data-testid="stAppViewContainer"] > .main .block-container {
      max-width: 1240px;
      padding: 1.5rem 2rem 3rem;
    }

    /* Hero Header */
    .hero-banner {
      padding: 1.5rem 1.8rem;
      border-radius: 20px;
      background: linear-gradient(115deg, #FFFFFF 0%, #F4FAFF 55%, #E3F2FD 100%);
      border: 1px solid var(--line);
      box-shadow: var(--shadow-sm);
      margin-bottom: 1.25rem;
    }

    .hero-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.42rem;
      padding: 0.3rem 0.72rem;
      border-radius: 999px;
      background: #E5F3FF;
      border: 1px solid #C2E0FA;
      color: var(--blue-900);
      font-size: 0.75rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
    }

    .hero-title {
      margin: 0.58rem 0 0.32rem;
      font-size: clamp(1.55rem, 2.5vw, 2.1rem);
      font-weight: 800;
      color: var(--blue-950);
      line-height: 1.18;
    }

    .hero-desc {
      margin: 0;
      color: var(--muted);
      font-size: 0.95rem;
      line-height: 1.6;
      max-width: 820px;
    }

    /* HTML Info Card */
    .bw-html-card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 1.25rem 1.35rem;
      box-shadow: var(--shadow-sm);
      height: 100%;
    }

    .bw-html-card h3 {
      margin: 0 0 0.7rem;
      font-size: 1.12rem;
      color: var(--blue-950);
    }

    /* KPI Grid */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.2rem;
    }

    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 1rem 1.15rem;
      box-shadow: var(--shadow-sm);
    }

    .kpi-label {
      color: var(--muted);
      font-size: 0.8rem;
      font-weight: 600;
    }

    .kpi-value {
      margin-top: 0.35rem;
      color: var(--blue-900);
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 1.5rem;
      font-weight: 800;
      line-height: 1.15;
    }

    .kpi-sub {
      margin-top: 0.25rem;
      color: #5A758E;
      font-size: 0.77rem;
    }

    /* Prediction Banner Card */
    .pred-hero {
      border-radius: 18px;
      padding: 1.35rem 1.45rem;
      color: #FFFFFF;
      background: linear-gradient(135deg, #0D3B66 0%, #1668B2 60%, #2B8CBE 100%);
      box-shadow: 0 14px 28px rgba(15, 76, 129, 0.20);
      margin-bottom: 1rem;
    }

    .pred-hero-eyebrow {
      font-size: 0.73rem;
      font-weight: 700;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: #C7E6FF;
    }

    .pred-hero-main {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 1rem;
      margin-top: 0.35rem;
      flex-wrap: wrap;
    }

    .pred-hero-label {
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 1.85rem;
      font-weight: 800;
      color: #FFFFFF;
    }

    .pred-hero-conf {
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 1.55rem;
      font-weight: 700;
      color: #E7F5FF;
    }

    .pred-hero-desc {
      margin-top: 0.45rem;
      color: #E5F3FF;
      font-size: 0.88rem;
      line-height: 1.5;
    }

    .pred-hero-meta {
      margin-top: 0.85rem;
      padding-top: 0.75rem;
      border-top: 1px solid rgba(255, 255, 255, 0.22);
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem 1.4rem;
      font-size: 0.81rem;
      color: #DCEEFF;
    }

    /* Probability Bar List */
    .prob-row { margin-bottom: 0.62rem; }
    .prob-header {
      display: flex;
      justify-content: space-between;
      font-size: 0.86rem;
      margin-bottom: 0.22rem;
    }
    .prob-name { font-weight: 600; color: var(--blue-950); }
    .prob-pct {
      font-weight: 700;
      color: var(--blue-900);
      font-variant-numeric: tabular-nums;
    }
    .prob-track {
      width: 100%;
      height: 10px;
      border-radius: 999px;
      background: #E8F3FC;
      overflow: hidden;
    }
    .prob-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #2B8CBE 0%, #0F4C81 100%);
    }
    .prob-fill-muted {
      height: 100%;
      border-radius: 999px;
      background: #9CC9E8;
    }

    /* Responsive Compare Grid (không bị cắt chữ trên màn hình vừa) */
    .compare-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 0.75rem;
      margin-bottom: 1rem;
    }

    .compare-card {
      background: #FFFFFF;
      border: 1px solid var(--line);
      border-top: 4px solid #0F4C81;
      border-radius: 16px;
      padding: 0.95rem 1rem;
      box-shadow: var(--shadow-sm);
    }

    .compare-model-tag {
      display: inline-block;
      padding: 0.22rem 0.58rem;
      border-radius: 999px;
      background: #EAF4FD;
      color: #0F4C81;
      font-size: 0.74rem;
      font-weight: 700;
    }

    .compare-pred {
      margin: 0.55rem 0 0.22rem;
      font-family: 'Plus Jakarta Sans', sans-serif;
      font-size: 1.2rem;
      font-weight: 800;
      color: #0A2A4A;
    }

    .compare-sub {
      color: var(--muted);
      font-size: 0.82rem;
      line-height: 1.45;
    }

    [data-testid="stFileUploader"] {
      background: #F8FBFF;
      border: 1.5px dashed #9AC4E8;
      border-radius: 14px;
      padding: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp các mô hình CNN, SVM, KNN...")
def get_artifacts() -> dict:
    return load_all_artifacts()


@st.cache_data(show_spinner=False)
def get_reports() -> dict:
    return load_reports_bundle()


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
          <div class="hero-pill">{ICON_SPARK}<span>{escape(badge)}</span></div>
          <h1 class="hero-title">{escape(title)}</h1>
          <p class="hero-desc">{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_bars(prob_rows: list[dict], top_label: str) -> None:
    html_parts = []
    for row in prob_rows:
        pct = row["probability"] * 100.0
        fill_cls = "prob-fill" if row["label"] == top_label else "prob-fill-muted"
        html_parts.append(
            f'<div class="prob-row">'
            f'<div class="prob-header">'
            f'<span class="prob-name">{escape(row["label_vi"])} ({escape(row["label"])})</span>'
            f'<span class="prob-pct">{pct:.2f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div class="{fill_cls}" style="width:{min(max(pct, 0.5), 100.0):.2f}%;"></div>'
            f'</div>'
            f'</div>'
        )
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_compare_prob_chart(results: list[dict], class_names: list[str]) -> None:
    """Biểu đồ cột nhóm xác suất của các mô hình trên cùng 1 ảnh."""
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FBFF")

    x = np.arange(len(class_names))
    n_models = len(results)
    width = 0.78 / max(n_models, 1)

    for idx, res in enumerate(results):
        prob_map = {p["label"]: p["probability"] * 100 for p in res["probabilities"]}
        vals = [prob_map.get(c, 0.0) for c in class_names]
        offset = (idx - (n_models - 1) / 2.0) * width
        color = MODEL_COLORS.get(res["model_name"], "#1B6CA8")
        ax.bar(x + offset, vals, width=width, label=res["model_name"], color=color, edgecolor="white")

    ax.set_xticks(x, [f"{CLASS_METADATA[c]['vi']}\n({c})" for c in class_names], fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Xác suất (%)", color="#0F4C81")
    ax.set_title("So sánh phân phối xác suất giữa các mô hình trên ảnh hiện tại", fontsize=11.5, fontweight="bold", color="#0A2A4A")
    ax.grid(axis="y", color="#DCEBF7", linestyle="--", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C5DDF0")
    ax.spines["bottom"].set_color("#C5DDF0")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#D5E6F5", ncol=min(n_models, 4), fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def format_sample_name(path: Path) -> str:
    prefix = path.stem.split("_")[0].lower()
    vi = CLASS_METADATA.get(prefix, {}).get("vi", prefix)
    return f"{vi} ({prefix}) — {path.name}"


def build_summary_dataframe(eval_bundle: dict) -> pd.DataFrame:
    rows = []
    for m in eval_bundle.get("models", []):
        rows.append(
            {
                "Mô hình": m["model_name"],
                "Accuracy (%)": round(m["accuracy"] * 100, 2),
                "Precision Macro (%)": round(m["precision_macro"] * 100, 2),
                "Recall Macro (%)": round(m["recall_macro"] * 100, 2),
                "F1 Macro (%)": round(m["f1_macro"] * 100, 2),
                "F1 Weighted (%)": round(m["f1_weighted"] * 100, 2),
                "Thời gian (ms/ảnh)": round(m["inference_ms_per_image"], 2),
                "External Test (%)": (
                    round(m["external_test_accuracy"] * 100, 2)
                    if m.get("external_test_accuracy") is not None
                    else None
                ),
            }
        )
    return pd.DataFrame(rows)


def page_predict(artifacts: dict, reports: dict) -> None:
    render_hero(
        "Supervised Learning · Computer Vision",
        "Dự đoán & Phân loại thời tiết từ hình ảnh",
        "Tải lên ảnh cảnh quan ngoài trời hoặc chọn ảnh mẫu để phân loại 5 trạng thái thời tiết "
        "(Nhiều mây, Sương mù, Mưa, Nắng đẹp, Bình minh/Hoàng hôn) và so sánh trực tiếp giữa CNN, SVM và KNN.",
    )

    samples = list_sample_images(SAMPLES_DIR)
    eval_bundle = reports.get("evaluation", {})
    summary_df = build_summary_dataframe(eval_bundle)

    col_left, col_right = st.columns([1.0, 1.3], gap="large")

    with col_left:
        with st.container(border=True):
            st.subheader("1. Nguồn ảnh đầu vào")
            source_mode = st.radio(
                "Chọn cách cung cấp ảnh",
                ["Tải ảnh từ máy (JPG / PNG)", "Chọn ảnh mẫu có sẵn"],
                horizontal=True,
            )

            selected_image: Image.Image | None = None
            source_caption = ""
            ground_truth_hint = None

            if source_mode == "Tải ảnh từ máy (JPG / PNG)":
                uploaded = st.file_uploader(
                    "Kéo thả hoặc chọn ảnh thời tiết",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                if uploaded is not None:
                    selected_image = Image.open(uploaded)
                    source_caption = f"Tệp tải lên: {uploaded.name} · {selected_image.width}×{selected_image.height}px"
            else:
                if not samples:
                    st.warning("Chưa có ảnh mẫu trong `data/samples/`. Vui lòng chạy `python train.py`.")
                else:
                    sample_map = {format_sample_name(p): p for p in samples}
                    chosen_name = st.selectbox("Thư viện ảnh mẫu (5 lớp thời tiết)", list(sample_map.keys()))
                    chosen_path = sample_map[chosen_name]
                    selected_image = Image.open(chosen_path)
                    prefix = chosen_path.stem.split("_")[0].lower()
                    if prefix in CLASS_METADATA:
                        ground_truth_hint = f"{CLASS_METADATA[prefix]['vi']} ({prefix})"
                    source_caption = f"Ảnh mẫu: {chosen_path.name} · {selected_image.width}×{selected_image.height}px"

            st.subheader("2. Chế độ suy luận")
            inference_mode = st.radio(
                "Chọn chế độ chạy mô hình",
                [
                    "So sánh cả 3 mô hình chính (CNN vs SVM vs KNN)",
                    "So sánh tất cả 4 mô hình (MobileNetV2, Custom CNN, SVM, KNN)",
                    "Chạy 1 mô hình riêng lẻ",
                ],
            )

            single_model_key = MODEL_KEYS[0]
            if inference_mode == "Chạy 1 mô hình riêng lẻ":
                single_model_key = st.selectbox("Chọn mô hình dự đoán", MODEL_KEYS)

            if selected_image is not None:
                st.image(selected_image, caption=source_caption, use_container_width=True)
                if ground_truth_hint:
                    st.info(f"Nhãn thực tế của ảnh mẫu: **{ground_truth_hint}**")

    with col_right:
        if selected_image is None:
            st.markdown(
                """
                <div class="bw-html-card" style="text-align:center; padding: 3rem 1.5rem;">
                  <div style="color:#1D75BA; margin-bottom:0.75rem;">
                    <svg width="46" height="46" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/></svg>
                  </div>
                  <h3>Chưa có ảnh nào được chọn</h3>
                  <p style="color:#4A657E; margin:0;">Hãy tải lên một bức ảnh thời tiết ở cột bên trái hoặc chuyển sang mục <b>Chọn ảnh mẫu có sẵn</b> để xem kết quả dự đoán ngay.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            if inference_mode == "Chạy 1 mô hình riêng lẻ":
                res = predict_single_model(artifacts, single_model_key, selected_image)
                st.markdown(
                    f"""
                    <div class="pred-hero">
                      <div class="pred-hero-eyebrow">Kết quả phân loại · {escape(res['model_name'])}</div>
                      <div class="pred-hero-main">
                        <div class="pred-hero-label">{escape(res['predicted_vi'])} ({escape(res['predicted_en'])})</div>
                        <div class="pred-hero-conf">{res['confidence']*100:.2f}%</div>
                      </div>
                      <div class="pred-hero-desc">{escape(res['description'])}</div>
                      <div class="pred-hero-meta">
                        <span>Thời gian suy luận: <b>{res['inference_ms']:.2f} ms</b></span>
                        <span>Kích thước chuẩn hóa CNN: <b>224 × 224 px</b></span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.container(border=True):
                    st.subheader("Phân phối xác suất theo từng lớp thời tiết")
                    render_probability_bars(res["probabilities"], res["predicted_label"])
            else:
                target_keys = (
                    ["CNN (MobileNetV2)", "SVM", "KNN"]
                    if inference_mode.startswith("So sánh cả 3")
                    else MODEL_KEYS
                )
                results = predict_all_models(artifacts, selected_image, model_keys=target_keys)
                primary = results[0]

                preds = [r["predicted_label"] for r in results]
                consensus_count = preds.count(primary["predicted_label"])
                st.markdown(
                    f"""
                    <div class="pred-hero">
                      <div class="pred-hero-eyebrow">Kết quả ưu tiên (CNN MobileNetV2) · Đồng thuận {consensus_count}/{len(results)} mô hình</div>
                      <div class="pred-hero-main">
                        <div class="pred-hero-label">{escape(primary['predicted_vi'])} ({escape(primary['predicted_en'])})</div>
                        <div class="pred-hero-conf">{primary['confidence']*100:.2f}%</div>
                      </div>
                      <div class="pred-hero-desc">{escape(primary['description'])}</div>
                      <div class="pred-hero-meta">
                        <span>Tổng thời gian chạy {len(results)} mô hình: <b>{sum(r['inference_ms'] for r in results):.2f} ms</b></span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                cards_html = ['<div class="compare-grid">']
                for res in results:
                    accent = MODEL_COLORS.get(res["model_name"], "#0F4C81")
                    cards_html.append(
                        f'<div class="compare-card" style="border-top-color:{accent};">'
                        f'<span class="compare-model-tag">{escape(res["model_name"])}</span>'
                        f'<div class="compare-pred">{escape(res["predicted_vi"])}</div>'
                        f'<div class="compare-sub">Nhãn: <b>{escape(res["predicted_label"])}</b></div>'
                        f'<div class="compare-sub">Độ tin cậy: <b>{res["confidence"]*100:.2f}%</b></div>'
                        f'<div class="compare-sub">Thời gian: <b>{res["inference_ms"]:.2f} ms</b></div>'
                        f'</div>'
                    )
                cards_html.append("</div>")
                st.markdown("".join(cards_html), unsafe_allow_html=True)

                with st.container(border=True):
                    render_compare_prob_chart(results, artifacts["labels"])

        if not summary_df.empty:
            with st.container(border=True):
                st.subheader("Bảng tóm tắt hiệu năng các mô hình trên tập Test")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)


def page_eda(reports: dict) -> None:
    render_hero(
        "Exploratory Data Analysis",
        "Phân tích & Trực quan hóa dữ liệu thời tiết",
        "Kiểm tra chất lượng ảnh, phát hiện ảnh lỗi/trùng lặp, phân bố 5 lớp thời tiết và chiến lược chia Stratified Train / Val / Test.",
    )
    eda = reports.get("eda", {})
    if not eda:
        st.warning("Chưa có báo cáo EDA. Hãy chạy `python train.py`.")
        return

    splits = eda.get("split_counts", {})
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Tổng số ảnh hợp lệ</div>
            <div class="kpi-value">{eda.get('total_valid_images', 0):,}</div>
            <div class="kpi-sub">Đã loại {eda.get('duplicate_images_removed', 0)} ảnh trùng & {len(eda.get('corrupted_images', []))} ảnh lỗi</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Số lớp thời tiết</div>
            <div class="kpi-value">{eda.get('num_classes', 0)} lớp</div>
            <div class="kpi-sub">Tỷ lệ mất cân bằng max/min: {eda.get('imbalance_ratio_max_min', '-')}x</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Phân chia Train / Val / Test</div>
            <div class="kpi-value">{splits.get('train', 0)} / {splits.get('val', 0)} / {splits.get('test', 0)}</div>
            <div class="kpi-sub">Stratified 70% - 15% - 15%</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Độ phân giải trung bình</div>
            <div class="kpi-value">{int(eda.get('width_stats', {}).get('mean', 0))}×{int(eda.get('height_stats', {}).get('mean', 0))}</div>
            <div class="kpi-sub">Chuẩn hóa về 224×224 px cho CNN</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    class_rows = []
    split_by_cls = eda.get("split_by_class", {})
    for cls_name in eda.get("classes", []):
        meta = CLASS_METADATA.get(cls_name, {})
        sp = split_by_cls.get(cls_name, {})
        class_rows.append(
            {
                "Lớp (Folder)": cls_name,
                "Tên tiếng Việt": meta.get("vi", cls_name),
                "Tổng ảnh": eda.get("class_counts", {}).get(cls_name, 0),
                "Train": sp.get("train", 0),
                "Val": sp.get("val", 0),
                "Test": sp.get("test", 0),
                "Đặc điểm nhận diện thị giác": meta.get("description", ""),
            }
        )
    with st.container(border=True):
        st.subheader("Thống kê chi tiết theo từng lớp thời tiết")
        st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)

    for title, filename in [
        ("Phân bố số lượng ảnh theo lớp & tập Train/Val/Test", "eda_class_distribution.png"),
        ("Độ phân giải ảnh và định dạng tệp", "eda_image_dimensions.png"),
        ("Lưới ảnh mẫu các loại thời tiết", "eda_sample_grid.png"),
    ]:
        img_path = REPORTS_DIR / filename
        if img_path.exists():
            with st.container(border=True):
                st.subheader(title)
                st.image(str(img_path), use_container_width=True)


def page_evaluation(reports: dict) -> None:
    render_hero(
        "Model Evaluation & Benchmarking",
        "Đánh giá & So sánh hiệu năng CNN vs SVM vs KNN",
        "Đánh giá công bằng trên cùng tập Test (Stratified 15%) và tập kiểm thử độc lập alien_test với các chỉ số Accuracy, Precision, Recall, F1-score và Confusion Matrix.",
    )
    eval_bundle = reports.get("evaluation", {})
    if not eval_bundle:
        st.warning("Chưa có dữ liệu đánh giá. Hãy chạy `python train.py`.")
        return

    summary_df = build_summary_dataframe(eval_bundle)
    best_row = summary_df.sort_values("Accuracy (%)", ascending=False).iloc[0]

    meta = eval_bundle.get("training_metadata", {})
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Mô hình tốt nhất</div>
            <div class="kpi-value" style="font-size:1.2rem;">{escape(str(best_row['Mô hình']))}</div>
            <div class="kpi-sub">Đạt Accuracy cao nhất trên tập Test</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Test Accuracy cao nhất</div>
            <div class="kpi-value">{best_row['Accuracy (%)']:.2f}%</div>
            <div class="kpi-sub">F1-Macro: {best_row['F1 Macro (%)']:.2f}%</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Kích thước tập Test</div>
            <div class="kpi-value">{meta.get('test_samples', 0)} ảnh</div>
            <div class="kpi-sub">External alien_test: {meta.get('external_test_samples', 0)} ảnh</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Giảm chiều PCA (SVM/KNN)</div>
            <div class="kpi-value">{meta.get('classical_raw_features', 0)} → {meta.get('classical_pca_components', 0)}</div>
            <div class="kpi-sub">Giữ {meta.get('classical_pca_variance_retained', 0)*100:.1f}% phương sai</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Bảng tổng hợp chỉ số đánh giá trên tập Test")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    for title, filename in [
        ("Biểu đồ so sánh hiệu năng & tốc độ suy luận", "model_comparison.png"),
        ("Quá trình huấn luyện CNN (Loss & Accuracy qua từng Epoch)", "cnn_training_curves.png"),
        ("Ma trận nhầm lẫn (Confusion Matrix) của từng mô hình", "confusion_matrices.png"),
    ]:
        img_path = REPORTS_DIR / filename
        if img_path.exists():
            with st.container(border=True):
                st.subheader(title)
                st.image(str(img_path), use_container_width=True)

    with st.container(border=True):
        st.subheader("Classification Report chi tiết & Nhận xét ưu/nhược điểm")
        models = eval_bundle.get("models", [])
        notes = eval_bundle.get("qualitative_analysis", {})
        tabs = st.tabs([m["model_name"] for m in models])
        for tab, m in zip(tabs, models):
            with tab:
                note = notes.get(m["model_name"], {})
                c1, c2 = st.columns(2)
                with c1:
                    st.success(f"**Ưu điểm:** {note.get('pros', '')}")
                with c2:
                    st.info(f"**Hạn chế:** {note.get('cons', '')}")
                st.code(m["classification_report_text"], language="text")


def page_architecture(reports: dict) -> None:
    render_hero(
        "Architecture & Methodology",
        "Kiến trúc hệ thống & Quyết định kỹ thuật",
        "Tổng hợp rõ ràng quy trình tiền xử lý, trích xuất đặc trưng OpenCV, kiến trúc CNN/Transfer Learning và cơ sở so sánh thuật toán phục vụ báo cáo đồ án.",
    )
    meta = reports.get("evaluation", {}).get("training_metadata", {})

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(
            """
            <div class="bw-html-card">
              <h3>Nhánh 1: Deep Learning (CNN)</h3>
              <p style="color:#4A657E; line-height:1.68;">
                <b>1. Tiền xử lý & Augmentation:</b> Ảnh được resize đồng nhất <code>224×224</code> (RGB). Tập Train áp dụng
                <code>RandomFlip</code>, <code>RandomRotation</code>, <code>RandomZoom</code> và <code>RandomContrast</code> ngay trong đồ thị Keras (tự tắt khi inference).
              </p>
              <p style="color:#4A657E; line-height:1.68;">
                <b>2. CNN (MobileNetV2 Transfer Learning):</b> Dùng trọng số ImageNet qua 2 giai đoạn:
                (a) Huấn luyện đầu phân loại với backbone đóng băng; (b) Fine-tuning 35 lớp cuối với learning rate nhỏ <code>1e-4</code> và <code>EarlyStopping</code>.
              </p>
              <p style="color:#4A657E; line-height:1.68; margin-bottom:0;">
                <b>3. Custom CNN (Baseline tự xây dựng):</b> 4 khối <code>Conv2D → BatchNorm → ReLU → MaxPooling2D</code> (32→64→128→192 bộ lọc) kết hợp <code>GlobalAveragePooling2D</code> và <code>Dropout</code> để học từ đầu.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="bw-html-card">
              <h3>Nhánh 2: Machine Learning cổ điển (SVM & KNN)</h3>
              <p style="color:#4A657E; line-height:1.68;">
                <b>1. Trích xuất đặc trưng OpenCV + NumPy ({meta.get('classical_raw_features', 830)} chiều):</b><br>
                • <b>HSV Color Histogram (128d):</b> Nắm bắt tông màu bầu trời (xanh nắng, cam hoàng hôn, xám mưa).<br>
                • <b>Color Moments BGR & HSV (12d):</b> Trung bình và độ lệch chuẩn ánh sáng/độ bão hòa.<br>
                • <b>Edge, Gradient & Sharpness (18d):</b> Sobel magnitude/orientation, mật độ biên Canny và phương sai Laplacian để nhận diện độ mờ sương mù.<br>
                • <b>Spatial 4×4 Grid (96d):</b> Phân bố màu theo vùng không gian (trời trên, đất dưới).<br>
                • <b>HOG 64×64 (576d):</b> Cấu trúc hình khối mây và cảnh quan.
              </p>
              <p style="color:#4A657E; line-height:1.68; margin-bottom:0;">
                <b>2. Chuẩn hóa & Giảm chiều:</b> <code>StandardScaler</code> + <code>PCA</code> giữ 95% phương sai
                (còn <b>{meta.get('classical_pca_components', '-')}</b> thành phần chính) chỉ fit trên Train để tránh data leakage.
                Sau đó tối ưu siêu tham số SVM (<code>{escape(str(meta.get('best_svm_config', {})))}</code>) và KNN (<code>{escape(str(meta.get('best_knn_config', {})))}</code>) trên Validation.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="sidebar-brand-icon">{ICON_CLOUD_SUN}</div>
              <div>
                <p class="sidebar-brand-title">WeatherVision ML</p>
                <p class="sidebar-brand-sub">Multiclass Classification</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Điều hướng",
            [
                "Dự đoán & So sánh",
                "Phân tích dữ liệu (EDA)",
                "Đánh giá & So sánh mô hình",
                "Kiến trúc & Báo cáo",
            ],
        )

        st.markdown(
            """
            <div class="sidebar-note">
              <b>Bộ dữ liệu:</b> Kaggle Multiclass Weather Dataset (5 lớp)<br>
              <b>Mô hình chính:</b> CNN (MobileNetV2)<br>
              <b>Đối sánh:</b> Custom CNN, SVM, KNN
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        artifacts = get_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    reports = get_reports()

    if selected_page == "Dự đoán & So sánh":
        page_predict(artifacts, reports)
    elif selected_page == "Phân tích dữ liệu (EDA)":
        page_eda(reports)
    elif selected_page == "Đánh giá & So sánh mô hình":
        page_evaluation(reports)
    else:
        page_architecture(reports)


if __name__ == "__main__":
    main()
