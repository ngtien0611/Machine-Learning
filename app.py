"""Streamlit WeatherVision: giữ giao diện cũ, chỉ còn Nhận diện và Tổng quát."""

from __future__ import annotations

from html import escape
import time
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.config import CLASS_METADATA
from src.features import HOGConfig, extract_hog_features, extract_hog_visualization


ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
BUNDLE_PATH = MODELS_DIR / "inference_bundle.joblib"
HISTORY_PATH = OUTPUTS_DIR / "recognition_history.csv"
HISTORY_COLUMNS = ["Thời gian", "Tệp ảnh", "Nhãn dự đoán", "Độ tin cậy", "Mô hình", "Phiên bản"]
MODEL_FILES = {
    "SVM": "svm_model.joblib",
    "KNN": "knn_model.joblib",
    "Decision Tree": "dt_model.joblib",
}

st.set_page_config(
    page_title="WeatherVision ML | Phân loại thời tiết",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Giữ thiết kế xanh navy/trắng, card bo nhẹ, hero và điều hướng sidebar như app cũ.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
    :root {
      --blue-950:#0A2A4A; --blue-900:#0F4C81; --blue-800:#16609D; --blue-700:#1D75BA;
      --blue-600:#2B8CBE; --blue-200:#C6E0F5; --blue-100:#E4F2FD; --blue-50:#F4F9FF;
      --ink:#122D46; --muted:#4A657E; --line:#D5E6F5;
      --shadow-sm:0 4px 16px rgba(15,76,129,.06); --shadow-md:0 12px 30px rgba(15,76,129,.11);
    }
    html,body,[class*="css"] { font-family:'Inter',sans-serif; color:var(--ink); }
    h1,h2,h3,h4 { font-family:'Plus Jakarta Sans','Inter',sans-serif; letter-spacing:-.02em; color:var(--blue-950)!important; }
    code { background:#EAF4FD!important; color:#0F4C81!important; padding:.14rem .4rem!important; border-radius:6px!important; border:1px solid #CEE4F7; }
    .stApp { background:radial-gradient(ellipse at 10% 0%,#fff 0%,transparent 45%),radial-gradient(ellipse at 92% 8%,#E1F1FF 0%,transparent 40%),linear-gradient(160deg,#F3F8FE 0%,#fff 55%,#ECF5FF 100%); }
    [data-testid="stHeader"] { background:rgba(255,255,255,.86); backdrop-filter:blur(8px); border-bottom:1px solid #E2EFF9; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#0D3B66 0%,#092847 100%); border-right:1px solid #1E4F7D; }
    [data-testid="stSidebar"] * { color:#E7F3FF; }
    [data-testid="stSidebar"] .stRadio>label { color:#B9D8F2!important; font-size:.76rem!important; font-weight:700!important; text-transform:uppercase; letter-spacing:.08em; }
    [data-testid="stSidebar"] div[role="radiogroup"] label { background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.12); border-radius:12px; padding:.58rem .78rem; margin-bottom:.35rem; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover { background:rgba(255,255,255,.15); border-color:rgba(120,200,245,.5); }
    [data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border:1px solid var(--line)!important; border-radius:18px!important; padding:.45rem .55rem!important; box-shadow:var(--shadow-sm); }
    [data-testid="stAppViewContainer"]>.main .block-container { max-width:1240px; padding:1.5rem 2rem 3rem; }
    .sidebar-brand { display:flex; align-items:center; gap:.78rem; padding:.25rem 0 1.1rem; margin-bottom:1.15rem; border-bottom:1px solid rgba(255,255,255,.16); }
    .sidebar-brand-icon { display:grid; place-items:center; width:42px; height:42px; border-radius:12px; background:linear-gradient(135deg,#2B8CBE,#16609D); font-size:1.35rem; }
    .sidebar-brand-title { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.03rem; font-weight:800; color:#fff!important; line-height:1.2; margin:0; }
    .sidebar-brand-sub { font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; color:#9CC9EC!important; margin:.18rem 0 0; }
    .sidebar-note { margin-top:1.1rem; padding:.85rem .95rem; border-radius:14px; background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.14); font-size:.8rem; line-height:1.55; color:#DCEEFF!important; }
    .hero-banner { padding:1.5rem 1.8rem; border-radius:20px; background:linear-gradient(115deg,#fff 0%,#F4FAFF 55%,#E3F2FD 100%); border:1px solid var(--line); box-shadow:var(--shadow-sm); margin-bottom:1.25rem; }
    .hero-pill { display:inline-flex; padding:.3rem .72rem; border-radius:999px; background:#E5F3FF; border:1px solid #C2E0FA; color:var(--blue-900); font-size:.75rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; }
    .hero-title { margin:.58rem 0 .32rem; font-size:clamp(1.55rem,2.5vw,2.1rem); font-weight:800; color:var(--blue-950); line-height:1.18; }
    .hero-desc { margin:0; color:var(--muted); font-size:.95rem; line-height:1.6; max-width:820px; }
    .pred-hero { border-radius:18px; padding:1.35rem 1.45rem; color:#fff; background:linear-gradient(135deg,#0D3B66 0%,#1668B2 60%,#2B8CBE 100%); box-shadow:0 14px 28px rgba(15,76,129,.20); margin-bottom:1rem; }
    .pred-hero-eyebrow { font-size:.73rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:#C7E6FF; }
    .pred-hero-main { display:flex; justify-content:space-between; align-items:baseline; gap:1rem; margin-top:.35rem; flex-wrap:wrap; }
    .pred-hero-label { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.85rem; font-weight:800; color:#fff; }
    .pred-hero-conf { font-family:'Plus Jakarta Sans',sans-serif; font-size:1.55rem; font-weight:700; color:#E7F5FF; }
    .pred-hero-meta { margin-top:.85rem; padding-top:.75rem; border-top:1px solid rgba(255,255,255,.22); display:flex; flex-wrap:wrap; gap:.5rem 1.4rem; font-size:.81rem; color:#DCEEFF; }
    .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:.9rem; margin-bottom:1.2rem; }
    .kpi-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1rem 1.15rem; box-shadow:var(--shadow-sm); }
    .kpi-label { color:var(--muted); font-size:.8rem; font-weight:600; }
    .kpi-value { margin-top:.35rem; color:var(--blue-900); font-family:'Plus Jakarta Sans',sans-serif; font-size:1.35rem; font-weight:800; line-height:1.2; }
    .kpi-sub { margin-top:.25rem; color:#5A758E; font-size:.77rem; }
    .prob-row { margin-bottom:.72rem; }
    .prob-header { display:flex; justify-content:space-between; font-size:.86rem; margin-bottom:.22rem; }
    .prob-name { font-weight:600; color:var(--blue-950); }
    .prob-pct { font-weight:700; color:var(--blue-900); font-variant-numeric:tabular-nums; }
    .prob-track { width:100%; height:10px; border-radius:999px; background:#E8F3FC; overflow:hidden; }
    .prob-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#2B8CBE,#0F4C81); }
    .prob-fill-muted { height:100%; border-radius:999px; background:#9CC9E8; }
    .model-result-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:.75rem; margin:.8rem 0 1rem; }
    .model-result-card { background:#fff; border:1px solid var(--line); border-top:4px solid #9CC9E8; border-radius:15px; padding:1rem; box-shadow:var(--shadow-sm); }
    .model-result-card.winner { border:2px solid #16805D; border-top:5px solid #16805D; background:linear-gradient(180deg,#F0FFF8,#fff 65%); box-shadow:0 8px 22px rgba(22,128,93,.13); }
    .model-result-name { color:var(--blue-900); font-weight:700; font-size:.82rem; }
    .model-result-label { color:var(--blue-950); font-family:'Plus Jakarta Sans',sans-serif; font-size:1.1rem; font-weight:800; margin:.55rem 0 .2rem; }
    .model-result-confidence { color:#1668B2; font-family:'Plus Jakarta Sans',sans-serif; font-size:1.65rem; font-weight:800; }
    .model-result-card.winner .model-result-confidence { color:#13744F; }
    .winner-tag { display:inline-block; color:#126846; background:#DDF8EB; border-radius:999px; padding:.2rem .55rem; font-size:.7rem; font-weight:800; margin-top:.4rem; }
    [data-testid="stFileUploader"] { background:#F8FBFF; border:1.5px dashed #9AC4E8; border-radius:14px; padding:.4rem; }
    div.stButton>button { border-radius:10px; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _bundle_signature() -> tuple[int, int]:
    if not BUNDLE_PATH.exists():
        return (0, 0)
    stat = BUNDLE_PATH.stat()
    return stat.st_mtime_ns, stat.st_size


def _models_signature() -> tuple[tuple[str, int, int], ...]:
    signature = []
    for name, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if path.exists():
            stat = path.stat()
            signature.append((name, stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


@st.cache_resource(show_spinner="Đang nạp mô hình thời tiết...")
def load_bundle(signature: tuple[int, int]) -> dict:
    """Một bundle đảm bảo model, scaler, nhãn và metadata thuộc cùng phiên bản."""
    del signature
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError("Chưa có models/inference_bundle.joblib. Hãy chạy `python train.py`.")
    return joblib.load(BUNDLE_PATH)


@st.cache_resource(show_spinner="Đang nạp các mô hình đã huấn luyện...")
def load_saved_models(signature: tuple[tuple[str, int, int], ...]) -> dict:
    """Fallback cho bundle cũ; cache theo phiên bản của ba artifact model."""
    del signature
    return {
        name: joblib.load(MODELS_DIR / filename)
        for name, filename in MODEL_FILES.items()
        if (MODELS_DIR / filename).exists()
    }


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><div class="hero-pill">{escape(badge)}</div>'
        f'<h1 class="hero-title">{escape(title)}</h1><p class="hero-desc">{escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def render_probabilities(rows: list[dict], predicted: str) -> None:
    pieces = []
    for row in rows:
        pct = row["probability"] * 100
        fill_class = "prob-fill" if row["class"] == predicted else "prob-fill-muted"
        pieces.append(
            '<div class="prob-row"><div class="prob-header">'
            f'<span class="prob-name">{escape(row["label"])} ({escape(row["class"])})</span>'
            f'<span class="prob-pct">{pct:.2f}%</span></div><div class="prob-track">'
            f'<div class="{fill_class}" style="width:{min(max(pct, .5), 100):.2f}%"></div></div></div>'
        )
    st.markdown("".join(pieces), unsafe_allow_html=True)


def read_history() -> pd.DataFrame:
    if not HISTORY_PATH.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    try:
        return pd.read_csv(HISTORY_PATH)
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_history(row: dict) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    history = read_history()
    history = pd.concat([history, pd.DataFrame([row])], ignore_index=True)
    history.to_csv(HISTORY_PATH, index=False, encoding="utf-8-sig")


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def label_vi(name: str) -> str:
    return CLASS_METADATA.get(name, {}).get("vi", name)


def run_predictions(
    image_bgr: np.ndarray,
    bundle: dict,
    config: HOGConfig,
    models: dict,
) -> tuple[list[dict], float]:
    """Trích xuất HOG một lần rồi dự đoán bằng từng model được chọn."""
    started = time.perf_counter()
    features = extract_hog_features(image_bgr, config).reshape(1, -1)
    features = bundle["scaler"].transform(features)
    results = []
    for model_name, model in models.items():
        model_started = time.perf_counter()
        values = model.predict_proba(features)[0]
        model_classes = [str(label) for label in model.classes_]
        probability_map = {name: float(values[index]) for index, name in enumerate(model_classes)}
        rows = [
            {"class": name, "label": label_vi(name), "probability": probability_map.get(name, 0.0)}
            for name in bundle["class_names"]
        ]
        rows.sort(key=lambda item: item["probability"], reverse=True)
        results.append({
            "model": model_name,
            "predicted": rows[0]["class"],
            "rows": rows,
            "confidence": rows[0]["probability"],
            "predict_ms": (time.perf_counter() - model_started) * 1000,
        })
    return results, (time.perf_counter() - started) * 1000


def format_sample(path: Path) -> str:
    class_name = path.stem.split("_")[0].lower()
    return f"{label_vi(class_name)} ({class_name}) — {path.name}"


def page_recognition(bundle: dict) -> None:
    info = bundle["model_info"]
    config = HOGConfig.from_dict(info.get("hog_config"))
    trained_models = bundle.get("models")
    if not trained_models:
        # Tương thích bundle đã được sinh trước khi bổ sung bộ chọn thuật toán.
        trained_models = load_saved_models(_models_signature())
        if not trained_models:
            trained_models = {info["model_name"]: bundle["model"]}
    render_hero(
        "Supervised Learning · Computer Vision",
        "Dự đoán & Phân loại thời tiết từ hình ảnh",
        "Tải lên ảnh cảnh quan hoặc chọn ảnh mẫu để so sánh dự đoán từ SVM, KNN và Decision Tree.",
    )

    left, right = st.columns([1.0, 1.3], gap="large")
    selected_image = None
    selected_filename = ""
    ground_truth = None
    with left:
        with st.container(border=True):
            st.subheader("1. Nguồn ảnh đầu vào")
            source = st.radio("Chọn cách cung cấp ảnh", ["Tải ảnh từ máy", "Chọn ảnh mẫu có sẵn"], horizontal=True)
            if source == "Tải ảnh từ máy":
                uploaded = st.file_uploader("Kéo thả hoặc chọn ảnh thời tiết", type=["jpg", "jpeg", "png", "webp", "bmp"])
                if uploaded is not None:
                    try:
                        selected_image = Image.open(uploaded).convert("RGB")
                        selected_filename = uploaded.name
                    except Exception as exc:
                        st.error(f"Không đọc được ảnh: {exc}")
            else:
                sample_dir = DATA_DIR / "samples"
                samples = sorted(path for path in sample_dir.glob("*") if path.is_file()) if sample_dir.exists() else []
                if not samples:
                    st.info("Chưa có ảnh mẫu. Hãy tải ảnh lên hoặc thêm ảnh vào `data/samples/`.")
                else:
                    sample_map = {format_sample(path): path for path in samples}
                    chosen = sample_map[st.selectbox("Thư viện ảnh mẫu", list(sample_map))]
                    selected_image = Image.open(chosen).convert("RGB")
                    selected_filename = chosen.name
                    label = chosen.stem.split("_")[0].lower()
                    ground_truth = f"{label_vi(label)} ({label})" if label in CLASS_METADATA else None

            if selected_image is not None:
                st.image(selected_image, caption=f"{selected_filename} · {selected_image.width}×{selected_image.height}px", use_container_width=True)
                if ground_truth:
                    st.info(f"Nhãn của ảnh mẫu: **{ground_truth}**")

            predict_clicked = st.button(
                "✨ Nhận diện thời tiết",
                type="primary",
                use_container_width=True,
                disabled=selected_image is None,
            )

    with right:
        if selected_image is None:
            with st.container(border=True):
                st.markdown("### Chưa có ảnh đầu vào")
                st.write("Chọn ảnh ở khung bên trái để xem kết quả dự đoán, đặc trưng HOG và xác suất từng lớp.")
        else:
            image_bgr = pil_to_bgr(selected_image)
            if predict_clicked:
                try:
                    model_results, elapsed_ms = run_predictions(image_bgr, bundle, config, trained_models)
                    winner = max(model_results, key=lambda item: item["confidence"])
                    st.session_state["weather_auto_result"] = {
                        "filename": selected_filename,
                        "winner": winner,
                        "elapsed_ms": elapsed_ms,
                        "version": info["version"],
                    }
                    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                    save_history({
                        "Thời gian": timestamp,
                        "Tệp ảnh": selected_filename,
                        "Nhãn dự đoán": f"{label_vi(winner['predicted'])} ({winner['predicted']})",
                        "Độ tin cậy": round(winner["confidence"] * 100, 2),
                        "Mô hình": winner["model"],
                        "Phiên bản": info["version"],
                    })
                except Exception as exc:
                    st.error(f"Không thể dự đoán ảnh này: {exc}")

            result = st.session_state.get("weather_auto_result")
            if result and result["filename"] == selected_filename:
                winner = result["winner"]
                predicted = winner["predicted"]
                meta = CLASS_METADATA.get(predicted, {})
                st.markdown(
                    f'<div class="pred-hero"><div class="pred-hero-eyebrow">Model được tự động chọn · {escape(winner["model"])}</div>'
                    f'<div class="pred-hero-main"><div class="pred-hero-label">{escape(label_vi(predicted))} ({escape(predicted)})</div>'
                    f'<div class="pred-hero-conf">{winner["confidence"]*100:.2f}%</div></div>'
                    f'<div style="color:#E5F3FF;line-height:1.5">{escape(meta.get("description", ""))}</div>'
                    f'<div class="pred-hero-meta"><span>Thời gian phân tích: <b>{result["elapsed_ms"]:.2f} ms</b></span>'
                    f'<span>Phiên bản: <b>{escape(result["version"])}</b></span></div></div>',
                    unsafe_allow_html=True,
                )
                st.caption("Hệ thống chạy các model nội bộ và tự chọn kết quả có độ tin cậy cao nhất.")
                original_col, hog_col = st.columns(2)
                gray_image, hog_image = extract_hog_visualization(image_bgr, config)
                with original_col:
                    st.image(selected_image, caption="Ảnh gốc", use_container_width=True)
                with hog_col:
                    st.image(hog_image, caption="Trực quan HOG", clamp=True, use_container_width=True)
                with st.container(border=True):
                    st.subheader(f"Xác suất theo lớp · {winner['model']}")
                    render_probabilities(winner["rows"], predicted)
            else:
                st.caption("Nhấn **Nhận diện thời tiết** để chạy mô hình trên ảnh đã chọn.")


def page_overview(bundle: dict) -> None:
    info = bundle["model_info"]
    config = HOGConfig.from_dict(info.get("hog_config"))
    st.markdown(
        '<div class="hero-banner"><div class="hero-pill">▧ &nbsp; SKYCAST VISION &nbsp; Phân tích hình ảnh</div>'
        '<h1 class="hero-title" style="font-size:2.35rem;margin-top:1rem">Tổng quan hệ thống</h1></div>',
        unsafe_allow_html=True,
    )
    result = next(
        (item for item in info.get("results", []) if item.get("model") == info.get("model_name")),
        {},
    )
    history = read_history()
    status = "Sẵn sàng" if bundle.get("model") is not None else "Chưa có model"
    st.markdown(
        f'''<div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-label">Trạng thái model</div><div class="kpi-value">{status}</div><div class="kpi-sub">{escape(info["model_name"])} · phiên bản {escape(info["version"])}</div></div>
          <div class="kpi-card"><div class="kpi-label">Lớp nhận diện</div><div class="kpi-value">{len(bundle["class_names"])}</div><div class="kpi-sub">Các nhãn thời tiết trong model</div></div>
          <div class="kpi-card"><div class="kpi-label">Accuracy test</div><div class="kpi-value">{float(result.get("accuracy", 0))*100:.1f}%</div><div class="kpi-sub">Tập test {info.get("test_samples", 0):,} ảnh</div></div>
          <div class="kpi-card"><div class="kpi-label">Macro F1</div><div class="kpi-value">{float(result.get("f1_macro", 0)):.3f}</div><div class="kpi-sub">Kết quả đánh giá model đang dùng</div></div>
        </div>''',
        unsafe_allow_html=True,
    )

    process_col, recent_col = st.columns([1.2, 1], gap="large")
    with process_col:
        with st.container(border=True):
            st.subheader("Quy trình xử lý ảnh")
            st.caption("Từ ảnh tải lên đến kết quả phân loại.")
            st.markdown(
                f"**Ảnh RGB → resize {config.image_width} × {config.image_height} → chuyển ảnh xám "
                f"→ HOG ({config.orientations} hướng) → chuẩn hóa StandardScaler → "
                "SVM / KNN / Decision Tree → tự chọn model có confidence cao nhất → nhãn**"
            )
            st.caption(
                "Model nhận diện điều kiện nhìn thấy trong ảnh. Ứng dụng không truy vấn dịch vụ thời tiết "
                "và không dự đoán thời tiết tương lai."
            )
    with recent_col:
        with st.container(border=True):
            st.subheader("Hoạt động gần đây")
            st.caption("Các dự đoán mới nhất trong lịch sử ứng dụng.")
            if history.empty:
                st.caption("Chưa có lượt nhận diện nào.")
            else:
                recent = history.iloc[::-1].head(5).copy()
                recent = recent.rename(columns={"Nhãn dự đoán": "Kết quả"})
                cols = [col for col in ["Thời gian", "Tệp ảnh", "Kết quả", "Độ tin cậy"] if col in recent.columns]
                st.dataframe(recent[cols], use_container_width=True, hide_index=True)

    details_col, labels_col = st.columns([1.2, 1], gap="large")
    with details_col:
        with st.container(border=True):
            st.subheader("Cấu hình mô hình")
            st.write("**Bộ dữ liệu:** Kaggle · Multiclass Weather Dataset")
            st.write("**Các thuật toán:** SVM, KNN và Decision Tree")
            st.write("**Đặc trưng:** HOG, chuẩn hóa bằng StandardScaler")
            st.write(f"**Thời điểm huấn luyện:** {info['trained_at']}")
            st.write(f"**HOG:** {config.orientations} hướng · pixels/cell `{config.pixels_per_cell}` · cells/block `{config.cells_per_block}` · `{config.block_norm}`")
            st.write(f"**Seed:** {info['random_state']} · **Train/Test:** {info['train_samples']:,} / {info['test_samples']:,} ảnh")
            with st.expander("Siêu tham số huấn luyện"):
                st.json(info.get("model_parameters", {}))
    with labels_col:
        with st.container(border=True):
            st.subheader("Danh sách nhãn")
            for name in bundle["class_names"]:
                st.markdown(f"- **{label_vi(name)}** (`{name}`)")

    st.divider()
    st.subheader("Lịch sử nhận diện đầy đủ")
    history = read_history()
    if history.empty:
        st.info("Chưa có lượt nhận diện nào. Kết quả sẽ được lưu tự động sau mỗi lần dự đoán.")
        return

    labels = ["Tất cả nhãn", *sorted(history["Nhãn dự đoán"].dropna().unique().tolist())]
    filter_col, clear_col = st.columns([4, 1])
    with filter_col:
        chosen_label = st.selectbox("Lọc lịch sử theo nhãn", labels)
    with clear_col:
        st.write("")
        clear_clicked = st.button("Xóa lịch sử", use_container_width=True)
    if clear_clicked:
        HISTORY_PATH.unlink(missing_ok=True)
        st.rerun()
    visible = history if chosen_label == "Tất cả nhãn" else history[history["Nhãn dự đoán"] == chosen_label]
    st.dataframe(visible.iloc[::-1], use_container_width=True, hide_index=True)


def main() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand"><div class="sidebar-brand-icon">🌦️</div><div>'
            '<p class="sidebar-brand-title">Skycast Vision</p><p class="sidebar-brand-sub">Weather Image Classifier</p>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio("Menu chính", ["Tổng quan", "Nhận diện ảnh"])
        if st.button("↻ Tải lại mô hình", use_container_width=True):
            load_bundle.clear()
            load_saved_models.clear()
            st.rerun()
    try:
        bundle = load_bundle(_bundle_signature())
    except Exception as exc:
        st.error(str(exc))
        st.info("Chạy `python train.py` để huấn luyện và tạo mô hình mới.")
        st.stop()

    if page == "Tổng quan":
        page_overview(bundle)
    else:
        page_recognition(bundle)


if __name__ == "__main__":
    main()
