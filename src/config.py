"""Cấu hình trung tâm cho bài toán phân loại thời tiết đa lớp từ hình ảnh."""

from __future__ import annotations

from pathlib import Path

# Đường dẫn gốc của dự án
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SAMPLES_DIR = DATA_DIR / "samples"
SPLITS_CSV_PATH = DATA_DIR / "splits.csv"
EXTERNAL_TEST_CSV_PATH = DATA_DIR / "external_test.csv"

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

# Đường dẫn các tệp mô hình đã huấn luyện
CNN_MOBILENET_PATH = MODELS_DIR / "cnn_mobilenetv2.keras"
CNN_CUSTOM_PATH = MODELS_DIR / "cnn_custom.keras"
SVM_MODEL_PATH = MODELS_DIR / "svm_model.joblib"
KNN_MODEL_PATH = MODELS_DIR / "knn_model.joblib"
FEATURE_PIPELINE_PATH = MODELS_DIR / "feature_pipeline.joblib"
LABELS_PATH = MODELS_DIR / "labels.json"

# Định danh dataset Kaggle
KAGGLE_DATASET_SLUG = "vijaygiitk/multiclass-weather-dataset"

# Thông số xử lý ảnh và chia dữ liệu
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Định dạng ảnh hợp lệ
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Ánh xạ nhãn chuẩn sang tiếng Việt và mô tả trực quan cho UI/báo cáo
CLASS_METADATA = {
    "cloudy": {
        "vi": "Nhiều mây",
        "en": "Cloudy",
        "description": "Bầu trời phủ mây dày hoặc mây xám rải rác, ánh sáng dịu và ít nắng gắt.",
        "badge_color": "#3B7197",
    },
    "foggy": {
        "vi": "Sương mù",
        "en": "Foggy",
        "description": "Tầm nhìn giảm, độ tương phản thấp, cảnh vật mờ nhòe trong lớp sương trắng đục.",
        "badge_color": "#5C7D99",
    },
    "rainy": {
        "vi": "Mưa",
        "en": "Rainy",
        "description": "Trời âm u, mặt đường ẩm ướt hoặc có hạt mưa, mây tối màu và độ ẩm thị giác cao.",
        "badge_color": "#1668B2",
    },
    "shine": {
        "vi": "Nắng đẹp",
        "en": "Shine",
        "description": "Bầu trời trong xanh, ánh sáng mạnh, độ tương phản rõ nét và ít mây che phủ.",
        "badge_color": "#0F88D9",
    },
    "sunrise": {
        "vi": "Bình minh / Hoàng hôn",
        "en": "Sunrise",
        "description": "Ánh sáng ấm sắc cam, vàng, đỏ ở vùng chân trời tạo dải chuyển màu đặc trưng.",
        "badge_color": "#2680C2",
    },
}

# Bảng màu Xanh - Trắng thống nhất cho biểu đồ báo cáo
BLUE_PALETTE = ["#0F4C81", "#1B6CA8", "#2B8CBE", "#4CA6D8", "#88C7EA"]
MODEL_COLORS = {
    "CNN (MobileNetV2)": "#0F4C81",
    "Custom CNN": "#1B6CA8",
    "SVM": "#3891C8",
    "KNN": "#74BCE5",
}
