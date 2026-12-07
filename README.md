# Phân loại thời tiết từ hình ảnh (Multiclass Weather Classification)

Đồ án môn **Học Máy (Machine Learning)** áp dụng **Supervised Learning** và **Computer Vision** để nhận diện 5 trạng thái thời tiết từ hình ảnh ngoài trời (`cloudy`, `foggy`, `rainy`, `shine`, `sunrise`), sử dụng bộ dữ liệu Kaggle [Multiclass Weather Dataset](https://www.kaggle.com/vijaygiitk/multiclass-weather-dataset).

Hệ thống triển khai mô hình ưu tiên **CNN (MobileNetV2 Transfer Learning)** kết hợp **Custom CNN** (tự xây dựng từ đầu), đối sánh công bằng với hai thuật toán học máy cổ điển **SVM** và **KNN** (Scikit-learn + trích xuất đặc trưng OpenCV/NumPy) trên cùng quy chuẩn đánh giá, và tích hợp vào ứng dụng **Streamlit** với giao diện **Xanh dương – Trắng** hiện đại.

---

## 1. Cấu trúc thư mục dự án

```text
E:\Machine-Learning\
├── data/
│   ├── raw/                     # Dữ liệu gốc tải từ Kaggle (bỏ qua trong Git)
│   ├── samples/                 # 10 ảnh mẫu đại diện 5 lớp phục vụ demo nhanh trên Streamlit
│   ├── splits.csv               # Bảng chia Stratified Train / Validation / Test (70% / 15% / 15%)
│   └── external_test.csv        # Chỉ mục 30 ảnh kiểm thử độc lập (alien_test + test.csv)
├── models/
│   ├── cnn_mobilenetv2.keras    # Mô hình chính: CNN Transfer Learning (MobileNetV2)
│   ├── cnn_custom.keras         # Mô hình đối chứng: Custom CNN 4 khối tích chập
│   ├── svm_model.joblib         # Mô hình SVM tối ưu trên tập Validation
│   ├── knn_model.joblib         # Mô hình KNN tối ưu trên tập Validation
│   ├── feature_pipeline.joblib  # Bộ biến đổi StandardScaler + PCA (giữ >95% phương sai)
│   └── labels.json              # Danh sách nhãn chuẩn, mô tả tiếng Việt và siêu tham số
├── reports/
│   ├── eda_class_distribution.png
│   ├── eda_image_dimensions.png
│   ├── eda_sample_grid.png
│   ├── eda_summary.json
│   ├── cnn_training_curves.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   ├── evaluation_results.json
│   └── classification_reports.txt
├── src/
│   ├── config.py                # Đường dẫn, nhãn lớp, bảng màu Xanh-Trắng, hằng số
│   ├── dataset.py               # Tải Kaggle via kagglehub, kiểm tra ảnh lỗi/trùng lặp, chia dữ liệu
│   ├── eda.py                   # Phân tích dữ liệu khám phá (EDA) & sinh biểu đồ
│   ├── features.py              # Trích xuất 830 đặc trưng OpenCV/NumPy + StandardScaler + PCA
│   ├── models_cnn.py            # Kiến trúc Custom CNN, MobileNetV2 & Data Augmentation (Keras)
│   ├── evaluation.py            # Tính chỉ số, vẽ Confusion Matrix, Learning Curves & so sánh
│   └── predictor.py             # Module suy luận hợp nhất cho Streamlit
├── train.py                     # Script chạy toàn bộ pipeline EDA -> Train -> Evaluate -> Save
├── app.py                       # Ứng dụng Streamlit giao diện Xanh - Trắng
├── requirements.txt             # Thư viện Python cần thiết
└── README.md                    # Tài liệu hướng dẫn và tổng hợp báo cáo
```

---

## 2. Hướng dẫn cài đặt và chạy dự án

### Bước 1: Tạo môi trường ảo và cài đặt thư viện
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 2: Chuẩn bị dữ liệu Kaggle & Huấn luyện toàn bộ mô hình
Script `train.py` tự động tải bộ dữ liệu `vijaygiitk/multiclass-weather-dataset` thông qua `kagglehub` (không cần cấu hình `kaggle.json` cho dataset công khai), đồng bộ vào `data/raw/`, chạy EDA, tiền xử lý, huấn luyện 4 mô hình và lưu toàn bộ mô hình/biểu đồ:

```powershell
python train.py
```

> **Lưu ý nếu tải thủ công từ Kaggle:** Tải và giải nén dataset từ `https://www.kaggle.com/vijaygiitk/multiclass-weather-dataset` vào `data/raw/dataset/` (chứa các thư mục con `cloudy/`, `foggy/`, `rainy/`, `shine/`, `sunrise/`), sau đó chạy `python train.py`.

### Bước 3: Chạy ứng dụng minh họa Streamlit
```powershell
streamlit run app.py
```

---

## 3. Tóm tắt kết quả thực nghiệm (dùng cho báo cáo & thuyết trình)

### 3.1. Phân tích & Làm sạch dữ liệu (EDA)
- Tổng số ảnh quét từ 5 thư mục lớp gốc: **1.500 ảnh**.
- Kiểm tra toàn vẹn OpenCV/Pillow: **0 ảnh lỗi**; chuẩn hóa đồng nhất các ảnh grayscale (`L`), `RGBA`, bảng màu (`P`) về không gian 3 kênh.
- Kiểm tra băm MD5: phát hiện và loại bỏ **38 ảnh trùng lặp chính xác**, giữ lại **1.462 ảnh duy nhất** (tránh rò rỉ dữ liệu giữa Train và Test).
- Phân bố lớp khá cân bằng (`max/min = 1.4x`): `sunrise` (345), `cloudy` (291), `foggy` (291), `rainy` (288), `shine` (247).
- Chia Stratified theo tỷ lệ **70% Train (1.023) / 15% Validation (219) / 15% Test (220)**, cộng thêm tập kiểm thử độc lập bên ngoài `alien_test` (**30 ảnh**).

### 3.2. Thiết kế 2 nhánh mô hình
1. **Nhánh Deep Learning (CNN):**
   - Ảnh chuẩn hóa về `224×224` RGB; tập Train áp dụng Data Augmentation (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`) tích hợp trong đồ thị Keras.
   - **CNN (MobileNetV2 Transfer Learning):** Huấn luyện 2 giai đoạn (10 epoch Feature Extraction với backbone đóng băng + Fine-tuning 35 lớp cuối với `lr = 1e-4` và `EarlyStopping`).
   - **Custom CNN:** 4 khối `Conv2D → BatchNormalization → ReLU → MaxPooling2D` (32 → 64 → 128 → 192 bộ lọc) + `GlobalAveragePooling2D` + `Dropout(0.35)`.
2. **Nhánh Machine Learning cổ điển (SVM & KNN):**
   - Trích xuất **830 đặc trưng** từ OpenCV + NumPy: HSV Color Histogram (128d), Color Moments BGR/HSV (12d), Sobel Gradient/Canny Edge Density/Laplacian Sharpness (18d), Spatial 4×4 Grid (96d) và HOG 64×64 (576d).
   - Chuẩn hóa bằng `StandardScaler` và giảm chiều bằng `PCA` giữ **95,02% phương sai** (còn **414 thành phần**), chỉ `fit` trên tập Train.
   - Tối ưu trên Validation: **SVM** (`kernel='linear', C=1.0`, Val Acc 84,93%) và **KNN** (`n_neighbors=11, weights='distance', metric='cosine'`, Val Acc 82,19%).

### 3.3. Kết quả đánh giá trên tập Test (220 ảnh) & External Test (30 ảnh)

| Mô hình | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | External Test (`alien_test`) | Thời gian suy luận (ms/ảnh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CNN (MobileNetV2)** | **95.91%** | **95.88%** | **95.62%** | **95.70%** | **95.91%** | **100.00%** | 1159.36 ms |
| **Custom CNN** | 90.91% | 91.69% | 90.58% | 90.89% | 91.01% | 86.67% | 2626.18 ms |
| **KNN** | 83.64% | 84.35% | 83.22% | 83.22% | 83.41% | 80.00% | 6.81 ms |
| **SVM** | 82.73% | 82.65% | 82.58% | 82.53% | 82.69% | 73.33% | **4.79 ms** |

### 3.4. Nhận xét ngắn gọn phục vụ thuyết trình
- **CNN (MobileNetV2)** vượt trội rõ rệt (+12–13% Accuracy so với SVM/KNN và +5% so với Custom CNN) nhờ học được biểu diễn phân cấp đa tầng từ các bộ lọc thị giác pre-trained, phân biệt rất tốt các ca dễ nhầm giữa `cloudy` và `foggy` hay `rainy`.
- **Custom CNN** đạt >90% dù huấn luyện từ đầu trên 1.023 ảnh nhờ `BatchNormalization`, `GlobalAveragePooling2D` và Data Augmentation, là mô hình trực quan để giải thích cơ chế trích xuất bản đồ đặc trưng (feature maps).
- **SVM và KNN** có tốc độ suy luận rất nhanh (<10 ms/ảnh sau trích xuất đặc trưng OpenCV) nhưng bị giới hạn bởi năng lực biểu diễn của đặc trưng thủ công khi điều kiện ánh sáng hoặc góc chụp thay đổi mạnh.
