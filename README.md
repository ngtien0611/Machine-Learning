# Weather Vision — phân loại thời tiết từ ảnh

Phiên bản này dùng đặc trưng HOG và ba thuật toán supervised learning: SVM, KNN, Decision Tree. Cả ba mô hình được huấn luyện và đánh giá trên cùng một lần chia train/test. Mô hình có Macro F1 cao nhất được xuất thành `best_model.joblib` để Streamlit sử dụng.

## Cấu trúc dự án

```text
Machine-Learning/
├── data/
│   ├── raw/dataset/<ten_lop>/*.{jpg,png,...}  # cloudy, foggy, rainy, shine, sunrise
│   └── samples/                               # ảnh mẫu tùy chọn cho giao diện
├── models/
│   ├── best_model.joblib                      # mô hình app đang dùng
│   ├── inference_bundle.joblib                # model + scaler + labels + metadata, app nạp file này
│   ├── svm_model.joblib
│   ├── knn_model.joblib
│   ├── dt_model.joblib
│   ├── scaler.joblib
│   ├── class_names.joblib
│   └── model_info.joblib
├── outputs/
│   ├── model_metrics.csv
│   ├── classification_reports.txt
│   ├── confusion_matrices.png
│   └── recognition_history.csv
├── src/features.py                            # preprocessing và HOG dùng chung
├── train.py
├── app.py
└── requirements.txt
```

## Cài đặt

Đặt bộ dữ liệu Kaggle `vijaygiitk/multiclass-weather-dataset` trong `data/raw/dataset/`; bên trong cần có thư mục ảnh theo tên lớp. Thư mục `alien_test` không được dùng làm lớp huấn luyện. Nếu chưa có dữ liệu, tải bộ Kaggle và giải nén theo cấu trúc trên.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Huấn luyện lại

```powershell
python train.py
```

Script đọc ảnh bằng OpenCV, resize/chuyển grayscale, trích xuất HOG bằng scikit-image, fit `StandardScaler` chỉ trên train rồi huấn luyện SVM (`probability=True`), KNN và Decision Tree. Kết quả gồm Accuracy, Macro Precision/Recall/F1, confusion matrix, thời gian train và thời gian dự đoán được in ở terminal/lưu trong `outputs/`.

Có thể thay nhanh kích thước ảnh, thông số HOG, tham số mô hình và seed:

```powershell
python train.py --image-width 160 --image-height 160 --orientations 12 --pixels-per-cell 8 8 --cells-per-block 2 2 --random-state 123 --svm-c 5 --svm-kernel rbf --knn-neighbors 7 --knn-weights distance --tree-depth 18
```

Artifact được ghi đè trong `models/`. `inference_bundle.joblib` được xuất cuối cùng và đổi tên nguyên tử; app chỉ nạp bundle này nên luôn đọc model/scaler/nhãn cùng một phiên bản.

## Chạy hoặc cập nhật Streamlit

```powershell
streamlit run app.py
```

Ứng dụng giữ giao diện xanh navy/trắng và điều hướng sidebar như bản cũ, chỉ còn hai chức năng: **Nhận diện thời tiết** (app phân tích ảnh bằng SVM, KNN và Decision Tree, tự chọn kết quả có confidence cao nhất rồi chỉ hiển thị một dự đoán cùng phân phối xác suất của model được chọn) và **Tổng quát** (thông tin model cùng lịch sử nhận diện có lọc/xóa). Lịch sử lưu một dòng cho kết quả tự chọn trong mỗi lượt nhận diện.

Khi app đang mở, chạy lại `python train.py`. Sau khi script kết thúc, nhấn **Tải lại mô hình** trong app; phiên bản mới được nhận qua bundle mới mà không cần dựng lại giao diện. Không dừng quá trình train giữa lúc ghi artifact. Nếu đang chạy nhiều worker Streamlit hoặc muốn cập nhật sạch cho mọi phiên, khởi động lại tiến trình Streamlit sau khi train hoàn tất.
