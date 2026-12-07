# Weather Vision — phân loại thời tiết từ ảnh

Web chỉ triển khai SVM với đặc trưng HOG. KNN và cây quyết định được huấn luyện để đối chứng ngoại tuyến. Nhãn hiển thị dùng `SVC.predict()`. Điểm phần trăm hiển thị lấy từ `predict_proba()` tại vị trí của chính nhãn đó.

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
│   ├── experiment_split.csv                   # mã SHA-256 và tập của từng tệp
│   ├── svm_validation.csv                     # chọn C theo Macro F1 trên validation
│   ├── test_predictions.csv                   # nhãn thật, dự đoán và quy tắc web cũ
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

Mặc định, chương trình loại bản sao giống từng byte bằng SHA-256, rồi chia phân tầng với seed 42. Sau khi loại 38 bản sao, tập train có 1.023 ảnh, validation có 219 ảnh và test có 220 ảnh. StandardScaler chỉ fit trên train. SVM RBF thử C bằng 0,1, 1 và 10. C = 10 được chọn trên validation (Macro F1 73,11%). SVM cuối vẫn chỉ học trên train.

| Phương pháp | Ảnh test đúng | Accuracy | Macro F1 |
|---|---:|---:|---:|
| SVM dùng trong ứng dụng | 164/220 | 74,55% | 73,34% |
| KNN | 101/220 | 45,91% | 38,60% |
| Cây quyết định | 97/220 | 44,09% | 43,27% |
| Quy tắc chọn xác suất cao nhất của web cũ, tái hiện ngoại tuyến | 107/220 | 48,64% | 44,79% |

Trong `outputs/test_predictions.csv`, so từng cột dự đoán với `label`. SVM sửa 69 lỗi của quy tắc cũ và làm sai thêm 12 ảnh. 95 ảnh cả hai đúng, 44 ảnh cả hai sai. Thí nghiệm dùng cùng nguồn Kaggle và phát hiện trùng theo nội dung tệp. Khả năng khái quát sang nguồn ảnh mới cần được đánh giá riêng.

## So sánh với baseline

**Baseline 1 — Đoán lớp phổ biến nhất**

Đếm số ảnh của từng lớp trong tập huấn luyện. Lớp sunrise (bình minh/hoàng hôn) có nhiều ảnh nhất, 241 trên 1.023 ảnh. Vì vậy, gán nhãn sunrise cho mọi ảnh kiểm thử, kể cả ảnh trời mưa. Mốc này cho biết có thể đoán đúng bao nhiêu ảnh khi chỉ biết tần suất các lớp. Trong CSV, phương pháp này có mã `majority`.

**Baseline 2 — SVM trước tinh chỉnh**

Đưa ảnh về 128 × 128 pixel, chuyển sang ảnh xám và trích 8.100 đặc trưng HOG. Chuẩn hóa bằng scaler đã học từ tập huấn luyện. Huấn luyện SVM với kernel RBF và giữ C ở giá trị mặc định bằng 1, rồi dùng predict() để gán nhãn cho từng ảnh kiểm thử. Mốc này dùng để đo phần cải thiện khi tinh chỉnh C. Trong CSV, phương pháp này có mã `svm_c1`; mô hình triển khai có mã `svm_web`.

Chạy `python compare_baselines.py` sau khi huấn luyện. Phép so sánh dùng cùng danh sách ảnh, xác minh SHA-256 và đối chiếu từng nhãn của SVM triển khai với lần kiểm thử đã lưu.

| Phương pháp | Số ảnh đúng | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Baseline 1 — Luôn đoán sunrise | 52 / 220 | 23,64% | 7,65% |
| Baseline 2 — SVM, C = 1 | 160 / 220 | 72,73% | 70,80% |
| SVM triển khai — C = 10 | 164 / 220 | 74,55% | 73,34% |

So với Baseline 1, SVM triển khai tăng 50,91 điểm phần trăm accuracy và 65,69 điểm phần trăm Macro F1. So với Baseline 2 (C = 1), SVM sửa được 7 lỗi và làm sai thêm 3 ảnh trên cùng tập test. Kết quả chi tiết nằm trong `outputs/baseline_predictions.csv`.

Có thể thay nhanh kích thước ảnh, thông số HOG, tham số mô hình và seed:

```powershell
python train.py --image-width 160 --image-height 160 --orientations 12 --pixels-per-cell 8 8 --cells-per-block 2 2 --random-state 123 --svm-c 5 --svm-kernel rbf --knn-neighbors 7 --knn-weights distance --tree-depth 18
```

Artifact được ghi đè trong `models/`. `inference_bundle.joblib` được xuất cuối cùng và đổi tên nguyên tử; app chỉ nạp bundle này nên luôn đọc model/scaler/nhãn cùng một phiên bản.

## Chạy hoặc cập nhật Streamlit

```powershell
streamlit run app.py
```

Trong **Nhận diện ảnh**, chọn `cloudy_sample_2.jpg` rồi bấm **Nhận diện thời tiết**. Gói mô hình đi kèm nhận diện nhiều mây với xác suất ước lượng 90,51%. Trang **Tổng quan** hiển thị chỉ số test, tham số và lịch sử. Ứng dụng chỉ cần gói `models/inference_bundle.joblib` để suy luận. Các tệp mô hình đối chứng phục vụ thí nghiệm ngoại tuyến.

Khi app đang mở, chạy lại `python train.py`. Sau khi script kết thúc, nhấn **Tải lại mô hình** trong app; phiên bản mới được nhận qua bundle mới mà không cần dựng lại giao diện. Không dừng quá trình train giữa lúc ghi artifact. Nếu đang chạy nhiều worker Streamlit hoặc muốn cập nhật sạch cho mọi phiên, khởi động lại tiến trình Streamlit sau khi train hoàn tất.
