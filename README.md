# Nhận diện thời tiết qua ảnh bằng Machine Learning

Ứng dụng nhận **một ảnh người dùng tải lên** và phân loại ảnh theo các lớp của bộ Multi-class Weather Dataset: `Cloudy`, `Foggy`, `Rainy`, `Shine`, `Sunrise`. Đây là nhận diện thời tiết trong ảnh, không phải dự báo thời tiết tương lai.

## Ý tưởng và thuật toán

Ứng dụng dùng **Support Vector Machine (SVM)** với kernel RBF — thuật toán machine learning truyền thống, không dùng CNN, mạng nơ-ron hay deep learning.

Ảnh không được đưa nguyên dạng vào SVM. Chương trình tự chạy các bước tiền xử lý và trích xuất đặc trưng trong code:

1. Đọc ảnh, áp dụng hướng xoay EXIF và đổi về RGB.
2. Resize về 128 × 128 pixel.
3. Trích xuất HOG để biểu diễn đường biên và kết cấu của ảnh.
4. Tính histogram màu HSV.
5. Ghép vector đặc trưng HOG và màu, chuẩn hóa bằng `StandardScaler`.
6. SVM học cách phân biệt các lớp và xuất xác suất dự đoán.

Một số lựa chọn khác là k-NN hoặc Random Forest. Với các thuật toán này, ảnh cũng cần được chuyển thành vector đặc trưng trước. Dự án chọn SVM vì phù hợp với tập ảnh có quy mô vừa và vector đặc trưng nhiều chiều.

## Cài đặt

Mở PowerShell tại thư mục dự án rồi chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu môi trường ảo đã được tạo và thư viện cũ đã cài, chỉ cần chạy lại `pip install -r requirements.txt` để cài thêm các thư viện mới.

## Chuẩn bị dữ liệu

Tải và giải nén [Multi-class Weather Dataset trên Kaggle](https://www.kaggle.com/datasets/vijaygiitk/multiclass-weather-dataset). Bộ dữ liệu gốc được đặt trong `data/dataset/` theo thư mục lớp. Chương trình chấp nhận tên lớp viết thường hoặc hoa:

```text
data/dataset/
├── Cloudy/
├── Foggy/
├── Rainy/
├── Shine/
└── Sunrise/
```

Có thể để thư mục con bên trong từng lớp. `alien_test` và `test.csv` không được dùng để huấn luyện.

## Làm sạch dữ liệu

```powershell
python clean_data.py
```

Script kiểm tra ảnh có mở được không, loại ảnh dưới 32 × 32 pixel và bỏ ảnh trùng chính xác. Nếu cùng một ảnh xuất hiện ở nhiều lớp, mọi bản sao đó được loại khỏi bản huấn luyện vì nhãn bị xung đột. Ảnh gốc không bị thay đổi: dữ liệu sạch được sao chép vào `data/cleaned_dataset/`; chi tiết các ảnh bị loại và số lượng trước/sau được ghi tại `reports/cleaning_report.json`. Script không thể tự xác định ảnh bị gắn nhãn sai hoặc ảnh gần giống; các trường hợp đó cần được xem bằng mắt.

## Huấn luyện, kiểm tra và lưu

```powershell
python train.py
```

Chương trình dùng bản sạch `data/cleaned_dataset`, tiền xử lý ảnh, tạo vector đặc trưng, chia dữ liệu phân tầng theo tỉ lệ gần 70% train, 15% validation, 15% test, rồi huấn luyện SVM. Báo cáo test gồm accuracy, macro precision, macro recall, macro F1, classification report và confusion matrix.

Model được lưu tại `models/weather_svm.joblib`; chỉ số tại `reports/evaluation.json`. Hai hình dùng cho phần trực quan hóa và đánh giá được lưu tại `reports/class_distribution.png` và `reports/confusion_matrix.png`.

## Tách bình minh và hoàng hôn (tùy chọn)

Dataset gốc chỉ có một thư mục `Sunrise` và trộn ảnh bình minh/hoàng hôn; model không thể tự biết nhãn nào đúng. Nếu muốn dự đoán hai lớp riêng, chạy công cụ gán nhãn:

```powershell
streamlit run label_sunrise.py --server.port 8502
```

Trong trang mở ra, xem từng ảnh và chọn **Bình minh**, **Hoàng hôn** hoặc **Không chắc**. Lựa chọn được lưu tự động. Ảnh không chắc sẽ không dùng để huấn luyện. Khi đã xem hết, tạo bản dữ liệu mới rồi huấn luyện lại:

```powershell
python train.py --data data/weather_labeled
```

Bộ dữ liệu gốc và bản sạch ban đầu không bị thay đổi. Việc phân biệt chỉ đáng tin khi nhãn do người xem ảnh gán đúng; một số ảnh mặt trời sát chân trời có thể không thể kết luận chỉ từ ảnh.

## Chạy ứng dụng minh họa

```powershell
streamlit run app.py
```

Giao diện chỉ cần người dùng chọn một ảnh. Các bước tiền xử lý và trích xuất đặc trưng tự chạy phía sau, sau đó model đã lưu trả về lớp thời tiết và xác suất. Dừng ứng dụng bằng `Ctrl+C` trong cửa sổ PowerShell.

## Nội dung dự án

| Tệp | Chức năng |
|---|---|
| `app.py` | Giao diện chọn ảnh và hiển thị kết quả |
| `weather_model.py` | Tiền xử lý ảnh, HOG, histogram HSV và dự đoán |
| `train.py` | Phân tích dữ liệu, huấn luyện, đánh giá, lưu model và hình |
| `clean_data.py` | Kiểm tra ảnh và tạo bản dữ liệu sạch không đụng vào ảnh gốc |
| `requirements.txt` | Thư viện cần cài |

## Lưu ý

Dataset và model chưa được tải kèm dự án. Cần tải dữ liệu từ Kaggle và chạy `python train.py` trước lần đầu mở app. Chỉ số thực tế sẽ được tạo sau lần huấn luyện đó; model có thể phân loại sai ảnh khác nguồn hoặc khác kiểu ảnh trong dataset.
