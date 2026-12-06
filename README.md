# Dự báo thời tiết với Machine Learning

Ứng dụng tìm địa điểm, hiển thị dự báo khí tượng và dùng một mô hình **Random Forest Regressor đã huấn luyện** để ước tính nhiệt độ cao nhất ngày mai. Bài toán học máy là hồi quy nhiệt độ theo °C. Dự báo Open-Meteo vẫn được hiển thị để đối chiếu.

## 1. Lý thuyết và thuật toán

Mỗi mẫu học là một cặp ngày liền nhau. Đầu vào gồm thời tiết của ngày hiện tại, mã điều kiện WMO, tọa độ và mùa trong năm; nhãn là nhiệt độ cao nhất của ngày kế tiếp.

Random Forest tạo nhiều cây quyết định trên các mẫu bootstrap và các tập đặc trưng ngẫu nhiên, sau đó lấy trung bình dự đoán. Cách này học được quan hệ phi tuyến giữa nhiệt độ, mưa, gió, mùa và vị trí, đồng thời ít nhạy với thang đo của từng biến. Mô hình có thể kém chính xác ở địa điểm hoặc thời tiết cực đoan chưa được đại diện trong dữ liệu.

## 2. Dữ liệu và phân tích

- `prepare_weather_data.py` tải dữ liệu ngày từ năm 2018 của 20 thành phố thuộc nhiều vùng khí hậu bằng [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api). Tệp dữ liệu được lưu tại `data/weather_forecast_daily.csv`.
- `train_weather_model.py` làm sạch dữ liệu và lưu bộ dữ liệu dùng cho huấn luyện tại `data/clean_data.csv` mỗi lần chạy.
- Biến đầu vào: nhiệt độ cao/thấp, lượng mưa, mã thời tiết WMO, tốc độ gió cao nhất, vĩ độ/kinh độ và ngày trong năm.
- Mục tiêu: `target_temperature_2m_max` — nhiệt độ cao nhất ngày tiếp theo.
- Dữ liệu là tái phân tích ERA5 dạng lưới, không phải phép đo trực tiếp tại từng trạm.
- `train_weather_model.py` tạo biểu đồ phân bố mục tiêu, nhiệt độ trung bình theo thành phố, ma trận tương quan, mức độ quan trọng đặc trưng và biểu đồ dự đoán so với thực tế trong `reports/`.

Tập dữ liệu hiện có 65.120 dòng thô của 20 thành phố, từ 2018-01-01 đến 2026-11-29. Sau xử lý còn 65.100 mẫu; 20 dòng cuối mỗi thành phố không có nhãn ngày kế tiếp nên bị bỏ. Nhiệt độ cao mục tiêu có trung bình 24,68°C, độ lệch chuẩn 8,34°C và khoảng quan sát từ −16,3°C đến 47,3°C.

### Biểu đồ khám phá

![Phân bố nhiệt độ cao và mức trung bình theo thành phố](reports/weather_data_overview.png)

![Ma trận tương quan các biến số](reports/weather_feature_correlation.png)

## 3. Tiền xử lý và ví dụ

Tiền xử lý loại các dòng thiếu giá trị đầu vào hoặc nhãn, sắp xếp theo ngày, đổi `weather_code` thành biến phân loại và one-hot encode. Ngày trong năm được chuyển thành cặp sin/cos để tháng 12 và tháng 1 không bị xem là quá xa nhau. Các biến số không cần chuẩn hóa cho Random Forest.

Ví dụ trên một mẫu lịch sử ở Hà Nội: đầu vào ngày 31/12/2024 có nhiệt độ cao/thấp 22,0/14,1°C, mưa 0 mm, mã WMO 3, gió tối đa 12,2 km/h và tọa độ 21,0285°N, 105,8542°E. Model dự đoán ngày 01/01/2025 đạt 22,9°C; giá trị lịch sử thực tế trong tập là 24,2°C. Đây là một ví dụ đơn lẻ, không thay cho chỉ số đánh giá toàn tập. Ứng dụng dùng dự báo ngày hiện tại từ Open-Meteo làm đầu vào thực tế cho bước này.

## 4. Huấn luyện và đánh giá

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python prepare_weather_data.py
python train_weather_model.py
```

Tập được chia theo **ngày của nhãn dự đoán** để tránh rò rỉ qua ranh giới năm: train có `target_date` trước 2024, validation có `target_date` trong 2024 để chọn cấu hình, test có `target_date` từ năm 2025 trở đi. Script so sánh bốn cấu hình Random Forest trên validation rồi đánh giá cấu hình tốt nhất trên test chưa dùng khi tinh chỉnh.

Các mốc baseline là persistence (nhiệt độ cao ngày mai bằng nhiệt độ cao hôm nay) và dự đoán bằng trung bình tập train. Báo cáo gồm MAE, RMSE, R² và số mẫu test. Kết quả được ghi tại `reports/weather_model_metrics.json`.

Kết quả của lần chạy hiện tại:

| Chỉ số trên tập test (2025-01-01 đến 2026-11-29) | Kết quả |
|---|---:|
| Số mẫu | 13.980 |
| Random Forest — MAE | 1,74 °C |
| Baseline persistence — MAE | 1,90 °C |
| Baseline trung bình — MAE | 6,80 °C |
| Random Forest — RMSE | 2,45 °C |
| Random Forest — R² | 0,918 |

Trên tập validation năm 2024 (MAE 1,63°C), cấu hình tốt nhất là `n_estimators=200`, `min_samples_leaf=5`, `max_features=0.8`, `max_depth=22`. Test MAE thấp hơn baseline persistence khoảng 8,4% trong lần chạy này.

![Mức độ quan trọng của đặc trưng](reports/weather_feature_importance.png)

![Dự đoán so với thực tế trên tập test](reports/weather_test_predictions.png)

Mô hình cuối lưu tại `models/weather_high_model.joblib`. Các biểu đồ phân tích và đánh giá được lưu dưới `reports/`. Chạy lại bước tải dữ liệu để cập nhật tập dữ liệu; sau đó chạy huấn luyện để tạo lại model và báo cáo.

**Giới hạn đánh giá:** tập test kiểm tra các ngày mới hơn ở 20 thành phố đã có trong train; chỉ số này chưa chứng minh độ chính xác tại một thành phố hoàn toàn mới. Trong test, đầu vào lịch sử là dữ liệu ERA5; khi chạy app, đầu vào ngày hiện tại là dự báo từ Open-Meteo nên phân phối có thể khác. Vì vậy MAE test không phải cam kết sai số khi dùng trực tiếp và kết quả ML ở địa điểm mới chỉ nên xem là tham khảo.

## 5. Ứng dụng minh họa

```powershell
streamlit run app.py
```

Nhập tên thành phố, chọn kết quả phù hợp. Ứng dụng lấy dự báo khí tượng, nạp model đã lưu và hiển thị ước tính học máy cho nhiệt độ cao ngày mai cạnh dự báo Open-Meteo. Nếu chưa có model, chạy hai lệnh thu thập và huấn luyện ở trên. Model đã lưu được dùng trực tiếp khi inference, không huấn luyện lại mỗi lần mở trang.

## Cấu trúc chính

| Tệp | Vai trò |
|---|---|
| `prepare_weather_data.py` | Thu thập và tạo bộ dữ liệu đa thành phố |
| `train_weather_model.py` | Làm sạch, lưu `data/clean_data.csv`, EDA, baseline, tinh chỉnh, đánh giá và lưu model |
| `weather_ml.py` | Nạp model đã huấn luyện và chuẩn bị đầu vào dự đoán |
| `app.py` | Ứng dụng Streamlit và hiển thị dự báo |
| `data/weather_forecast_daily.csv` | Dữ liệu lịch sử dùng cho huấn luyện |
| `data/clean_data.csv` | Dữ liệu đã lọc thiếu/vô hạn, chuẩn hóa kiểu mã thời tiết và thêm đặc trưng mùa |
| `models/weather_high_model.joblib` | Random Forest pipeline đã huấn luyện |
| `reports/` | Metrics, feature importance và biểu đồ |

## Lưu ý nguồn dữ liệu

Open-Meteo cung cấp dữ liệu và API cho mục đích phi thương mại/giáo dục theo giấy phép CC BY 4.0; cần ghi nguồn và kiểm tra [điều khoản sử dụng](https://open-meteo.com/en/terms) trước khi triển khai.
