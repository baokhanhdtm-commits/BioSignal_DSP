# Noise Laboratory · Phần mở rộng GD7

## Lý thuyết và công thức
Tạo một nhiễu v rồi cộng y = x + v. Mỗi bộ lọc nhận bản sao cùng y. Với đầu ra z, MSE = mean((x − z)²), SNR = 10 log₁₀(var(x)/MSE). Mức cải thiện là SNR ra trừ SNR vào.

## Luồng
Tham chiếu → chọn dạng và mặt nạ → đặt SNR → cộng nhiễu → sáu bộ lọc → chỉ số dạng sóng và đặc trưng.

## Mã tương ứng
[Ba tệp xử lý](../../src/labs/Noise_Laboratory/README.md) · [Dịch vụ thực nghiệm](../../src/backend/services/noise_service.py) · [Đánh giá đỉnh R và RBP](../../src/backend/evaluation/noise_benchmark.py)

~~~python
from backend.loaders.ecg_loader import load_sample
from backend.services.noise_service import benchmark_noise
from labs.Noise_Laboratory.noise_generation import NoiseConfig
trial, scores = benchmark_noise(load_sample("118e24"), NoiseConfig("powerline", snr_db=10))
print(trial.metrics)
~~~

## Kết quả
[Ca điện lưới ECG](../../research/Noise/results/GD7-ECG-metrics.csv) tăng khoảng 21,70 dB sau chặn dải. Khi thêm trôi nền, thông cao có bù trung bình vẫn giảm khoảng 6,81 dB vì loại cả thành phần tần số thấp vốn có. Tham chiếu là bản ghi trước khi thêm nhiễu. So sánh vùng trong và ngoài khoảng bật bằng RMSE khi đánh giá nhiễu từng đoạn.
