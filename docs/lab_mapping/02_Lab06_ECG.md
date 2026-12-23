# Lab 6 · Từ ECG đến RR và PQRST

## Lý thuyết và công thức
Bộ dò ngưỡng tìm cực đại vượt mức tính từ trung vị và phân vị 99,5. Pan–Tompkins của Lab dùng đạo hàm, bình phương và trung bình trượt. Bộ dò Wavelet dùng năng lượng D3 + D4. Cả hai phương pháp năng lượng đều căn lại vị trí ứng viên trong cửa sổ cục bộ.

RRᵢ = (Rᵢ − Rᵢ₋₁)/fs. BPM tức thời = 60/RRᵢ. BPM toàn bản ghi = 60/mean(RR).

## Luồng áp dụng

ECG → lọc 45–55 Hz, HeartPy, Wavelet → chọn một bộ dò → vị trí R → RR và cờ thực hành. Nhánh thứ hai kết hợp R với ECG đã lọc để tìm P, Q, S và T.

## Mã tương ứng
[Danh sách cell và tệp](../../src/labs/Lab06_ECG/README.md) · [Dịch vụ ECG](../../src/backend/services/ecg_service.py) · [Chạy ba bộ dò](../../research/ECG/run_rpeak_detection.py)

~~~python
from backend.loaders.ecg_loader import load_sample
from labs.Lab06_ECG.preprocessing import preprocess_ecg
from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from labs.Lab06_ECG.rr_bpm import calculate_rr_bpm
r = load_sample("118e24")
y = preprocess_ecg(r.data[0], r.fs).filtered
idx = detect_r_pan_tompkins(y, r.fs).indices
rr = calculate_rr_bpm(idx, r.fs)
~~~

## Kết quả và giới hạn
Trên 118e24, 167 đỉnh cho 166 khoảng và khoảng 83,61 BPM. [Bảng 24 cấu hình](../../research/ECG/results/GD3-benchmark.csv) cho thấy kết quả thay đổi theo độ nhiễu. Khoảng ghép ±50 ms tương ứng ±18 mẫu. Vị trí R sau tinh chỉnh PQRST có thể khác đỉnh bộ dò trả về. Cờ LAB 6 là quy tắc thực hành, không dùng để kết luận lâm sàng.
