# Lab06_ECG

[Giải thích và phân tích](../../../docs/lab_mapping/02_Lab06_ECG.md)

| Tệp | Cell hoặc giai đoạn | Mục đích | Website |
|---|---|---|---|
| [preprocessing.py](preprocessing.py) | 19, 21, 26, 29 | Chặn dải, khử trôi nền, lọc Wavelet | Bộ lọc ECG |
| [rpeak_threshold.py](rpeak_threshold.py) | 33 | Phát hiện R bằng ngưỡng biên độ | Ngưỡng |
| [rpeak_pan_tompkins.py](rpeak_pan_tompkins.py) | 36 | Pan–Tompkins giản lược | Pan–Tompkins |
| [rpeak_wavelet.py](rpeak_wavelet.py) | 38 | Tái tạo D3 và D4 để tìm R | Wavelet |
| [_peaks.py](_peaks.py) | 33, 36, 38 | Dùng chung kiểm tra, căn đỉnh và trả kết quả | Ba bộ dò |
| [rr_bpm.py](rr_bpm.py) | 45, 48 | Tính khoảng RR và nhịp trung bình | Đồ thị RR |
| [abnormality.py](abnormality.py) | 48 | Đánh dấu theo quy tắc thực hành | Cảnh báo |
| [pqrst.py](pqrst.py) | 52, 55, 58 | Tìm cực trị theo cửa sổ | Nhịp phóng to |
