# DSP Core · Từ mẫu đến phổ

## Nguyên lý và công thức
Mẫu n ở thời điểm n/fs. Với N mẫu, khoảng cách bin là fs/N. Phổ một phía của tín hiệu thực gộp hai phía liên hợp, riêng DC và Nyquist không nhân đôi khi chuẩn hóa biên độ. Welch chia đoạn, áp cửa sổ và lấy trung bình phổ công suất. Đây là hai đại lượng khác đơn vị.

## Luồng
Mẫu điện áp → trục thời gian → lọc theo mục tiêu → phổ hoặc hệ số Wavelet → phân tích.

## Mã áp dụng
[signal.py](../../src/labs/DSP_Core/signal.py) tạo trục dùng chung. [fft.py](../../src/labs/DSP_Core/fft.py) có compute_fft và compute_welch_psd. Trang EEG dùng Welch. [filters.py](../../src/labs/DSP_Core/filters.py) dùng SOS hai chiều, độ lợi tổng là |H|². [wavelet.py](../../src/labs/DSP_Core/wavelet.py) xử lý DWT, ngưỡng và IDWT.

~~~python
from backend.loaders.ecg_loader import load_sample
from labs.DSP_Core.fft import compute_fft
r = load_sample("118e24")
fft = compute_fft(r.data[0], r.fs)
~~~

## Đọc kết quả
Với 43.200 mẫu ở 360 Hz, thời lượng là 120 s, khoảng cách bin toàn chuỗi là 0,00833 Hz. Đây là phép tính từ kích thước dữ liệu. [Đồ thị GD2](../../research/ECG/results/GD2-118e00.png) minh họa các tầng lọc trên bản ghi khác là 118e00.
