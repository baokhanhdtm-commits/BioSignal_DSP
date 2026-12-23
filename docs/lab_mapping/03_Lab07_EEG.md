# Lab 7 · Phân tích phổ đa kênh

## Lý thuyết và công thức
Welch lấy trung bình các phổ công suất cửa sổ. RBP của dải B là tổng PSD trong B chia tổng PSD một phía. Cách LAB 7 giữ cả hai biên nên bin chung có thể được đếm ở hai dải. FOOOF chế độ fixed ước lượng nền trong miền log₁₀ theo offset − exponent × log₁₀(f) và các đỉnh dao động.

## Hai nhánh xử lý
SET/FDT → bản ghi hoặc epoch → Welch SciPy toàn phổ → RBP cho 5 dải.

Cùng đoạn EEG → Welch MNE → FOOOF → offset, số mũ, tần số, độ cao và độ rộng đỉnh Alpha. Không có đỉnh phù hợp thì để trống đặc trưng Alpha.

## Code và cell
[Tra cứu theo cell](../../src/labs/Lab07_EEG/README.md) · [Dịch vụ EEG](../../src/backend/services/eeg_service.py) · [Chương trình FOOOF](../../research/EEG/run_fooof.py)

~~~python
from backend.loaders.eeg_loader import load_eeg_set
from backend.loaders.google_drive import lab7_sample
from labs.Lab07_EEG.epoching import create_epochs
from backend.services.eeg_service import spectrum
with lab7_sample() as path:
    r = load_eeg_set(path, units="µV")
ep = create_epochs(r, duration=None)
_, rbp = spectrum(ep, 0, "PSD & RBP")
_, fit = spectrum(ep, 0, "FOOOF")
~~~

## Phân tích
Trên sub-002, 396.550 mẫu, cửa sổ 5.000 mẫu và bước 2.500 mẫu cho 157 epoch đầy đủ. Đoạn code trên chọn toàn bản ghi để đối chiếu GD6. Với Cz, đỉnh Alpha khoảng 8,96 Hz, R² khoảng 0,997. Không đồng nhất kết quả toàn chuỗi với epoch đầu. [Bảng RBP](../../research/EEG/results/GD6-RBP-lab.csv) và [FOOOF](../../research/EEG/results/GD6-FOOOF.csv) có 19 hàng kênh. Mỗi phương pháp có 95 giá trị, thứ tự trải vector khác nhau.
