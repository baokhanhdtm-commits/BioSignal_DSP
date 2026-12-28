# BioSignal DSP

Ứng dụng Streamlit phục vụ thực hành xử lý tín hiệu sinh học. Nhóm dùng cùng các hàm Python để phân tích ECG, EEG trên web và tái lập kết quả bằng dòng lệnh. Các chỉ số phục vụ học tập.

Trong phiên mới, vào **Quản lý dữ liệu → Mẫu tham khảo → Thêm mẫu vào phiên → Phân tích** để thử nhanh. Cũng có thể tải cặp ECG MAT/HEA hoặc EEG SET kèm FDT nếu cần.

## Chạy trên Windows

1. Mở PowerShell tại thư mục chứa run_app.bat. Dùng Python 3.13 x64.
2. [Khôi phục dữ liệu nội bộ](data/README.md) trước khi mở web. Bản nguồn Git không kèm ECG gốc và bảng người tham gia.
3. Cài môi trường một lần trên từng máy.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -e .
.\.venv\Scripts\python.exe -m pip check
.\run_app.bat
~~~

Lần sau chỉ cần mở run_app.bat và truy cập [website cục bộ](http://127.0.0.1:8501). [Cài đặt chi tiết](docs/installation.md) · [Hướng dẫn sử dụng](docs/user_guide.md)

## Từ mã nguồn đến kết quả

| Trang | Nội dung | Điểm bắt đầu |
|---|---|---|
| Tổng quan | Nhập tệp, xem thống kê phiên | [overview.py](src/app/pages/overview.py) |
| Quản lý dữ liệu | Chọn mẫu, kiểm tra chất lượng và mở bản ghi | [library.py](src/app/pages/library.py) |
| ECG | Tiền xử lý, đỉnh R, RR, BPM, PQRST và phân loại N/AF | [Lab 6](src/labs/Lab06_ECG/README.md) |
| EEG | Epoch, Welch, RBP, FOOOF và phân loại A/C | [Lab 7](src/labs/Lab07_EEG/README.md) |
| So sánh | 24 cấu hình ECG và ba cấu hình Welch | [comparison.py](src/app/pages/comparison.py) |
| Thực nghiệm | Bốn loại nhiễu và sáu bộ lọc | [Noise Laboratory](src/labs/Noise_Laboratory/README.md) |

## Phân công và tài liệu

Thành viên phụ trách ECG hoặc EEG có thể làm theo từng chức năng từ src/labs qua src/backend đến src/app. Ghi người phụ trách trong từng Pull Request. [Cách cộng tác](CONTRIBUTING.md)

- [Kiến trúc](docs/architecture.md) · [Thuật toán](docs/algorithms.md) · [Bảng tra cứu cell](docs/lab_mapping/05_Algorithm_Mapping.md)
- [Tám thực nghiệm](research/README.md) · [Kiểm thử](docs/testing.md) · [Dữ liệu](data/README.md)
- [Bài đọc ECG tương tác](docs/tutorials/Lab06_ECG.html) có thể mở trực tiếp bằng trình duyệt sau khi tải về.

[Điều kiện phân loại ECG và EEG](docs/GD22_3.md) · [Kiểm tra kết quả khi đổi epoch EEG](docs/testing.md)
