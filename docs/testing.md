# Kiểm thử

Từ thư mục gốc với [dữ liệu đã khôi phục](../data/README.md), chạy lần lượt theo nhu cầu.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -m tests.tools.verify_project
~~~

Lệnh đầu kiểm tra unit, integration và interface. Lệnh thứ hai cần mạng, tải tạm EEG thật và đối chiếu với các bảng trong research. Các module tests.tools.verify_ecg, verify_eeg, verify_features và verify_noise hỗ trợ kiểm tra sâu từng phần.

Để kiểm tra năm trang và bảy CSV, mở website trên cổng 8501. Dùng một môi trường riêng có Playwright và Chromium rồi chạy python tests/tools/verify_browser.py. Đặt biến DSP_PORT nếu dùng cổng khác.

## Bộ nhớ đệm EEG

Khóa lưu phổ trong phiên gồm mã bản ghi, chỉ số epoch, chế độ phân tích, mẫu bắt đầu, độ dài và số mẫu chồng lấn. Khi thay đổi cấu hình, ứng dụng tính phổ mới hoặc dùng lại kết quả đã có của đúng cấu hình.

Chạy python -m pytest tests/interface/test_ui.py -k epoch_cache -q để đối chiếu bảng với phép tính trực tiếp cho cả PSD & RBP và FOOOF. Hai tình huống gồm đổi epoch đầu từ 10 lên 20 giây và đổi chồng lấn ở epoch thứ hai từ 5 về 0 giây (đoạn 5–15 s chuyển thành 10–20 s).
