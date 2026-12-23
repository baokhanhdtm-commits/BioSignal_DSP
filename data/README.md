# Dữ liệu thực hành

Git chỉ giữ hướng dẫn và danh sách SHA256SUMS của 10 tệp đầu vào. Người có quyền sử dụng dữ liệu nhận hai thư mục ECG và metadata qua kênh nội bộ của nhóm. Đặt trực tiếp vào data/ECG và data/metadata, giữ nguyên tên trong SHA256SUMS. Trang chủ cần 118e24.csv và 118e24_ann.csv. Bộ kiểm thử đầy đủ cần cả 10 tệp, gồm participants.tsv.

Kiểm tra tại thư mục gốc sau khi cài môi trường.

~~~powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_loaders.py::test_sample_integrity -q
~~~

EEG mặc định là tín hiệu mô phỏng. Chỉ tải mẫu sub-002 khi chọn trong giao diện hoặc chạy thực nghiệm EEG. Tệp tạm được dọn sau khi đọc. Có thể mở SET cục bộ và FDT cùng thư mục. Không commit dữ liệu tải lên hoặc bảng người tham gia.
