# Kiến trúc ứng dụng

Streamlit chạy một ứng dụng Python tại localhost. run_app.bat gọi [main.py](../src/app/main.py), nạp CSS, tạo thanh bên và chạy trang đã chọn. Các trang gọi trực tiếp hàm Python.

| Vị trí | Trách nhiệm |
|---|---|
| src/app | Giao diện, trạng thái phiên, biểu đồ và tải CSV |
| src/backend | Đọc dữ liệu, kiểm tra, điều phối và đánh giá |
| src/labs | Hàm xử lý tín hiệu dùng chung |
| research | Thực nghiệm độc lập và bảng đối chiếu theo chủ đề |
| data | Đầu vào và mã kiểm tra |
| tests | Kiểm thử độc lập, tích hợp, giao diện và công cụ đối chiếu |
| docs | Hướng dẫn, sơ đồ ánh xạ và ảnh chụp |
| .streamlit | Chủ đề màu sắc và cấu hình localhost |

Bản ghi đi từ loader vào SignalRecord, có mảng kênh × mẫu, tần số lấy mẫu và nhãn nếu có. Trang giữ bản ghi theo phiên, gọi service rồi dựng Plotly và DataFrame. Labs dùng chung models, validation và một số hàm đánh giá của backend. Labs độc lập với Streamlit.

Ví dụ khi đổi bộ dò R, [trang ECG](../src/app/pages/ecg.py) gửi cấu hình tới [service](../src/backend/services/ecg_service.py). Service lọc, dò R và trích PQRST. Trang tiếp tục tính RR và đối chiếu nhãn. Kéo vùng quan sát chỉ thay đổi lát cắt hiển thị.

Dự án dùng cài đặt editable để các import app, backend và labs trỏ về src. Chạy module research và tests từ thư mục gốc.
