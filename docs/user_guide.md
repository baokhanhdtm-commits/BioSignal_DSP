# Dùng website BioSignal DSP

[Khởi động](installation.md)

## Các trang


1. [Tổng quan](http://127.0.0.1:8501/) hiển thị đầu bản ghi hiện tại. Dùng thanh bên để chuyển trang trong cùng phiên.
2. [ECG](http://127.0.0.1:8501/ecg) mở 118e24. Thử đổi bộ dò, kéo thanh thời gian và bật chồng tín hiệu gốc trong Tùy chỉnh. Biểu đồ RR theo cửa sổ. Thống kê và CSV dùng toàn bản ghi. Chấm xanh trên đồ thị chính là vị trí bộ dò trả về. Đồ thị PQRST dùng nhịp hợp lệ gần tâm cửa sổ, đã tinh chỉnh cực trị theo GD4. Chỉ số LAB 6 phục vụ thực hành.
3. [EEG](http://127.0.0.1:8501/eeg) mở tín hiệu mô phỏng 3 kênh, 60 giây, seed 42. Nhấn nút vàng và chọn Tải sub-002 từ Drive để dùng bản ghi 19 kênh. Tệp được xác minh và dọn khỏi thư mục tạm sau khi đọc. Chọn kênh, độ dài epoch, chồng lấn và số thứ tự. Đồ thị đa kênh cho chọn tối đa 6 đường, tách biệt với kênh phân tích. CSV xuất kết quả mọi kênh của epoch và chế độ đang chọn. Muốn đối chiếu GD6, chọn Toàn bộ và Cz.
4. [So sánh](http://127.0.0.1:8501/compare) dùng 4 ECG có nhãn cố định, 3 bộ dò, trước và sau lọc. Thay dung sai để tính lại. Chế độ EEG so sánh Welch SciPy, NeuroDSP, MNE trên cùng kênh của bản ghi hiện tại.
5. [Thực nghiệm](http://127.0.0.1:8501/noise) dùng ECG hoặc EEG đã chọn. Thử điện lưới 50 Hz và SNR 10 dB trên 118e24 với lọc chặn dải. Mức cải thiện dự kiến khoảng 21,70 dB. Chọn Từng đoạn để nhập khoảng theo giây và đánh giá cả vùng ngoài. CSV gồm các vùng và đặc trưng toàn chuỗi.

Kéo trên đồ thị Plotly để phóng to, chọn Pan để dịch và nhấp đúp để đặt lại. Nhãn dữ liệu mô phỏng chỉ áp dụng cho mẫu EEG tạo tại chỗ. Dùng tệp tin cậy. CSV ECG một cột số không tiêu đề, MAT chứa vector val, SET liên tục kèm FDT cùng tên nếu cần. Chọn đúng tần số lấy mẫu ECG khi tải tệp cá nhân. Bản ghi đã chọn lưu trong RAM của phiên, tải lại trình duyệt có thể tạo phiên mới.


[Ảnh trang ECG](screenshots/GD8-ecg.png) · [EEG](screenshots/GD8-eeg.png) · [So sánh](screenshots/GD8-compare.png) · [Thực nghiệm](screenshots/GD8-noise.png) · [Kiểm thử cache EEG](testing.md)
