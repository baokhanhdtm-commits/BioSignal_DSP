# Dùng website BioSignal DSP

[Khởi động trên Windows](installation.md) · [Mở ứng dụng cục bộ](http://127.0.0.1:8501/)

## Thử nhanh trong phiên mới

1. **Tổng quan** bắt đầu với bốn bộ đếm bằng 0. Dùng thanh bên để giữ cùng phiên. Tải lại trang có thể làm mất các bản đã nhập.
2. Vào **Quản lý dữ liệu → Mẫu tham khảo**. Chọn **ECG mô phỏng · 300 Hz**, nhấn **Thêm mẫu vào phiên** rồi **Phân tích** ở dòng tương ứng. Chọn mẫu EEG mô phỏng 19 kênh để thử luồng EEG.
3. Với tệp riêng, chọn **Tải từ máy tính**, chọn cùng lúc MAT và HEA trùng tên gốc hoặc SET và FDT nếu EEG lưu ngoài. Bấm **Nhập**, xem trước rồi chọn **Phân tích**. Với MAT rời hay CSV một cột, khai báo tần số và đơn vị đúng. [Giới hạn tải tệp và bộ nhớ](GD22_1_2.md).
4. Khi chất lượng đạt, nhấn **Chạy phân tích tự động**. Nếu nút bị khóa, xem lý do ở phần chất lượng. Điểm RF và SVM phục vụ thực hành, chưa hiệu chuẩn thành xác suất bệnh. Mẫu mô phỏng dùng để thử thao tác.

## Đọc kết quả

- **Phân tích ECG** hiển thị đỉnh R, khoảng RR, BPM và PQRST. Thẻ **Tiền xử lý** thay đổi đồ thị và thống kê DSP. Mô hình Random Forest lấy tín hiệu gốc một kênh 300 Hz, đơn vị mV, rồi xử lý riêng. Xem 23 biến ở **Đặc trưng**. Điểm từ 0,39 cho nhãn AF, thấp hơn cho N. Mẫu Lab 118e24 ở 360 Hz dùng cho DSP.
- **Phân tích EEG** cho chọn điện cực, độ dài epoch, chồng lấn và chế độ xem phổ. SVM dùng toàn bộ bản ghi 19 kênh 500 Hz, cửa sổ 10 giây và bước 5 giây. Để thử dữ liệu thật khi có mạng, mở **Quản lý dữ liệu → Google Drive → Tải sub-002 từ Drive**.
- **So sánh thuật toán** đối chiếu ba bộ dò đỉnh R trước và sau lọc trên bốn bản ghi có chú thích. F1 ở đây đánh giá vị trí đỉnh R. Phần EEG so sánh Welch của SciPy, NeuroDSP và MNE.
- **Thực nghiệm DSP** có hai chế độ. **Thử trên một bản ghi** cho chọn tín hiệu, dạng nhiễu, mức SNR và phạm vi rồi so sánh đáp ứng của các bộ lọc. **Benchmark rung nhĩ** mở bảng kết quả ngoại tuyến trên 1.167 bản PhysioNet 2017. Chọn 24, 12, 6 hoặc 0 dB để so trước và sau wavelet db4, xem số bản được phân loại, cần xem lại và lỗi.

Kéo để phóng to đồ thị Plotly, nhấp đúp để đặt lại. Dùng nút tải CSV để lưu kết quả trước khi kết thúc phiên. [Điều kiện kiểm tra chất lượng](GD22_3.md) · [Kiểm thử](testing.md)
