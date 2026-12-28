# ECG – Lọc nhiễu và phát hiện rung nhĩ

**Mục tiêu** – Kiểm tra xem sau khi lọc nhiễu, ứng dụng có nhận đúng thêm ca rung nhĩ và giảm số bản cần xem lại mà vẫn hạn chế báo nhầm.

## Kết quả hiện tại

Ứng dụng đã có bộ lọc để xem tín hiệu. Khi phân loại, mô hình vẫn dùng quy trình xử lý riêng. Thay đổi bộ lọc trên giao diện chưa làm thay đổi kết quả dự đoán.

Đã kiểm tra 1.167 bản ghi từ PhysioNet 2017. Ứng dụng phân loại được 926 bản (79,35%). Còn 241 bản cần xem lại do tín hiệu kém.

| Nhóm thực tế | Số bản | Nhận đúng | Nhận nhầm | Cần xem lại |
|---|---:|---:|---:|---:|
| Rung nhĩ | 152 | 115 | 9 | 28 |
| Bình thường | 1.015 | 792 | 10 | 213 |

Khi thử lọc, theo dõi riêng 9 ca bị bỏ sót và 28 ca rung nhĩ chưa được phân loại. Kiểm tra cả những bản đang được nhận đúng để phát hiện trường hợp lọc làm sai kết quả.

## Kế hoạch 24–25/12

- **24/12 – Thử lọc nhiễu.** Dùng bản gốc làm mốc. Thêm nhiễu ở 4 mức từ nhẹ đến mạnh (24, 12, 6 và 0 dB). Với mỗi mức, so sánh cùng một bản ghi trước và sau khi lọc bằng wavelet.
- **Giữ cố định mô hình** Random Forest và ngưỡng 0,39 để đo riêng tác dụng của bộ lọc. Theo dõi cả những bản vẫn cần xem lại hoặc gặp lỗi khi xử lý.
- **25/12 – Làm demo.** Thêm biểu đồ vào trang Thực nghiệm DSP. Ở mỗi mức nhiễu, hiển thị số ca rung nhĩ nhận đúng, số ca báo nhầm, số ca bỏ sót và số bản cần xem lại trước và sau lọc.
- **Nếu còn thời gian**, so sánh cách chỉ dùng khoảng cách giữa các nhịp với cách dùng đủ 23 đặc trưng hiện tại. Thử thêm thông tin về hình dạng sóng trước đỉnh R.

## Nội dung cần chốt

- Giữ hai nhóm bình thường và rung nhĩ, dùng 4.665 bản để huấn luyện và 1.167 bản để kiểm tra. Ưu tiên hoàn thành phần thử nhiễu và demo trong hai ngày.
- Dữ liệu hiện chia theo bản ghi. Nếu có mã bệnh nhân, kiểm tra trùng người giữa hai tập. Cần notebook gốc để đối chiếu các bước huấn luyện.
