# Rà soát BioSignal DSP và đề cương 24–25/12

**Hà Huy Anh Kiệt · gửi Khánh duyệt · 24/12/2026 · mốc `c97e77c`**

**Tóm tắt để Khánh duyệt**

- Trong hai ngày 24–25/12, Kiệt đề xuất tập trung vào điện tim (ECG).
- Trên 1.167 bản ghi thật, ứng dụng trả nhãn cho 926 bản và giữ 241 bản để xem lại.
- Trong 152 bản rung nhĩ, ứng dụng nhận đúng 115, bỏ sót 9 và giữ lại 28.
- Trong 1.015 bản bình thường, ứng dụng báo nhầm 10 bản là rung nhĩ.
- Giữ mô hình hiện tại, so cùng bản ghi trước và sau lọc ở bốn mức nhiễu.
- Demo sẽ cho thấy số ca nhận đúng, báo nhầm và cần xem lại thay đổi thế nào.
- Nhờ Khánh xác nhận bộ dữ liệu và phạm vi demo để Kiệt bắt đầu.

## 1. Hiện trạng và bằng chứng

**Tự chạy trên Windows.** [run_app.bat](../run_app.bat) đặt đường dẫn trong dấu nháy. Tôi chạy cùng entry point ở chế độ headless từ thư mục có dấu cách bằng `.venv\Scripts\python.exe` 3.13.11 x64.

| Lệnh sau tên Python | Kết quả |
|---|---|
| `-m pip check` và `-m pytest -q -rs` | Dependency hợp lệ. 402 đạt, 0 bỏ qua, 2 cảnh báo FOOOF và HeartPy. |
| `-X utf8 -m streamlit run src/app/main.py --server.headless=true` | Health HTTP 200. AppTest mở đủ 6 trang, không gặp lỗi. |

[main.py](../src/app/main.py) có Tổng quan, Phân tích ECG, Phân tích EEG, So sánh thuật toán, Thực nghiệm DSP và **Quản lý dữ liệu**. Đã chạy 1.167 bản qua backend. Với AppTest, tôi nhập từng cặp MAT/HEA thật từ `training2017.zip` vào trang ECG. A00002 trả bình thường, A00005 trả rung nhĩ, điểm đều khớp GD16 và có nút tải kết quả. A00217 có SQI 0,182, nút phân loại bị khóa và kết quả để trống. Đây là kiểm tra giao diện tự động trong Python.

**Phần dùng lại.** [ECG service](../src/backend/services/ecg_service.py) có lọc chặn 45–55 Hz, khử trôi nền, wavelet, ba cách dò R và PQRST. [Thực nghiệm DSP](../src/backend/evaluation/noise_benchmark.py) đo lệch đỉnh R và công suất tương đối EEG. Trang ECG/EEG [kiểm tra chất lượng](../src/backend/services/signal_quality.py) trước [suy luận](../src/backend/services/ml_service.py), kiểm SHA và thứ tự biến. [ML dùng cấu hình cố định](GD21.md) độc lập với bộ lọc khảo sát.

**Drive.** Split `7592f7489416` ở `01_Datasets`, ECG V1/V2 và EEG GD17/17.5 ở `03_Features`, EEG GD19 ở `04_Models`, kết quả GD14–19 và ECG GD16 ở `05_Results`. Chưa thấy notebook huấn luyện trong `02_Notebooks` hoặc [research](../research/README.md). Tôi tính lại chỉ số, chưa huấn luyện lại.

**ECG.** 8.528 nhãn PhysioNet 2017 khớp `REFERENCE-v3.csv`. Loại hai bản N trùng, 2.415 bản rối loạn nhịp khác và 279 bản nhiễu. Tập huấn luyện có 4.059 bình thường (N) + 606 AF (A), tập test có 1.015 N + 152 A. Thiếu ID bệnh nhân nên chỉ xác minh tách theo bản ghi.

[ML ECG](../src/labs/Lab06_ECG/ml_features.py) dùng một kênh 300 Hz, lọc 0,5–40 Hz và 23 biến gồm 10 RR, 7 hình thái/Poincaré, 6 phổ. GD15 so hồi quy logistic với Random Forest (RF). Theo `summary.json` của GD15_5, mỗi fold chọn ngưỡng bằng kiểm định chéo nội bộ, F1 gộp các fold ngoài đạt 0,8783. GD16 dùng RF 300 cây, ngưỡng 0,39. Trung vị bù thiếu khớp train. Chưa đủ mã để xác minh từng lần fit theo fold.

| Tự kiểm tra, lớp dương AF | Số bản | Đúng N / FP / FN / đúng AF | Độ nhạy | Độ đặc hiệu | F1 AF |
|---|---:|---:|---:|---:|---:|
| V1, khớp toàn bộ `test_predictions.csv` của GD16 | 1.167 | 998 / 17 / 16 / 136 | 89,47% | 98,33% | 0,8918 |
| MAT/HEA, chỉ bản qua kiểm tra | 926 | 792 / 10 / 9 / 115 | 92,74% | 98,75% | 0,9237 |

Đọc đủ 1.167 cặp, **79,35% được trả nhãn**. 213 N và 28 A có chỉ số chất lượng (SQI) dưới 0,80. F1 cao hơn trên nhóm được chọn chưa chứng minh mô hình tốt hơn. F1 test gần F1 ngoài fold, chưa thấy chênh lệch lớn gợi ý quá khớp. Độ nhạy trên toàn tập test vẫn dưới mục tiêu 90%.

**EEG đã kiểm tra ở lượt trước.** Cả 88 tín hiệu SET khớp hash manifest. Theo `participants.tsv` của ds004504, dùng 36 Alzheimer và 29 đối chứng, loại 23 FTD. [ML EEG](../src/labs/Lab07_EEG/ml_features.py) gộp phổ Welch của các đoạn 10 giây, bước 5 giây, lấy 19 cờ Alpha từ FOOOF theo người.

- `protocol.json` của GD18_5 quy định 5 fold ngoài × 4 fold trong theo người, bù trung vị, bỏ biến hằng và chuẩn hóa trên train. Tính lại từ `oof.csv` (rep 0), chọn giữa bốn cấu hình đạt balanced accuracy **0,7716**, F1 **0,7826**. Riêng AlphaFlags19 + SVM RBF đạt **0,8166** và **0,8286**. GD19 học trên cả 65 người. Chỉ 39 mẫu cờ khác nhau, cùng nhóm đã dùng sàng lọc mô hình. Kết quả có thể lạc quan, chưa có tập độc lập để kết luận quá khớp.
- [GD20](GD20.md) báo khớp 1.235 cờ từ phổ lưu sẵn. Tự chạy từ SET khớp **1.233/1.235**. T5 ở `sub-001` và Fp1 ở `sub-004` đổi 0 → 1, khiến số người cần xem lại giảm từ 9 xuống 7. Dùng lại hai phổ GD17 cho đúng cờ cũ dù độ lệch phổ tối đa chỉ 1,14 × 10⁻¹³. Cần kiểm tra độ ổn định của bước khớp đỉnh.

## 2. Phần Kiệt bổ sung từ Lab 6 và 7

- **Lab 6, trang 27–28, 35–39.** Dùng bốn mức nhiễu và thử độ ổn định đoạn PQ từ −300 đến −50 ms trước R, quy đổi theo 300 Hz. F1 dò R và mẫu ngoại tâm thu nhĩ A00027 không chứng minh hiệu quả phát hiện AF.
- **Lab 7, trang 24–26.** So sánh công suất tương đối từng dải (RBP) với Alpha từ FOOOF. Kết quả MLP chia 70/30 cũ chỉ dùng tham khảo vì khác phép chia.

## 3. ECG/AFib ưu tiên trong hai ngày

1. **Đo nhiễu trước.** Giữ RF và ngưỡng GD16. Dùng cùng bản gốc, seed 42, thêm nhiễu Gaussian ở 24/12/6/0 dB bằng `Noise_Laboratory`. So từng cặp bật/tắt khử nhiễu wavelet trước bộ lọc ML cố định. Ghi cả lỗi trích xuất.
2. **Tách tác dụng của đặc trưng.** Trên 5 fold train, so RF chỉ dùng RR với đủ 23 biến, thêm PQ nếu đủ nhịp và thời gian. Giữ mọi biến thể cùng bản trong một nhóm. Chỉ học bù thiếu, chuẩn hóa, chọn biến và chỉnh ngưỡng trong train của từng vòng. Test đã xem chỉ dùng mô tả.
3. **Demo.** Trên trang Thực nghiệm DSP, đọc CSV kết quả, vẽ tỷ lệ trả nhãn theo lớp và số AF nhận đúng trên tổng AF, số báo nhầm và số cần xem lại theo mức nhiễu. So độ nhạy, đặc hiệu, F1 và balanced accuracy trên cùng nhóm đủ điều kiện ở hai nhánh. Giữ trạng thái cần xem lại và cảnh báo mục đích học tập. Chưa có số đo AF theo SNR hay lợi ích của PQ.

## 4. EEG/Alzheimer sau ECG

Để dành cho giai đoạn sau. Có thể tái lập chênh lệch bằng cách chạy `eeg_features` từ SET của sub-001 và sub-004, rồi so với `alpha_flags` từ phổ GD17. Sai lệch phổ rất nhỏ vẫn làm đổi cờ Alpha ở hai ca này. Nguyên nhân sai lệch còn cần kiểm tra.

[verify_gd20.py](../research/verify_gd20.py) còn tra `record_id` dạng `sub-002_task-eyesclosed_eeg` trong bảng dùng `sub-002`. Khi kiểm tra SET, cần đối chiếu `metadata["participant_id"]` với manifest. Tôi kiểm tra trực tiếp bằng CSV, SET và hai tệp NPZ vì thiếu bốn ZIP đúng tên mà script yêu cầu.

## 5. Lịch và phân công đề xuất

| Mốc | Kiệt | Khánh |
|---|---|---|
| 24/12 | Gửi bằng chứng và đề cương | Chốt dữ liệu, ưu tiên và phạm vi |
| 24/12 sau duyệt | Chạy thử nhiễu, khóa cấu hình, chạy theo lô | Xác nhận pipeline gốc và vị trí hiển thị |
| 25/12 | Tổng hợp đồ thị, so nhóm biến ECG nếu kịp | Rà demo, chạy hồi quy 6 trang, cùng chốt báo cáo |

**Nhờ Khánh chốt ba điểm**

- Dùng PhysioNet 2017 với hai nhóm bình thường và rung nhĩ, giữ cách chia hiện tại chứ?
- Trong hai ngày, ưu tiên demo nhiễu ECG và tỷ lệ trả nhãn, chỉ thêm PQ nếu kịp chứ?
- Khánh có thêm mã bệnh nhân hoặc notebook huấn luyện để Kiệt đối chiếu không?
