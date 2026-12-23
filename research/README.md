# Chạy độc lập từ thư mục gốc

Mỗi lệnh chạy riêng, không cần mở Streamlit. Bốn thí nghiệm ECG và thí nghiệm nhiễu mặc định dùng 118e24, có thể thêm --record 118e00. Ba lệnh EEG dùng mẫu Drive đã xác minh, có thể thêm --eeg "D:\du_lieu\ten.set" để dùng tệp cục bộ.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -m research.ECG.run_pqrst
.\.venv\Scripts\python.exe -X utf8 -m research.ECG.run_preprocessing
.\.venv\Scripts\python.exe -X utf8 -m research.ECG.run_rpeak_detection
.\.venv\Scripts\python.exe -X utf8 -m research.ECG.run_rr_bpm
.\.venv\Scripts\python.exe -X utf8 -m research.EEG.run_fooof
.\.venv\Scripts\python.exe -X utf8 -m research.EEG.run_rbp
.\.venv\Scripts\python.exe -X utf8 -m research.EEG.run_welch_psd
.\.venv\Scripts\python.exe -X utf8 -m research.Noise.run_noise_benchmark
~~~

Mỗi lần chạy ghi đè CSV và PNG cùng tên trong research/ECG/results/rerun, research/EEG/results/rerun hoặc research/Noise/results/rerun. Bảng gốc dùng cho kiểm thử đặt ở cấp trên. RBP độc lập lưu tỷ lệ 0–1, CSV của website lưu phần trăm. Thí nghiệm ECG dùng cấu hình website GD8. 