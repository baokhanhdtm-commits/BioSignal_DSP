# Tra cứu thuật toán

Cell tính từ 1, kể cả Markdown. Cột nguồn chỉ vị trí đối chiếu, bao gồm các hàm hỗ trợ viết cho ứng dụng. FFT độc lập là tiện ích dùng chung. Trang EEG tính Welch. Phần nhiễu là mở rộng GD7.

| Mã nguồn | Lab · Cell | Hàm | Chức năng |
|---|---|---|---|
| [signal.py](../../src/labs/DSP_Core/signal.py) | 6 · 10, 13 | `build_time_axis` | Các đồ thị |
| [fft.py](../../src/labs/DSP_Core/fft.py) | 7 · 7, 10, 21 | `compute_fft`, `compute_welch_psd` | PSD, so sánh Welch |
| [filters.py](../../src/labs/DSP_Core/filters.py) | 6 · 19, 36 | `design_butterworth`, `apply_zero_phase_filter`, `compute_filter_response`, `filter_signal` | Tiền xử lý và bộ dò |
| [wavelet.py](../../src/labs/DSP_Core/wavelet.py) | 6 · 26, 29, 38 | `wavelet_decompose`, `wavelet_reconstruct`, `wavelet_denoise` | Wavelet |
| [preprocessing.py](../../src/labs/Lab06_ECG/preprocessing.py) | 6 · 19, 21, 26, 29 | `bandstop_filter_50hz`, `remove_baseline_heartpy`, `preprocess_ecg` | Bộ lọc ECG |
| [rpeak_threshold.py](../../src/labs/Lab06_ECG/rpeak_threshold.py) | 6 · 33 | `detect_r_threshold` | Ngưỡng |
| [rpeak_pan_tompkins.py](../../src/labs/Lab06_ECG/rpeak_pan_tompkins.py) | 6 · 36 | `detect_r_pan_tompkins` | Pan–Tompkins |
| [rpeak_wavelet.py](../../src/labs/Lab06_ECG/rpeak_wavelet.py) | 6 · 38 | `detect_r_wavelet` | Wavelet |
| [_peaks.py](../../src/labs/Lab06_ECG/_peaks.py) | 6 · 33, 36, 38 | `_input`, `_result`, `_energy_peaks` | Ba bộ dò |
| [rr_bpm.py](../../src/labs/Lab06_ECG/rr_bpm.py) | 6 · 45, 48 | `calculate_rr_bpm` | Đồ thị RR |
| [abnormality.py](../../src/labs/Lab06_ECG/abnormality.py) | 6 · 48 | `evaluate_rr_rules` | Cảnh báo |
| [pqrst.py](../../src/labs/Lab06_ECG/pqrst.py) | 6 · 52, 55, 58 | `extract_beat_segments`, `extract_pqrst` | Nhịp phóng to |
| [epoching.py](../../src/labs/Lab07_EEG/epoching.py) | 7 · 6, 10 | `create_epochs` | Epoch |
| [welch_psd.py](../../src/labs/Lab07_EEG/welch_psd.py) | 7 · 7, 10, 21 | `compute_channel_psd` | PSD và So sánh |
| [relative_band_power.py](../../src/labs/Lab07_EEG/relative_band_power.py) | 7 · 10–13 | `compute_relative_band_power`, `extract_rbp_features_per_channel` | RBP |
| [fooof.py](../../src/labs/Lab07_EEG/fooof.py) | 7 · 21, 23, 25 | `extract_alpha_peak`, `fit_spectral_model` | FOOOF |
| [feature_extraction.py](../../src/labs/Lab07_EEG/feature_extraction.py) | 7 · 25 | `extract_channel_features` | Xuất CSV |
| [_spectral.py](../../src/labs/Lab07_EEG/_spectral.py) | 7 · 10, 21 | `spectral_axes` | RBP và FOOOF |
| [noise_generation.py](../../src/labs/Noise_Laboratory/noise_generation.py) | BTL · GD7 | `finite`, `envelope`, `generate_noise` | Loại nhiễu |
| [noise_mixing.py](../../src/labs/Noise_Laboratory/noise_mixing.py) | BTL · GD7 | `mix_noise` | Mức nhiễu |
| [noise_filtering.py](../../src/labs/Noise_Laboratory/noise_filtering.py) | BTL · GD7 | `filter_bank`, `run_experiment` | Thực nghiệm DSP |
| [peak_metrics.py](../../src/backend/evaluation/peak_metrics.py) | 6 · 41 | evaluate_r_peaks | Ghép nhãn và tính F1 |
| [eeg_loader.py](../../src/backend/loaders/eeg_loader.py) | 7 · 6 | load_eeg_set | Đọc SET/FDT |

## GD20

- src/labs/Lab06_ECG/ml_features.py — GD14 V1, 23 biến ECG.
- src/labs/Lab07_EEG/ml_features.py — GD17, Welch và 19 cờ Alpha.
