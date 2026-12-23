"""Chạy bằng python -m backend.evaluation.ecg_benchmark từ thư mục project."""
from statistics import median

import pandas as pd

from labs.Lab06_ECG.preprocessing import preprocess_ecg
from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from labs.Lab06_ECG.rpeak_threshold import detect_r_threshold
from labs.Lab06_ECG.rpeak_wavelet import detect_r_wavelet
from backend.evaluation.peak_metrics import evaluate_r_peaks
from backend.loaders.ecg_loader import load_sample
from backend.loaders.validation import count


DETECTORS = (detect_r_threshold, detect_r_pan_tompkins, detect_r_wavelet)
RECORDS = ("118e24", "118e12", "118e06", "118e00")


def benchmark_r_peaks(repeats=5, method="lab", tolerance_ms=50):
    """Đo trung vị thời gian detector sau một lượt làm nóng cho mỗi cấu hình."""
    repeats = count(repeats, "Số lần đo")
    rows = []
    for name in RECORDS:
        record = load_sample(name)
        fs, x = record.fs, record.data[0]
        ref = record.annotations.indices
        cleaned = preprocess_ecg(x, fs).filtered
        for state, signal in (("raw", x), ("filtered", cleaned)):
            for detect in DETECTORS:
                result = detect(signal, fs)
                times = [detect(signal, fs).runtime_ms for _ in range(repeats)]
                score = evaluate_r_peaks(result.indices, ref, fs, tolerance_ms, method,
                                         n_samples=record.n_samples)
                rows.append(dict(record=name, state=state, detector=result.method,
                                 fs=fs, annotations=len(ref), detected=len(result.indices),
                                 matching=method, tolerance_ms=tolerance_ms,
                                 tolerance_samples=score.matching.tolerance_samples,
                                 tp=score.tp, fp=score.fp, fn=score.fn,
                                 se_pct=score.sensitivity, ppv_pct=score.ppv,
                                 f1_pct=score.f1, mae_samples=score.mae_samples,
                                 mae_ms=score.mae_ms, median_ms=median(times), repeats=repeats))
    return pd.DataFrame(rows)


def export_benchmark(table, target):
    """Dùng tên file để Excel và pandas không hiểu mã 118e00 là số mũ."""
    output = table.rename(columns={"record": "record_file"})
    output["record_file"] = output["record_file"] + ".csv"
    output.to_csv(target, index=False, float_format="%.8f")


if __name__ == "__main__":
    from pathlib import Path

    target = Path(__file__).resolve().parents[3]/"research/ECG/results/rerun/benchmark.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    table = benchmark_r_peaks()
    export_benchmark(table, target)
    print(table[["record", "state", "detector", "tp", "fp", "fn", "f1_pct", "mae_ms",
                 "median_ms"]].round(3).to_string(index=False))
