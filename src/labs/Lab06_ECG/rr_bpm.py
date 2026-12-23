"""Tính khoảng RR và nhịp trung bình.
LAB6_ECG_da_chinh.ipynb · cell 45, 48
Chỉ số R và fs → RR, BPM.
"""
from dataclasses import dataclass

import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import positive, validate_annotations
from .abnormality import RRFlags, evaluate_rr_rules


@dataclass(frozen=True)
class RhythmResult:
    fs: float
    r_indices: np.ndarray
    rr_seconds: np.ndarray
    instant_bpm: np.ndarray
    mean_rr: float
    mean_bpm: float
    std_bpm: float
    rules: RRFlags

    @property
    def times(self):
        """Mỗi giá trị BPM gắn với đỉnh R kết thúc khoảng RR."""
        return self.r_indices[1:] / self.fs

    @property
    def short_intervals(self):
        """Hai cột bắt đầu và kết thúc theo giây, tính từ đầu tín hiệu."""
        times = self.r_indices / self.fs
        return np.column_stack((times[:-1], times[1:]))[self.rules.short_rr_mask]


def calculate_rr_bpm(r_peaks, fs, *, n_samples=None):
    """Tính BPM trung bình bằng 60 chia RR trung bình, độ lệch chuẩn dùng ddof=0."""
    fs = positive(fs, "fs")
    limit = np.iinfo(np.int64).max if n_samples is None else n_samples
    peaks = validate_annotations(r_peaks, limit)
    if peaks.size < 2:
        raise SignalError("Cần ít nhất hai đỉnh R để tính RR và BPM.")
    rr = np.diff(peaks) / fs
    bpm = 60.0 / rr
    mean = float(rr.mean())
    return RhythmResult(fs, peaks, rr, bpm, mean, 60.0 / mean,
                        float(bpm.std()), evaluate_rr_rules(rr))
