"""Phát hiện R bằng ngưỡng biên độ.
LAB6_ECG_da_chinh.ipynb · cell 33
ECG, fs → chỉ số đỉnh và ngưỡng.
"""
from time import perf_counter
import numpy as np
from scipy.signal import find_peaks
from backend.exceptions import SignalError
from backend.loaders.validation import positive
from ._peaks import _input, _result


def detect_r_threshold(signal, fs, height_ratio=0.45, min_dist_sec=0.4, *,
                       polarity="positive"):
    """Cell 33. Ngưỡng giữa trung vị và phân vị 99,5 trên tín hiệu đã chọn cực."""
    start = perf_counter()
    x, fs, y = _input(signal, fs, polarity)
    distance = int(positive(min_dist_sec, "Khoảng cách tối thiểu") * fs)
    if distance < 1 or positive(height_ratio, "Tỷ lệ ngưỡng") > 1:
        raise SignalError("Cần khoảng cách ít nhất một mẫu và tỷ lệ trong (0, 1].")
    median = np.median(y)
    threshold = median + height_ratio * (np.percentile(y, 99.5) - median)
    peaks = find_peaks(y, height=threshold, distance=distance)[0]
    return _result("threshold", start, x, fs, peaks, peaks.copy(), threshold,
                   {"oriented": y}, dict(polarity=polarity, height_ratio=height_ratio,
                                         min_dist_sec=min_dist_sec, distance=distance))
