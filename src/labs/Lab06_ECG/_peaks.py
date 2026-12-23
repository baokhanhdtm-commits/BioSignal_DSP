"""Dùng chung kiểm tra, căn đỉnh và trả kết quả.
Hàm hỗ trợ cho LAB6_ECG_da_chinh.ipynb · cell 33, 36, 38
Năng lượng và tín hiệu căn chỉnh → đỉnh.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.signal import find_peaks

from backend.exceptions import SignalError
from backend.loaders.validation import positive, validate_signal


@dataclass
class RPeakResult:
    method: str
    fs: float
    indices: np.ndarray
    times: np.ndarray
    amplitudes: np.ndarray
    candidates: np.ndarray
    threshold: float
    intermediate_signals: dict[str, np.ndarray]
    parameters: dict
    runtime_ms: float


def _input(signal, fs, polarity):
    x = validate_signal(signal)
    if x.size < 3 or polarity not in ("positive", "negative"):
        raise SignalError("Cần ít nhất 3 mẫu và cực tính positive hoặc negative.")
    return x, positive(fs, "fs"), x if polarity == "positive" else -x


def _result(method, start, x, fs, indices, candidates, threshold, stages, params):
    indices = np.asarray(indices, dtype=np.int64)
    return RPeakResult(method, fs, indices, indices / fs, x[indices], candidates,
                       float(threshold), stages, params, (perf_counter()-start)*1000)


def _energy_peaks(squared, alignment, fs, window_sec, factor, radius_sec):
    """Chỉ cắt tại P98 khi tính ngưỡng. Căn chỉnh trong [p-r, p+r) theo Lab."""
    width, distance, radius = int(window_sec*fs), int(0.25*fs), int(radius_sec*fs)
    if min(width, distance, radius) < 1 or width > len(squared):
        raise SignalError("Cửa sổ phát hiện không phù hợp với fs hoặc số mẫu.")
    energy = validate_signal(np.convolve(squared, np.ones(width)/width, mode="same"))
    clipped = np.clip(energy, 0, np.percentile(energy, 98))
    threshold = clipped.mean() + factor * clipped.std()
    candidates = find_peaks(energy, height=threshold, distance=distance)[0]
    peaks = []
    for p in candidates:
        left, right = max(0, p-radius), min(len(alignment), p+radius)
        r = left + np.argmax(alignment[left:right])
        if not peaks or r - peaks[-1] >= distance:
            peaks.append(r)
    return peaks, candidates, threshold, energy
