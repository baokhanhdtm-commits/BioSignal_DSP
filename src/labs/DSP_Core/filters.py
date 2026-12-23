"""Thiết kế Butterworth SOS và lọc hai chiều.
Hàm hỗ trợ cho LAB6_ECG_da_chinh.ipynb · cell 19, 36
Tín hiệu và biên tần → tín hiệu lọc.
"""
from time import perf_counter

import numpy as np
from scipy.signal import butter, freqz_sos, sosfiltfilt

from backend.exceptions import SignalError
from backend.loaders.validation import count, positive, validate_signal
from backend.models import FilterResult


def design_butterworth(fs, kind, cutoff, order=4):
    fs = positive(fs, "fs")
    order = count(order, "order")
    sizes = {"lowpass": 1, "highpass": 1, "bandpass": 2, "bandstop": 2}
    if kind not in sizes:
        raise SignalError("Loại bộ lọc không được hỗ trợ.")
    edges = validate_signal(np.atleast_1d(cutoff))
    if (edges.size != sizes[kind] or np.any(np.diff(edges) <= 0)
            or edges.min() <= 0 or edges.max() >= fs / 2):
        raise SignalError("Kiểm tra số tần số cắt và thứ tự trong khoảng (0, fs/2).")
    wn = edges.item() if edges.size == 1 else edges
    return butter(order, wn, btype=kind, fs=fs, output="sos")


def apply_zero_phase_filter(signal, sos):
    x = validate_signal(signal)
    sections = validate_signal(sos, ndim=2)
    if sections.shape[1] != 6:
        raise SignalError("Mỗi tầng SOS phải có 6 hệ số.")
    try:
        y = sosfiltfilt(sections, x)
    except ValueError as exc:
        raise SignalError(f"Tín hiệu quá ngắn hoặc SOS không hợp lệ ({exc})") from exc
    return validate_signal(y)


def compute_filter_response(sos, fs, points=4096, zero_phase=True):
    """Trả độ lợi tuyến tính |H|² cho hai lượt, |H| cho một lượt."""
    freq, h = freqz_sos(sos, worN=count(points, "points", 2), fs=positive(fs, "fs"))
    return freq, np.abs(h) ** (2 if zero_phase else 1)


def filter_signal(signal, fs, kind, cutoff, order=4):
    x = validate_signal(signal)
    sos = design_butterworth(fs, kind, cutoff, order)
    start = perf_counter()
    y = apply_zero_phase_filter(x, sos)
    runtime = (perf_counter() - start) * 1000
    freq, gain = compute_filter_response(sos, fs)
    return FilterResult(x, y, sos, freq, gain,
                        dict(fs=fs, kind=kind, cutoff=cutoff, order=order),
                        runtime)
