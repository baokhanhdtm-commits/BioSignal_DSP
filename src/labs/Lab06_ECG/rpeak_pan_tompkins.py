"""Pan–Tompkins giản lược.
LAB6_ECG_da_chinh.ipynb · cell 36
ECG, fs → chỉ số R và tín hiệu trung gian.
"""
from time import perf_counter
import numpy as np
from labs.DSP_Core.filters import apply_zero_phase_filter, design_butterworth
from ._peaks import _input, _result, _energy_peaks


def detect_r_pan_tompkins(signal, fs, *, polarity="positive"):
    """Cell 36. Phiên bản LAB6 có ngưỡng toàn cục và MWI 150 ms."""
    start = perf_counter()
    x, fs, y = _input(signal, fs, polarity)
    sos = design_butterworth(fs, "bandpass", (5, 15), 2)
    bp = apply_zero_phase_filter(y, sos)
    derivative = np.diff(bp, prepend=bp[0])
    squared = derivative**2
    peaks, candidates, threshold, mwi = _energy_peaks(squared, bp, fs, 0.15, 0.20, 0.08)
    stages = dict(bandpass=bp, derivative=derivative, squared=squared, mwi=mwi)
    return _result("pan_tompkins", start, x, fs, peaks, candidates, threshold,
                   stages, dict(polarity=polarity, distance=int(0.25*fs),
                                window=int(0.15*fs), radius=int(0.08*fs)))
