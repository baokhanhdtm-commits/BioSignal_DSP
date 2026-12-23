"""Tái tạo D3 và D4 để tìm R.
LAB6_ECG_da_chinh.ipynb · cell 38
ECG, fs → chỉ số R và đường bao.
"""
from time import perf_counter
from labs.DSP_Core.wavelet import wavelet_decompose, wavelet_reconstruct
from labs.Lab06_ECG.preprocessing import remove_baseline_heartpy
from ._peaks import _input, _result, _energy_peaks


def detect_r_wavelet(signal, fs, wavelet="db4", *, polarity="positive"):
    """Cell 38. Tái tạo D3+D4 ở biên symmetric, căn chỉnh trên ECG qua HeartPy."""
    start = perf_counter()
    x, fs, y = _input(signal, fs, polarity)
    parts = wavelet_decompose(y, wavelet, level=4, mode="symmetric")
    for i in (0, 3, 4):
        parts.coefficients[i].fill(0)
    qrs = wavelet_reconstruct(parts)
    detrended = remove_baseline_heartpy(y, fs, 0.05)
    peaks, candidates, threshold, env = _energy_peaks(qrs**2, detrended, fs, 0.08, 0.25, 0.06)
    stages = dict(qrs=qrs, envelope=env, detrended=detrended)
    return _result("wavelet", start, x, fs, peaks, candidates, threshold, stages,
                   dict(polarity=polarity, wavelet=wavelet, distance=int(0.25*fs),
                        window=int(0.08*fs), radius=int(0.06*fs),
                        d3_hz=(fs/16, fs/8), d4_hz=(fs/32, fs/16)))
