"""Đo sáu bộ lọc trên cùng tín hiệu.
Mở rộng bài tập lớn · GD7
Tín hiệu, fs và cấu hình → dạng sóng và chỉ số.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from labs.DSP_Core.filters import apply_zero_phase_filter, design_butterworth
from labs.DSP_Core.wavelet import wavelet_denoise
from labs.Lab06_ECG.preprocessing import remove_baseline_heartpy
from backend.evaluation.signal_metrics import compare
from backend.exceptions import SignalError
from backend.loaders.validation import count, validate_signal
from .noise_mixing import Mixture, mix_noise


@dataclass
class Experiment:
    mixture: Mixture
    outputs: dict[str, np.ndarray]
    metrics: pd.DataFrame
    fs: float


def filter_bank(fs, line_hz=50., width=5., cutoff=.5, window=5):
    """Thiết kế một lần trước khi đo thời gian áp dụng."""
    from backend.loaders.validation import positive
    width = positive(width, "Nửa độ rộng")
    line_hz = positive(line_hz, "Điện lưới")
    stop = design_butterworth(fs, "bandstop", (line_hz-width, line_hz+width))
    high = design_butterworth(fs, "highpass", cutoff)
    if count(window, "Cửa sổ", 3) % 2 == 0:
        raise SignalError("Cửa sổ trung vị phải lẻ.")
    return {
        "bandstop": lambda y: apply_zero_phase_filter(y, stop),
        "highpass": lambda y: apply_zero_phase_filter(y, high),
        "highpass_mean": lambda y: apply_zero_phase_filter(y, high) + y.mean(),
        "heartpy": lambda y: remove_baseline_heartpy(y, fs),
        "wavelet": lambda y: wavelet_denoise(y).filtered,
        "median": lambda y: median_filter(y, size=window, mode="reflect"),
    }


def run_experiment(signal, fs, config, filters=None, repeats=3):
    repeats = count(repeats, "Số lượt")
    mix = mix_noise(signal, fs, config)
    if filters is None:
        line = config.frequency if config.kind == "powerline" else None
        filters = filter_bank(fs, line or 50.)
    if not filters or "noisy" in filters or "reference" in filters:
        raise SignalError("Cần bộ lọc có tên khác noisy và reference.")
    outputs = {"noisy": mix.noisy}
    timings = {"noisy": np.nan}
    for name, function in filters.items():
        result = validate_signal(function(mix.noisy.copy()))
        if result.shape != mix.noisy.shape:
            raise SignalError("Bộ lọc làm thay đổi số mẫu.")
        outputs[name] = result.copy()
        times = []
        for _ in range(repeats):
            data = mix.noisy.copy()
            start = perf_counter()
            function(data)
            times.append(1000*(perf_counter()-start))
        timings[name] = float(np.median(times))
    regions = {"whole": slice(None)}
    if not mix.active.all():
        regions.update(active=mix.active, outside=~mix.active)
    rows = []
    for region, idx in regions.items():
        for name, values in outputs.items():
            metrics = compare(mix.reference[idx], mix.noisy[idx], values[idx])
            rows.append(dict(region=region, samples=values[idx].size, method=name,
                             filter_ms=timings[name] if region == "whole" else np.nan,
                             **metrics))
    return Experiment(mix, outputs, pd.DataFrame(rows), float(fs))
