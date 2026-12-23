"""Chặn dải, khử trôi nền, lọc Wavelet.
LAB6_ECG_da_chinh.ipynb · cell 19, 21, 26, 29
ECG, fs, ECGConfig → các tầng và đầu ra.
"""
from dataclasses import dataclass
from time import perf_counter

import heartpy as hp
import numpy as np

from labs.DSP_Core.filters import apply_zero_phase_filter, design_butterworth
from labs.DSP_Core.wavelet import DenoiseConfig, DenoiseResult, wavelet_denoise
from backend.exceptions import SignalError
from backend.loaders.validation import positive, validate_signal


@dataclass(frozen=True)
class ECGConfig:
    """Gán None cho tầng cần bỏ qua. Cấu hình mặc định theo LAB6, cell 29."""
    bandstop: tuple[float, float] | None = (45.0, 55.0)
    bandstop_order: int = 4
    baseline: str | None = "heartpy"
    cutoff: float = 0.05
    highpass_order: int = 4
    wavelet: DenoiseConfig | None = DenoiseConfig()


@dataclass
class PreprocessResult:
    original: np.ndarray
    filtered: np.ndarray
    fs: float
    config: ECGConfig
    stages: dict[str, np.ndarray]
    wavelet_info: DenoiseResult | None
    runtime_ms: float


def bandstop_filter_50hz(signal, fs, lowcut=45.0, highcut=55.0, order=4):
    """Chặn dải điện lưới bằng Butterworth SOS hai chiều theo cell 19."""
    sos = design_butterworth(fs, "bandstop", (lowcut, highcut), order)
    return apply_zero_phase_filter(signal, sos)


def remove_baseline_heartpy(signal, fs, cutoff=0.05):
    """Dùng notch của HeartPy 1.2.7, với Q cố định bằng 0,005."""
    x = validate_signal(signal)
    fs = positive(fs, "fs")
    cutoff = positive(cutoff, "Tần số notch")
    if cutoff / 0.005 >= fs / 2:
        raise SignalError("Độ rộng notch HeartPy phải nhỏ hơn fs/2. Giảm cutoff.")
    if x.size <= 9:
        raise SignalError("HeartPy cần trên 9 mẫu để lọc hai chiều.")
    return validate_signal(hp.remove_baseline_wander(x, fs, cutoff=cutoff))


def preprocess_ecg(signal, fs, config=ECGConfig()):
    """Lọc một kênh theo thứ tự Bandstop, khử trôi nền và Wavelet."""
    start = perf_counter()
    fs = positive(fs, "fs")
    if not isinstance(config, ECGConfig):
        raise SignalError("Cần cấu hình ECGConfig.")
    original = validate_signal(signal).copy()
    x = original
    stages = {}
    info = None

    if config.bandstop is not None:
        if not isinstance(config.bandstop, tuple) or len(config.bandstop) != 2:
            raise SignalError("Bandstop cần hai tần số cắt.")
        x = bandstop_filter_50hz(x, fs, *config.bandstop, order=config.bandstop_order)
        stages["bandstop"] = x

    if config.baseline is not None:
        if config.baseline == "heartpy":
            x = remove_baseline_heartpy(x, fs, config.cutoff)
        elif config.baseline == "highpass":
            sos = design_butterworth(fs, "highpass", config.cutoff, config.highpass_order)
            x = apply_zero_phase_filter(x, sos)
        else:
            raise SignalError("Chọn heartpy, highpass hoặc None cho baseline.")
        stages["baseline"] = x

    if config.wavelet is not None:
        info = wavelet_denoise(x, config.wavelet)
        x = info.filtered
        stages["wavelet"] = x

    return PreprocessResult(original, x.copy(), fs, config, stages, info,
                            (perf_counter() - start) * 1000)
