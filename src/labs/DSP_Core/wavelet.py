"""Phân rã, tái tạo và khử nhiễu Wavelet.
LAB6_ECG_da_chinh.ipynb · cell 26, 29, 38
Tín hiệu → hệ số hoặc tín hiệu tái tạo.
"""
from dataclasses import dataclass

import numpy as np
import pywt

from backend.exceptions import SignalError
from backend.loaders.validation import count, validate_signal


@dataclass
class WaveletResult:
    coefficients: list[np.ndarray]
    length: int
    wavelet: str
    mode: str


def wavelet_decompose(signal, wavelet="db4", level=None, mode="periodization"):
    """level là số mức phân rã DWT. Không chỉnh sửa hệ số."""
    x = validate_signal(signal)
    if mode not in pywt.Modes.modes:
        raise SignalError("Chế độ mở rộng biên không hợp lệ.")
    try:
        basis = pywt.Wavelet(wavelet)
    except (ValueError, TypeError) as exc:
        raise SignalError("Wavelet không hợp lệ.") from exc
    limit = pywt.dwt_max_level(x.size, basis.dec_len)
    depth = limit if level is None else count(level, "level")
    if not 1 <= depth <= limit:
        raise SignalError(f"Số mức DWT tối đa với tín hiệu này là {limit}.")
    coeff = pywt.wavedec(x, basis, mode=mode, level=depth)
    return WaveletResult(coeff, x.size, wavelet, mode)


def wavelet_reconstruct(result):
    """Cắt mẫu đệm cuối do IDWT khi số mẫu đầu vào lẻ."""
    y = pywt.waverec(result.coefficients, result.wavelet, mode=result.mode)
    return validate_signal(y[:result.length])


@dataclass(frozen=True)
class DenoiseConfig:
    """Mặc định tương ứng level=2 của cell 26, 29 trong LAB6."""
    wavelet: str = "db4"
    depth: int | None = None
    noise_level: int = 2
    threshold_levels: tuple[int, ...] | None = None
    mode: str = "periodization"


@dataclass
class DenoiseResult:
    filtered: np.ndarray
    depth: int
    noise_level: int
    threshold_levels: tuple[int, ...]
    sigma: float
    threshold: float


def wavelet_denoise(signal, config=DenoiseConfig()):
    """Ước lượng sigma theo LAB6 và áp ngưỡng cứng trên các mức D được chọn."""
    if not isinstance(config, DenoiseConfig):
        raise SignalError("Cần cấu hình DenoiseConfig.")
    parts = wavelet_decompose(signal, config.wavelet, config.depth, config.mode)
    coeff = parts.coefficients
    depth = len(coeff) - 1
    noise = count(config.noise_level, "Mức ước lượng nhiễu")
    levels = config.threshold_levels
    if levels is None:
        levels = tuple(range(1, depth))
    if not isinstance(levels, tuple) or not levels:
        raise SignalError("Cần ít nhất một mức chi tiết để đặt ngưỡng.")
    levels = tuple(count(j, "Mức đặt ngưỡng") for j in levels)
    if noise > depth or max(levels) > depth or len(set(levels)) != len(levels):
        raise SignalError(f"Chọn các mức D riêng biệt từ 1 đến {depth}.")
    detail = coeff[-noise]
    sigma = (1 / 0.65) * np.mean(np.abs(detail - np.mean(detail)))
    threshold = sigma * np.sqrt(2 * np.log(parts.length))
    if not np.isfinite(threshold):
        raise SignalError("Ngưỡng Wavelet không hữu hạn.")
    for j in levels:
        coeff[-j] = pywt.threshold(coeff[-j], threshold, mode="hard")
    return DenoiseResult(wavelet_reconstruct(parts), depth, noise, levels,
                         float(sigma), float(threshold))
