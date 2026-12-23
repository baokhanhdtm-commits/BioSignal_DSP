"""Đặt SNR hoặc biên độ.
Mở rộng bài tập lớn · GD7
Tín hiệu và cấu hình → tham chiếu, nhiễu, tổng.
"""
from dataclasses import dataclass

import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import positive, validate_signal
from .noise_generation import NoiseConfig, finite, generate_noise


@dataclass
class Mixture:
    reference: np.ndarray
    noise: np.ndarray
    noisy: np.ndarray
    active: np.ndarray
    config: NoiseConfig
    scale: float


def mix_noise(signal, fs, config):
    x = validate_signal(signal).copy()
    raw, mask = generate_noise(x.size, fs, config)
    if (config.snr_db is None) == (config.amplitude is None):
        raise SignalError("Chọn đúng một trong hai chế độ SNR hoặc biên độ.")
    if config.amplitude is not None:
        scale = positive(config.amplitude, "Biên độ")
    else:
        db = finite(config.snr_db, "SNR")
        region = mask if config.scope == "active" else slice(None)
        rms = np.sqrt(np.mean(raw[region]**2))
        if not rms or not np.ptp(x[region]):
            raise SignalError("Không đặt được SNR khi công suất AC hoặc nhiễu bằng 0.")
        with np.errstate(over="ignore", under="ignore"):
            scale = np.std(x[region])/rms * np.power(10., -db/20)
        positive(scale, "Hệ số nhiễu")
    with np.errstate(over="ignore", invalid="ignore"):
        noise = validate_signal(scale*raw)
        y = validate_signal(x+noise)
    if np.array_equal(y, x):
        raise SignalError("Nhiễu quá nhỏ để biểu diễn.")
    return Mixture(x, noise, y, mask, config, float(scale))
