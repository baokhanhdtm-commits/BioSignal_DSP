"""Tạo bốn dạng nhiễu và mặt nạ từng đoạn.
Mở rộng bài tập lớn · GD7
N, fs và cấu hình → nhiễu và mặt nạ.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import count, positive


@dataclass(frozen=True)
class NoiseConfig:
    kind: str
    snr_db: float | None = 10.
    amplitude: float | None = None
    frequency: float | None = None
    phase: float = 0.
    seed: int = 42
    density: float = .005
    intervals: tuple[tuple[float, float], ...] = ()
    fade: float = 0.
    scope: str = "whole"


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise SignalError(f"{label} phải là số hữu hạn.")
    return float(value)


def envelope(n, fs, cfg):
    """Hợp các đoạn [start, stop) theo giây, biên cosine tùy chọn."""
    fade = finite(cfg.fade, "fade")
    if fade < 0 or not isinstance(cfg.intervals, (tuple, list)):
        raise SignalError("Kiểm tra fade và danh sách đoạn.")
    t = np.arange(n) / fs
    w = np.zeros(n)
    for block in cfg.intervals or [(0, n/fs)]:
        if not isinstance(block, (tuple, list)) or len(block) != 2:
            raise SignalError("Mỗi đoạn cần hai mốc thời gian.")
        a, b = (finite(v, "Mốc") for v in block)
        if not 0 <= a < b <= n/fs:
            raise SignalError("Đoạn nằm ngoài bản ghi hoặc sai thứ tự.")
        lo, hi = np.searchsorted(t, [a, b])
        length = hi-lo
        if not length or fade > length/(2*fs):
            raise SignalError("Đoạn rỗng hoặc quá ngắn cho fade.")
        edge = round(fade*fs)
        part = np.ones(length)
        if edge:
            ramp = np.sin(np.pi*np.arange(1, edge+1)/(2*(edge+1)))**2
            part[:edge], part[-edge:] = ramp, ramp[::-1]
        w[lo:hi] = np.maximum(w[lo:hi], part)
    return w


def generate_noise(n, fs, cfg):
    n, fs = count(n, "N"), positive(fs, "fs")
    if not isinstance(cfg, NoiseConfig) or cfg.scope not in ("whole", "active"):
        raise SignalError("Cần NoiseConfig với scope whole hoặc active.")
    w = envelope(n, fs, cfg)
    rng = np.random.default_rng(count(cfg.seed, "seed", 0))
    if cfg.kind in ("powerline", "baseline"):
        f = 50. if cfg.kind == "powerline" else .3
        if cfg.frequency is not None:
            f = positive(cfg.frequency, "Tần số nhiễu")
        if f >= fs/2:
            raise SignalError("Tần số nhiễu phải dưới Nyquist.")
        raw = np.sin(2*np.pi*f*np.arange(n)/fs + finite(cfg.phase, "Pha"))
    elif cfg.kind == "gaussian":
        raw = rng.standard_normal(n)
    elif cfg.kind == "impulse":
        p = positive(cfg.density, "Mật độ xung")
        if p > 1:
            raise SignalError("Mật độ xung tối đa là 1.")
        active = np.flatnonzero(w)
        idx = rng.choice(active, max(1, round(p*active.size)), replace=False)
        raw = np.zeros(n)
        raw[idx] = rng.choice([-1., 1.], idx.size)
    else:
        raise SignalError("Chọn powerline, baseline, gaussian hoặc impulse.")
    return raw*w, w > 0
