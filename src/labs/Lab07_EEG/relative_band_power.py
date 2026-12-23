"""Tính tỷ lệ công suất từng dải.
LAB7_EEG.ipynb · cell 10–13
PSD toàn phổ → 5 tỷ lệ trên mỗi kênh.
"""
from dataclasses import dataclass

import numpy as np

from labs.Lab07_EEG._spectral import spectral_axes
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from backend.exceptions import SignalError
from backend.loaders.validation import positive

BANDS = ("Delta", "Theta", "Alpha", "Beta", "Gamma")
EDGES = (0.5, 4., 8., 13., 25., 45.)


@dataclass
class RBPResult:
    channels: tuple[str, ...]
    method: str
    relative: np.ndarray
    band_power: np.ndarray
    total_power: np.ndarray
    power_units: str
    denominator_hz: tuple[float, float]
    valid: np.ndarray
    bands: tuple[str, ...] = BANDS
    edges: tuple[float, ...] = EDGES

    @property
    def feature_names(self):
        return tuple(f"{b}_{c}" for b in self.bands for c in self.channels)

    @property
    def vector(self):
        return self.relative.ravel()


def _integral(f, p, low, high):
    """Nội suy hai biên trước khi tích phân hình thang."""
    grid = np.r_[low, f[(f > low) & (f < high)], high]
    return np.array([np.trapezoid(np.interp(grid, f, row), grid) for row in p])


def compute_relative_band_power(psd, method="lab"):
    """Trả tỷ lệ dạng dải × kênh. Các phương án khác Lab dùng mẫu số 0,5–45 Hz."""
    if method not in ("lab", "restricted", "partition", "integral"):
        raise SignalError("Chọn lab, restricted, partition hoặc integral.")
    f, power, names = spectral_axes(psd)
    if not np.isfinite(power).all() or np.any(power < 0):
        raise SignalError("Công suất phải hữu hạn và không âm.")
    if f[0] > EDGES[0] or f[-1] < EDGES[-1]:
        raise SignalError("RBP cần phổ bao phủ 0,5–45 Hz. Hãy dùng Welch SciPy đầy đủ.")
    df = f[1]-f[0]
    if method == "lab":
        fs = positive(psd.parameters.get("fs"), "fs")
        if f[0] != 0 or not np.isclose(f[-1], np.floor(fs/(2*df)+1e-8)*df):
            raise SignalError("LAB7 cần toàn phổ một phía từ DC đến bin cuối.")
        denom = power.sum(axis=1)
        limits = (0., float(f[-1]))
    else:
        limits = (EDGES[0], EDGES[-1])
        denom = power[:, (f >= EDGES[0]) & (f <= EDGES[-1])].sum(axis=1)

    values = []
    for low, high in zip(EDGES, EDGES[1:]):
        if method == "integral":
            values.append(_integral(f, power, low, high))
            continue
        upper = f < high if method == "partition" and high < EDGES[-1] else f <= high
        mask = (f >= low) & upper
        if not mask.any():
            raise SignalError("Lưới FFT quá thưa, có dải không chứa bin.")
        values.append(power[:, mask].sum(axis=1))
    values = np.stack(values)
    if method == "integral":
        denom = _integral(f, power, *limits)
    valid = denom > 0
    relative = np.divide(values, denom, out=np.full_like(values, np.nan), where=valid)
    scale = 1.0 if method == "integral" else df
    return RBPResult(names, method, relative, values*scale, denom*scale,
                     psd.units.removesuffix("/Hz"), limits, valid)


def extract_rbp_features_per_channel(epochs, method="lab"):
    """Tính từng epoch, chỉ giữ ma trận (epoch, dải, kênh) như cell 10."""
    return np.stack([compute_relative_band_power(
        compute_channel_psd(epochs, "scipy", epoch_index=i), method).relative
        for i in range(len(epochs))])
