"""Tách nền phi tuần hoàn và đỉnh phổ.
LAB7_EEG.ipynb · cell 21, 23, 25
PSD và tên kênh → mô hình, đỉnh, sai số.
"""
from dataclasses import dataclass
import warnings

import numpy as np
from fooof import FOOOF
from fooof.core.errors import FOOOFError

from labs.Lab07_EEG._spectral import spectral_axes
from backend.exceptions import SignalError
from backend.loaders.validation import count, positive


@dataclass(frozen=True)
class FitConfig:
    freq_range: tuple[float, float] = (1.5, 39.5)
    peak_width_limits: tuple[float, float] = (1., 8.)
    max_n_peaks: int = 6
    min_peak_height: float = 0.1
    alpha_range: tuple[float, float] = (8., 13.)


@dataclass
class SpectralFitResult:
    channel: str
    config: FitConfig
    frequencies: np.ndarray
    observed: np.ndarray
    fitted: np.ndarray
    aperiodic: np.ndarray
    peaks: np.ndarray
    alpha_peaks: np.ndarray
    alpha_peak: np.ndarray | None
    offset: float
    exponent: float
    r_squared: float
    error: float
    warnings: tuple[str, ...]
    units: str = "µV²/Hz"

    @property
    def status(self):
        return "ok" if self.alpha_peak is not None else "no_alpha"


def _range(bounds):
    if not isinstance(bounds, tuple) or len(bounds) != 2:
        raise SignalError("Cần hai giới hạn tần số.")
    a,b = (positive(v, "Giới hạn tần số") for v in bounds)
    if a >= b:
        raise SignalError("Giới hạn dưới phải nhỏ hơn giới hạn trên.")
    return a,b


def extract_alpha_peak(peaks, alpha_range=(8., 13.)):
    """Chọn đỉnh Alpha có PW lớn nhất. Không có đỉnh trả None."""
    low, high = _range(alpha_range)
    peaks = np.asarray(peaks, dtype=float)
    if not peaks.size:
        return None
    if peaks.ndim != 2 or peaks.shape[1] != 3 or not np.isfinite(peaks).all():
        raise SignalError("Cần ma trận đỉnh CF, PW, BW hữu hạn.")
    alpha = peaks[(peaks[:,0] >= low) & (peaks[:,0] <= high)]
    return alpha[alpha[:,1].argmax()].copy() if len(alpha) else None


def fit_spectral_model(psd, channel, config=FitConfig()):
    """Khớp một kênh từ PSD tuyến tính. Các đường trả về đều ở thang tuyến tính."""
    f, data, names = spectral_axes(psd)
    if channel not in names:
        raise SignalError(f"Thiếu kênh {channel}.")
    low, high = _range(config.freq_range)
    amin, amax = _range(config.alpha_range)
    widths = _range(config.peak_width_limits)
    count(config.max_n_peaks, "Số đỉnh tối đa", 0)
    if config.min_peak_height != 0:
        positive(config.min_peak_height, "Độ cao tối thiểu")
    if not f[0] <= low <= amin < amax <= high <= f[-1]:
        raise SignalError("Cần dải Alpha nằm trong vùng fit và PSD bao phủ vùng fit.")
    use = (f >= low) & (f <= high)
    x = f[use]
    p = data[names.index(channel), use] * (1e12 if psd.units == "V²/Hz" else 1)
    if len(x) < 4 or not np.isfinite(p).all() or np.any(p <= 0) or np.ptp(p) == 0:
        raise SignalError("Phổ trong vùng fit cần ≥4 bin, dương, hữu hạn và có biến thiên.")
    fm = FOOOF(peak_width_limits=list(widths), max_n_peaks=config.max_n_peaks,
               min_peak_height=config.min_peak_height, aperiodic_mode="fixed", verbose=False)
    notes = []
    if widths[0] < 2*(f[1]-f[0]):
        notes.append("Độ rộng đỉnh tối thiểu nhỏ hơn hai bước bin.")
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            fm.fit(x,p)
        notes.extend(str(w.message) for w in captured)
        if not fm.has_model:
            raise SignalError(f"FOOOF không hội tụ trên kênh {channel}.")
        offset, exponent = fm.aperiodic_params_
        fit = fm.get_model("full", space="linear")
        background = fm.get_model("aperiodic", space="linear")
    except (FOOOFError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise SignalError(f"FOOOF thất bại trên {channel} ({exc})") from exc
    peaks = fm.peak_params_.reshape(-1, 3)
    if not np.isfinite(np.r_[offset,exponent,fm.r_squared_,fm.error_,fit,background]).all():
        raise SignalError(f"FOOOF trả kết quả không hữu hạn trên {channel}.")
    alpha = extract_alpha_peak(peaks, config.alpha_range)
    subset = peaks[(peaks[:,0] >= amin) & (peaks[:,0] <= amax)]
    return SpectralFitResult(channel, config, x, p, fit, background, peaks, subset, alpha,
                             float(offset), float(exponent), float(fm.r_squared_),
                             float(fm.error_), tuple(notes))
