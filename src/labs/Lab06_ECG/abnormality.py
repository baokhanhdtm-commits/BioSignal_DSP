"""Đánh dấu theo quy tắc thực hành.
LAB6_ECG_da_chinh.ipynb · cell 48
Chuỗi RR → cờ và tỷ lệ RR ngắn.
"""
from dataclasses import dataclass

import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import validate_signal


@dataclass(frozen=True)
class RRFlags:
    flag: str
    triggered: tuple[str, ...]
    short_rr_mask: np.ndarray
    short_rr_ratio: float
    short_threshold_s: float
    warnings: tuple[str, ...]


def evaluate_rr_rules(rr_seconds):
    """Giữ thứ tự ưu tiên của cell 48 và ghi lại mọi điều kiện kích hoạt."""
    rr = validate_signal(rr_seconds)
    if np.any(rr <= 0):
        raise SignalError("Khoảng RR phải dương.")
    mean = rr.mean()
    bpm = 60.0 / mean
    std = np.std(60.0 / rr)
    threshold = 0.80 * mean
    short = (rr < threshold) & ~np.isclose(rr, threshold, rtol=1e-12, atol=0)
    ratio = float(short.mean())
    low = bpm < 50 and not np.isclose(bpm, 50, rtol=1e-12, atol=0)
    high = bpm > 110 and not np.isclose(bpm, 110, rtol=1e-12, atol=0)
    conditions = {
        "mean_below_50": low,
        "mean_above_110": high,
        "short_ratio_above_10pct": ratio > 0.10,
        "std_above_12": std > 12 and not np.isclose(std, 12, rtol=1e-12, atol=0),
    }
    triggered = tuple(name for name, active in conditions.items() if active)
    if low:
        flag = "low"
    elif high:
        flag = "high"
    elif triggered:
        flag = "variable"
    else:
        flag = "none"
    warnings = ("Chỉ có một khoảng RR, chưa đánh giá được biến thiên.",) if rr.size == 1 else ()
    return RRFlags(flag, triggered, short, ratio, float(threshold), warnings)
