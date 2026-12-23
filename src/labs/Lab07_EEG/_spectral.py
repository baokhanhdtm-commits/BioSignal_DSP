"""Kiểm tra trục phổ dùng chung.
Hàm hỗ trợ cho LAB7_EEG.ipynb · cell 10, 21
PSD → tần số, công suất, tên kênh.
"""
import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import validate_signal


def spectral_axes(psd):
    f = validate_signal(psd.frequencies)
    if (len(f) < 2 or f[0] < 0 or f[1] <= f[0]
            or not np.allclose(np.diff(f), f[1]-f[0], rtol=1e-7, atol=1e-12)):
        raise SignalError("Cần lưới tần số đều, tăng nghiêm ngặt và không âm.")
    names = tuple(psd.parameters.get("channel_names", ()))
    data = np.asarray(psd.power)
    if not names or len(set(names)) != len(names) or data.shape != (len(names), f.size):
        raise SignalError("PSD phải có dạng kênh × tần số, mỗi kênh có tên riêng.")
    if data.dtype.kind not in "iuf" or psd.units not in ("V²/Hz", "µV²/Hz"):
        raise SignalError("Cần PSD công suất tuyến tính theo V²/Hz hoặc µV²/Hz.")
    return f, data.astype(float, copy=False), names
