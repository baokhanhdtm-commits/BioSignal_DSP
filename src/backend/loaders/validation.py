from numbers import Real, Integral

import numpy as np

from backend.exceptions import SignalError


def positive(value, name):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not np.isfinite(value) or value <= 0):
        raise SignalError(f"{name} phải là số hữu hạn lớn hơn 0.")
    return float(value)


def count(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise SignalError(f"{name} phải là số nguyên từ {minimum} trở lên.")
    return int(value)


def validate_signal(values, ndim=1):
    x = np.asarray(values)
    if x.ndim != ndim or not x.size or x.dtype.kind not in "iuf":
        raise SignalError(f"Cần mảng số thực {ndim} chiều, có dữ liệu.")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise SignalError("Tín hiệu chứa NaN hoặc Inf.")
    return x


def validate_annotations(values, n_samples):
    a = np.asarray(values)
    n = count(n_samples, "Số mẫu")
    if a.ndim != 1 or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise SignalError("Annotation phải là vector chỉ số hữu hạn.")
    if np.any((a < 0) | (a >= n) | (a != np.floor(a))):
        raise SignalError("Chỉ số R phải nguyên và nằm trong bản ghi.")
    if np.any(a[1:] <= a[:-1]):
        raise SignalError("Chỉ số R phải tăng nghiêm ngặt.")
    return a.astype(np.int64)
