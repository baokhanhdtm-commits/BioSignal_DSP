"""FFT dùng chung và phổ Welch.
Hàm hỗ trợ cho LAB7_EEG.ipynb · cell 7, 10, 21
Tín hiệu, fs → tần số và phổ.
"""
import numpy as np
from scipy.signal import welch

from backend.exceptions import SignalError
from backend.loaders.validation import count, positive, validate_signal
from backend.models import FFTResult, PSDResult


def compute_fft(signal, fs, normalization="amplitude"):
    """Phổ một phía theo biên độ đỉnh hoặc theo quy ước |X|/N của LAB6."""
    x = validate_signal(signal)
    fs = positive(fs, "fs")
    amplitude = np.abs(np.fft.rfft(x)) / x.size
    if normalization == "amplitude":
        amplitude[1:(x.size + 1) // 2] *= 2
    elif normalization != "lab":
        raise SignalError("Chọn normalization bằng amplitude hoặc lab.")
    return FFTResult(np.fft.rfftfreq(x.size, 1 / fs), amplitude, normalization)


def compute_welch_psd(signal, fs, nperseg, noverlap=None, nfft=None,
                      window="hann", units="a.u."):
    """Ước lượng mật độ phổ công suất một phía với các đoạn có độ dài cố định."""
    x = validate_signal(signal)
    fs = positive(fs, "fs")
    length = count(nperseg, "nperseg", 2)
    overlap = length // 2 if noverlap is None else count(noverlap, "noverlap", 0)
    size = length if nfft is None else count(nfft, "nfft", length)
    if length > x.size or overlap >= length:
        raise SignalError("Cần noverlap < nperseg ≤ số mẫu.")
    params = dict(fs=fs, window=window, nperseg=length, noverlap=overlap,
                  nfft=size, detrend="constant", scaling="density", average="mean")
    try:
        freqs, power = welch(x, **params)
    except (ValueError, TypeError) as exc:
        raise SignalError(f"Cấu hình Welch không hợp lệ ({exc})") from exc
    return PSDResult(freqs, validate_signal(power), f"{units}²/Hz", params)
