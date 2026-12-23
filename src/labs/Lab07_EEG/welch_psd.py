"""Ước lượng mật độ phổ công suất.
LAB7_EEG.ipynb · cell 7, 10, 21
Bản ghi hoặc epoch → PSD từng kênh.
"""
from numbers import Real

import numpy as np
from mne.time_frequency import psd_array_welch
from neurodsp.spectral import compute_spectrum

from labs.DSP_Core.fft import compute_welch_psd
from labs.Lab07_EEG.epoching import EpochResult
from backend.exceptions import SignalError
from backend.loaders.eeg_loader import select_channels
from backend.loaders.validation import count, validate_signal
from backend.models import PSDResult


def compute_channel_psd(source, preset="scipy", *, channels=None, epoch_index=None,
                        units=None, fmin=None, fmax=None, nperseg=None, noverlap=None,
                        nfft=None, window=None):
    """Preset neurodsp, scipy, mne theo cell 7, 10, 21. Tùy chỉnh Welch qua scipy."""
    if isinstance(source, EpochResult):
        if epoch_index is None or channels is not None:
            raise SignalError("Chọn kênh khi tạo epoch và chỉ rõ epoch_index khi tính PSD.")
        x, record = source.get(epoch_index), source.record
        start = int(source.starts[epoch_index])
    else:
        if epoch_index is not None:
            raise SignalError("Cần tạo epoch trước khi chọn chỉ số.")
        record = select_channels(source, channels)
        x, start = record.data, 0
    fs = record.fs
    if preset not in ("neurodsp", "mne", "scipy"):
        raise SignalError("Chọn preset neurodsp, scipy hoặc mne.")
    if preset != "scipy" and any(v is not None for v in (nperseg,noverlap,nfft,window)):
        raise SignalError("Chỉ preset scipy cho phép thay đổi cửa sổ Welch.")
    if preset == "neurodsp":
        length, overlap, win = int(fs*2), int(fs//8), "hamming"
    elif preset == "mne":
        length, overlap, win = 1024, 0, "hamming"
    else:
        length = int(fs*4) if nperseg is None else count(nperseg, "nperseg", 2)
        overlap = length//2 if noverlap is None else count(noverlap, "noverlap", 0)
        win = "hann" if window is None else window
    size = length if nfft is None else count(nfft, "nfft", length)
    if length < 2 or length > x.shape[1] or overlap >= length:
        raise SignalError("Cần noverlap < nperseg ≤ số mẫu của đoạn EEG.")
    low = (1 if preset == "mne" else 0) if fmin is None else fmin
    high = (40 if preset == "mne" else fs/2) if fmax is None else fmax
    if not all(isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v)
               for v in (low,high)) or not 0 <= low < high <= fs/2:
        raise SignalError("Dải PSD phải thỏa 0 ≤ fmin < fmax ≤ fs/2.")
    if units is None:
        units = "V" if preset == "scipy" else "µV"
    if record.units not in ("V", "µV") or units not in ("V", "µV"):
        raise SignalError("Đơn vị điện áp phải là V hoặc µV.")
    factor = {"V": 1.0, "µV": 1e6}
    if preset == "mne":
        power, freq = psd_array_welch(x, sfreq=fs, n_fft=size, n_per_seg=length,
                                      n_overlap=overlap, average="mean", window=win,
                                      remove_dc=True, verbose="ERROR")
    else:
        rows = []
        for trace in x:
            if preset == "neurodsp":
                freq, density = compute_spectrum(trace, fs, method="welch", avg_type="mean",
                                                 nperseg=length, noverlap=overlap, window=win)
            else:
                result = compute_welch_psd(trace, fs, length, overlap, size, win, record.units)
                freq, density = result.frequencies, result.power
            rows.append(density)
        power = np.stack(rows)
    mask = (freq >= low) & (freq <= high)
    if not mask.any():
        raise SignalError("Không có bin FFT nào trong dải đã chọn.")
    power = validate_signal(power[:, mask]*(factor[units]/factor[record.units])**2, ndim=2)
    params = dict(backend=preset, record_id=record.record_id, fs=fs,
                  channel_names=record.channel_names, nperseg=length, noverlap=overlap,
                  nfft=size, window=win, bin_hz=fs/size, average="mean", scaling="density",
                  fmin=low, fmax=high, epoch_index=epoch_index,
                  start_sample=record.metadata.get("start_sample",0)+start,
                  n_samples=x.shape[1], n_windows=1+(x.shape[1]-length)//(length-overlap))
    return PSDResult(freq[mask], power, f"{units}²/Hz", params)
