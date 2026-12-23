"""GD17 AlphaFlags19, in training channel order and microvolts."""
import numpy as np
from scipy import signal
from fooof import FOOOF
from fooof.core.errors import FOOOFError

CHANNELS = tuple("Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz".split())


def mean_psd(x, events=()):
    """Continuous 500 Hz input. Event onsets and durations are in seconds."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] != 19 or x.shape[1] < 5000 or not np.isfinite(x).all():
        raise ValueError("EEG cần 19 kênh hữu hạn, ít nhất 10 giây.")
    n = x.shape[1]
    bad = np.zeros(n, bool)
    cuts = {0, n}
    for onset, duration, label in events:
        label = str(label).lower()
        if "boundary" in label or label.startswith("bad"):
            a = round(onset * 500)
            b = a + max(1, round(duration * 500))
            cuts.update(i for i in (a, b) if 0 < i < n)
            bad[max(0, a-500):max(0, min(n, b+500))] = True
    y = np.zeros_like(x)
    sos = signal.butter(4, [.5, 45], btype="bandpass", fs=500, output="sos")
    edges = sorted(cuts)
    for a, b in zip(edges, edges[1:]):
        if b-a < 1000:
            bad[a:b] = True
        else:
            y[:, a:b] = signal.sosfiltfilt(sos, x[:, a:b], axis=-1)
    starts = range(0, n-4999, 2500)
    total = np.zeros((19, 179))
    used = 0
    counts = dict(annotation_count=0, flat_count=0, large_count=0, jump_count=0)
    for a in starts:
        b = a + 5000
        seg = y[:, a:b]
        ptp = np.ptp(seg, axis=1)
        flags = dict(annotation_count=bad[a:b].any(), flat_count=ptp.min() < 1,
                     large_count=ptp.max() > 200, jump_count=np.abs(np.diff(x[:, a:b], axis=1)).max() > 50)
        if any(flags.values()):
            for reason, flag in flags.items():
                counts[reason] += int(flag)
            continue
        _, psd = signal.welch(seg, fs=500, window="hann", nperseg=2000, noverlap=1000,
                              nfft=2000, detrend="constant", scaling="density", axis=-1)
        total += psd[:, 2:181]
        used += 1
    if not used:
        raise ValueError(f"Không có epoch EEG đạt yêu cầu trong {len(starts)} đoạn. "
                         f"Biên/sự kiện: {counts['annotation_count']}, phẳng: {counts['flat_count']}, "
                         f"biên độ lớn: {counts['large_count']}, bước nhảy: {counts['jump_count']}.")
    return total / used, dict(usable=used, epochs=len(starts), retained=used/len(starts), **counts)


def alpha_flags(psd):
    if psd.shape != (19, 179) or not np.isfinite(psd).all() or np.any(psd <= 0):
        raise ValueError("PSD GD17 không hợp lệ.")
    flags = {}
    for name, power in zip(CHANNELS, psd):
        fm = FOOOF(peak_width_limits=[1., 8.], max_n_peaks=6, min_peak_height=.1,
                   peak_threshold=2., aperiodic_mode="fixed", verbose=False)
        try:
            fm.fit(np.arange(2, 181)/4, power.copy(), [1.5, 39.5])
            if not fm.has_model or not np.isfinite([*fm.aperiodic_params_, fm.r_squared_, fm.error_]).all():
                raise ValueError("FOOOF failed")
            flag = float(any(8 <= p[0] <= 13 and np.isfinite(p).all() for p in fm.peak_params_))
        except (FOOOFError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
            flag = np.nan
        flags["alpha_" + name] = flag
    return flags


def eeg_features(record):
    if (record.signal_type != "EEG" or record.fs != 500 or set(record.channel_names) != set(CHANNELS)
            or record.units not in ("V", "µV", "μV", "uV")):
        raise ValueError("Cần EEG 500 Hz, đúng 19 điện cực, đơn vị V hoặc µV.")
    meta = record.metadata
    if meta.get("start_sample", 0) or meta.get("n_samples", record.data.shape[1]) != record.data.shape[1]:
        raise ValueError("Cần toàn bộ bản ghi EEG để căn annotation.")
    x = record.data[[record.channel_names.index(c) for c in CHANNELS]].astype(float)
    if record.units == "V":
        x *= 1e6
    psd, qc = mean_psd(x, meta.get("events", ()))
    flags = alpha_flags(psd)
    qc.update(failed=int(np.isnan(list(flags.values())).sum()), alpha=int(np.nansum(list(flags.values()))))
    qc["review"] = bool(qc["usable"] < 10 or qc["retained"] < .5 or qc["failed"]
                        or not qc["alpha"] or meta.get("bad_channels"))
    return flags, qc
