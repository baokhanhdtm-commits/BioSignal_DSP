"""Tìm cực trị theo cửa sổ.
LAB6_ECG_da_chinh.ipynb · cell 52, 55, 58
ECG, chỉ số R và fs → PQRST và cảnh báo.
"""
from dataclasses import dataclass

import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import count, positive, validate_annotations, validate_signal


@dataclass(frozen=True)
class BeatSegments:
    qrs: np.ndarray
    pq: np.ndarray
    qt: np.ndarray

    @property
    def qt_aligned(self):
        return self.qt - self.qt[:, :1]

    @property
    def qt_mean(self):
        return self.qt_aligned.mean(axis=0) if len(self.qt) else None

    @property
    def qt_std(self):
        return self.qt_aligned.std(axis=0) if len(self.qt) else None


@dataclass(frozen=True)
class MorphologyResult:
    fs: float
    p: np.ndarray
    q: np.ndarray
    r: np.ndarray
    s: np.ndarray
    t: np.ndarray
    source_r: np.ndarray
    segments: BeatSegments
    rejected: dict[int, str]
    warnings: dict[int, tuple[str, ...]]
    snap: bool
    polarity: str

    @property
    def intervals_ms(self):
        """Khoảng cách cực trị, không suy ra thời điểm khởi đầu hoặc kết thúc sóng."""
        return {"qs": (self.s-self.q)*1000/self.fs,
                "pr": (self.r-self.p)*1000/self.fs,
                "rt": (self.t-self.r)*1000/self.fs}


def _windows(fs):
    fs = positive(fs, "fs")
    if int(0.03*fs) < 1:
        raise SignalError("fs quá thấp cho cửa sổ 30 ms.")
    return int(0.05*fs), int(0.25*fs), int(0.45*fs)


def extract_beat_segments(signal, r_peaks, q_peaks, fs):
    """Cắt QRS quanh R, PQ trước R và QT từ Q, giữ dấu biên độ đầu vào."""
    x = validate_signal(signal)
    r = validate_annotations(r_peaks, x.size)
    q = validate_annotations(q_peaks, x.size)
    half, pq, qt = _windows(fs)
    if (r.size != q.size or np.any(q >= r) or np.any(r < pq)
            or np.any(r+half > x.size) or np.any(q+qt > x.size)):
        raise SignalError("Mốc Q, R hoặc cửa sổ cắt không hợp lệ.")

    def cut(starts, size):
        return x[starts[:, None] + np.arange(size)]

    return BeatSegments(cut(r-half, 2*half), cut(r-pq, pq), cut(q, qt))


def extract_pqrst(signal, r_peaks, fs, *, snap=True, polarity="positive",
                  p_margin_samples=4, strict=False):
    """Tìm các cực trị trên ECG đã lọc. strict loại cả chu kỳ có cảnh báo."""
    x = validate_signal(signal)
    fs = positive(fs, "fs")
    peaks = validate_annotations(r_peaks, x.size)
    half, pq, qt = _windows(fs)
    margin = count(p_margin_samples, "Khoảng cách P tới Q", 0)
    if polarity not in ("positive", "negative"):
        raise SignalError("Chọn positive hoặc negative.")
    y = x if polarity == "positive" else -x
    radius = int(0.03*fs)
    rows, rejected, warnings = [], {}, {}
    for i, original in enumerate(peaks.tolist()):
        r = original
        if snap:
            left = max(0, r-radius)
            r = left + int(np.argmax(y[left:r+radius+1]))
        if r < int(0.30*fs) or r+qt >= x.size:
            rejected[original] = "edge"
            continue
        if rows and r <= rows[-1][3]:
            rejected[original] = "duplicate_r"
            continue
        q = r-half + int(np.argmin(y[r-half:r]))
        s = r + int(np.argmin(y[r:r+half]))
        p0 = r-int(0.28*fs)
        p1 = min(q-margin, r-int(0.08*fs))
        t0 = max(s+int(0.04*fs), r+int(0.15*fs))
        t1 = r+int(0.36*fs)
        if p0 >= p1 or t0 >= t1:
            rejected[original] = "empty_window"
            continue
        if np.ptp(y[r-half:r+half]) == 0:
            rejected[original] = "flat_qrs"
            continue
        if rows and q <= rows[-1][2]:
            rejected[original] = "duplicate_q"
            continue
        p = p0 + int(np.argmax(y[p0:p1]))
        t = t0 + int(np.argmax(y[t0:t1]))
        issues = []
        if (i and peaks[i-1] >= p0) or (i+1 < peaks.size and peaks[i+1] < q+qt):
            issues.append("neighbor_r")
        for name, a, b, point in (("p", p0, p1, p), ("q", r-half, r, q),
                                  ("s", r, r+half, s), ("t", t0, t1, t)):
            if point in (a, b-1) or np.count_nonzero(y[a:b] == y[point]) > 1:
                issues.append("uncertain_"+name)
        if y[r] <= max(y[r-1], y[r+1]):
            issues.append("uncertain_r")
        if issues:
            warnings[original] = tuple(issues)
            if strict:
                rejected[original] = ",".join(issues)
                continue
        rows.append((original, p, q, r, s, t))

    source, p, q, r, s, t = np.asarray(rows, dtype=np.int64).reshape(-1, 6).T
    segments = extract_beat_segments(x, r, q, fs)
    return MorphologyResult(fs, p, q, r, s, t, source, segments, rejected, warnings,
                            snap, polarity)
