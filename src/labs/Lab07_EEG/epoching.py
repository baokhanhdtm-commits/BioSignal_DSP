"""Chia đoạn tín hiệu.
LAB7_EEG.ipynb · cell 6, 10
Bản ghi, thời lượng, chồng lấn → các vị trí bắt đầu.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from backend.exceptions import SignalError
from backend.loaders.eeg_loader import select_channels
from backend.loaders.validation import count, positive
from backend.models import SignalRecord


@dataclass
class EpochResult:
    record: SignalRecord
    starts: np.ndarray
    length: int
    overlap: int
    dropped: dict[int, tuple[str, ...]]
    warnings: dict[int, tuple[str, ...]]
    tail_samples: int

    def __len__(self):
        return len(self.starts)

    @property
    def times(self):
        return (self.starts + self.record.metadata.get("start_sample", 0))/self.record.fs

    def get(self, index):
        """Trả view kênh × mẫu, không sao chép tất cả epoch chồng lấn."""
        index = count(index, "Chỉ số epoch", 0)
        if index >= len(self):
            raise SignalError("Chỉ số epoch vượt số đoạn hợp lệ.")
        start = self.starts[index]
        view = self.record.data[:, start:start+self.length].view()
        view.flags.writeable = False
        return view


def create_epochs(record, duration=10.0, overlap=None, *, channels=None,
                  reject_bad=True, reject_boundary=False):
    """duration=None dùng toàn bộ bản ghi. Các khoảng thời gian tính bằng giây."""
    rec = select_channels(record, channels)
    fs, n = rec.fs, rec.n_samples
    if overlap is None:
        overlap = 0 if duration is None else duration/2 if isinstance(duration, Real) else 0
    if not isinstance(overlap, Real) or isinstance(overlap, bool) or not np.isfinite(overlap) or overlap < 0:
        raise SignalError("Overlap phải hữu hạn và không âm.")
    if duration is None and overlap:
        raise SignalError("Toàn bản ghi dùng overlap bằng 0.")
    length = n if duration is None else round(positive(duration, "duration")*fs)
    shared = round(overlap*fs)
    if not 0 <= shared < length <= n:
        raise SignalError("Cần 0 ≤ overlap < độ dài epoch ≤ số mẫu bản ghi.")
    step = length-shared
    starts, dropped, warnings = [], {}, {}
    offset = rec.metadata.get("start_sample", 0)
    events = [(round(t*fs)-offset, round((t+d)*fs)-offset, label)
              for t,d,label in rec.metadata.get("events", ())]
    for start in range(0, n-length+1, step):
        issues = []
        reject = False
        for a,b,label in events:
            if a >= start+length or b <= start:
                continue
            bad = label.lower().startswith("bad")
            boundary = label.lower() == "boundary"
            if bad or boundary:
                issues.append(label)
                reject |= (bad and reject_bad) or (boundary and reject_boundary)
        if reject:
            dropped[start] = tuple(issues)
        else:
            starts.append(start)
            if issues:
                warnings[start] = tuple(issues)
    if not starts:
        raise SignalError("Không còn epoch hợp lệ sau khi loại annotation.")
    return EpochResult(rec, np.asarray(starts, dtype=np.int64), length, shared,
                       dropped, warnings, (n-length) % step)
