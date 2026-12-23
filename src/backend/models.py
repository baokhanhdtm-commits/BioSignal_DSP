from dataclasses import dataclass, field

import numpy as np

from .exceptions import SignalError
from .loaders.validation import positive, validate_annotations, validate_signal


@dataclass
class AnnotationSet:
    record_id: str
    indices: np.ndarray

    def __post_init__(self):
        self.indices = validate_annotations(self.indices, np.iinfo(np.int64).max)


@dataclass
class SignalRecord:
    record_id: str
    signal_type: str
    data: np.ndarray
    fs: float
    channel_names: tuple[str, ...]
    units: str = "Đơn vị gốc"
    annotations: AnnotationSet | None = None
    source: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.fs = positive(self.fs, "fs")
        self.data = validate_signal(self.data, ndim=2)
        if self.signal_type not in ("ECG", "EEG") or not self.record_id:
            raise SignalError("Thiếu mã hoặc sai loại bản ghi.")
        if (len(self.channel_names) != self.data.shape[0]
                or len(set(self.channel_names)) != len(self.channel_names)):
            raise SignalError("Tên kênh phải riêng biệt và khớp số kênh.")
        if self.annotations is not None:
            if self.annotations.record_id != self.record_id:
                raise SignalError("Annotation không thuộc bản ghi này.")
            validate_annotations(self.annotations.indices, self.n_samples)

    @property
    def n_samples(self):
        return self.data.shape[1]

    @property
    def duration(self):
        return self.n_samples / self.fs

    @property
    def times(self):
        from labs.DSP_Core.signal import build_time_axis
        return build_time_axis(self.n_samples, self.fs)


@dataclass
class FFTResult:
    frequencies: np.ndarray
    amplitude: np.ndarray
    normalization: str


@dataclass
class PSDResult:
    frequencies: np.ndarray
    power: np.ndarray
    units: str
    parameters: dict


@dataclass
class FilterResult:
    original: np.ndarray
    filtered: np.ndarray
    sos: np.ndarray
    frequencies: np.ndarray
    gain: np.ndarray
    parameters: dict
    runtime_ms: float
    warnings: tuple[str, ...] = field(default_factory=tuple)
