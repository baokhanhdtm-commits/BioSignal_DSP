"""Input checks and pre-inference quality gates for GD20 signal pipelines."""
from dataclasses import dataclass

import numpy as np

from labs.Lab06_ECG.ml_features import ecg_features
from labs.Lab07_EEG.ml_features import CHANNELS, eeg_features


@dataclass(frozen=True)
class InputReport:
    dsp: tuple[str, ...]
    ml: tuple[str, ...]
    notes: tuple[str, ...]


def inspect_input(r):
    """Eligibility for the existing DSP view and for ML. Never resample a record."""
    dsp, ml, notes = [], [], []
    names = r.channel_names
    if not np.isfinite(r.data).all():
        return InputReport(("Có NaN hoặc Inf.",), ("Cần các mẫu hữu hạn.",), ())
    flat = [str(n) for n, x in zip(names, r.data) if np.ptp(x) == 0]
    if flat:
        ml.append("Kênh phẳng: " + ", ".join(flat) + ". Kiểm tra điện cực và dữ liệu nguồn.")
        if len(flat) == len(names):
            dsp.append("Tín hiệu phẳng trên toàn bộ kênh.")
    if r.signal_type == "ECG":
        if r.fs <= 30 or r.n_samples < 32:
            dsp.append("Bộ lọc và bộ dò R cần trên 30 Hz và ít nhất 32 mẫu để chạy cấu hình này.")
        elif r.fs <= 110:
            notes.append("Tắt chặn dải 45–55 Hz vì tần số Nyquist không vượt 55 Hz.")
        if r.fs != 300:
            ml.append(f"ECG {r.fs:g} Hz. Mô hình yêu cầu 300 Hz, hãy chọn bản ghi đúng tần số.")
        if len(names) != 1:
            ml.append("ECG cần đúng một kênh.")
        if r.units != "mV":
            ml.append("Thiếu đơn vị mV. Chọn cả MAT và HEA hoặc nhập lại dữ liệu đã quy đổi sang mV.")
        if r.duration < 4:
            ml.append(f"Chỉ có {r.duration:.2f} giây. Welch cần ít nhất 4 giây.")
    else:
        if r.fs < 90 or r.n_samples < int(r.fs*4):
            dsp.append("Phổ Welch và RBP cần ít nhất 4 giây và tần số lấy mẫu từ 90 Hz.")
        if r.fs != 500:
            ml.append(f"EEG {r.fs:g} Hz. Mô hình yêu cầu 500 Hz.")
        if r.units not in ("V", "µV", "μV", "uV"):
            ml.append("EEG cần dữ liệu theo V hoặc µV.")
        missing = [n for n in CHANNELS if n not in names]
        extra = [n for n in names if n not in CHANNELS]
        if missing:
            ml.append("Thiếu điện cực: " + ", ".join(missing) + ".")
        if extra:
            ml.append("Kênh ngoài bộ 19 điện cực: " + ", ".join(extra) + ".")
        if extra and not missing:
            notes.append("Có đủ 19 tên kênh chuẩn. Chưa tự loại kênh dư hoặc đổi tham chiếu.")
        elif not missing and not extra and tuple(names) != CHANNELS:
            notes.append("Đủ 19 điện cực. ML sẽ sắp xếp lại theo tên kênh.")
        if r.duration < 55:
            ml.append(f"Chỉ có {r.duration:.2f} giây. Cần ít nhất 55 giây để tạo 10 epoch, cửa sổ 10 giây, bước 5 giây.")
        if r.metadata.get("start_sample", 0) or r.metadata.get("n_samples", r.n_samples) != r.n_samples:
            ml.append("Hãy nhập toàn bộ bản ghi EEG để căn đúng thời điểm sự kiện.")
        if r.metadata.get("bad_channels"):
            notes.append("Kênh bị đánh dấu lỗi: " + ", ".join(r.metadata["bad_channels"]))
    return InputReport(tuple(dsp), tuple(ml), tuple(notes))


def review_reasons(record, q):
    if record.signal_type == "ECG":
        rules = [(q["sqi"] < .8, "SQI dưới 0,80"),
                 (q["n_rr"] < 5, "ít hơn 5 khoảng RR"),
                 (q["beats"] < 3, "ít hơn 3 nhịp đủ cửa sổ")]
    else:
        rules = [(q["usable"] < 10, "ít hơn 10 epoch đạt"),
                 (q["retained"] < .5, "giữ dưới 50% epoch"),
                 (q["failed"], "FOOOF lỗi ở ít nhất một điện cực"),
                 (not q["alpha"], "không phát hiện đỉnh Alpha trên cả 19 điện cực"),
                 (record.metadata.get("bad_channels"), "có điện cực bị đánh dấu lỗi")]
    return [text for condition, text in rules if condition]


def prepare_record(record):
    """Run GD20 extraction once, without loading or calling a classifier."""
    kind = record.signal_type.lower()
    if kind == "ecg":
        if record.units != "mV" or record.data.shape[0] != 1:
            raise ValueError("ECG cần một kênh đã quy đổi sang mV.")
        features, quality = ecg_features(record.data[0], record.fs)
    else:
        features, quality = eeg_features(record)
    return dict(kind=kind, features=features, quality=quality,
                status="REVIEW" if quality["review"] else "READY",
                label=None, score=None, score_type="RF score" if kind=="ecg" else "SVM margin")
