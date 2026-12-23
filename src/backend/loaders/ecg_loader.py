from pathlib import Path

import numpy as np
from scipy.io import loadmat

from backend.config import ECG_DIR, LAB_FS
from backend.exceptions import SignalError
from backend.models import AnnotationSet, SignalRecord


def _column(path):
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
        if any(not row.strip() for row in lines):
            raise SignalError("CSV chứa dòng trống, có thể làm lệch thời gian.")
        if not lines:
            return np.empty(0)
        a = np.loadtxt(lines, delimiter=",", comments=None, ndmin=2)
    except (OSError, ValueError) as exc:
        raise SignalError(f"Không đọc được CSV {path} ({exc})") from exc
    if a.shape[1] != 1:
        raise SignalError("CSV phải có đúng một cột.")
    return a[:, 0]


def load_annotations(path):
    return AnnotationSet(Path(path).stem.removesuffix("_ann"), _column(path))


def load_ecg_csv(path, fs, annotation_path=None, units="Đơn vị gốc"):
    labels = load_annotations(annotation_path) if annotation_path is not None else None
    return SignalRecord(Path(path).stem, "ECG", _column(path)[None, :], fs,
                        ("ECG",), units, labels, str(path))


def load_ecg_mat(path, fs, key="val", units="Đơn vị gốc"):
    try:
        mat = loadmat(path, variable_names=[key])
    except (OSError, ValueError, TypeError, IndexError, NotImplementedError) as exc:
        raise SignalError(f"Không đọc được MAT {path} ({exc})") from exc
    if key not in mat or mat[key].ndim != 2 or 1 not in mat[key].shape:
        raise SignalError(f"MAT cần biến {key} là vector một kênh.")
    return SignalRecord(Path(path).stem, "ECG", mat[key].reshape(1, -1), fs,
                        ("ECG",), units, source=str(path), metadata={"key": key})


def load_sample(record_id):
    if record_id not in LAB_FS:
        raise SignalError("Không có bản ghi mẫu này.")
    fs = LAB_FS[record_id]
    if record_id == "A00027_AtrialPremature":
        return load_ecg_mat(ECG_DIR / f"{record_id}.mat", fs)
    return load_ecg_csv(ECG_DIR / f"{record_id}.csv", fs,
                        ECG_DIR / f"{record_id}_ann.csv")
