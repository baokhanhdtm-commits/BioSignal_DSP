"""PhysioNet 2017 single-lead MAT/HEA pair, explicit ADC conversion."""
from pathlib import Path
import re

from backend.loaders.ecg_loader import load_ecg_mat
from backend.exceptions import SignalError


def load_physionet_ecg(path):
    path = Path(path)
    lines = [s.split() for s in path.with_suffix(".hea").read_text(encoding="ascii").splitlines()
             if s.strip() and not s.lstrip().startswith("#")]
    if len(lines) < 2 or len(lines[0]) < 4 or len(lines[1]) < 5:
        raise SignalError("Thiếu thông tin HEA.")
    header, lead = lines[:2]
    if (header[0] != path.stem or lead[0] != path.name or header[1:3] != ["1", "300"]):
        raise SignalError("Cần cặp MAT/HEA đúng mã, một kênh, 300 Hz.")
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(?:\((-?\d+)\))?(?:/mV)?", lead[2])
    if not match or float(match[1]) <= 0:
        raise SignalError("Gain HEA không hợp lệ.")
    gain, baseline = float(match[1]), int(match[2] or lead[4])
    record = load_ecg_mat(path, 300)
    if record.data.size != int(header[3]):
        raise SignalError("Số mẫu khác HEA.")
    record.data = (record.data.astype(float) - baseline) / gain
    record.units = "mV"
    record.metadata.update(gain=gain, baseline=baseline)
    return record
