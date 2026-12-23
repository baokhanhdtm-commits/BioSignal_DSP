from contextlib import contextmanager
from pathlib import Path

import mne

import pandas as pd

from backend.models import SignalRecord
from backend.loaders.validation import count

from backend.exceptions import SignalError


def load_participants(path):
    try:
        table = pd.read_csv(path, sep="\t", dtype={"participant_id": "string"})
    except (OSError, ValueError) as exc:
        raise SignalError(f"Không đọc được metadata TSV ({exc})") from exc
    if table.empty or "participant_id" not in table:
        raise SignalError("TSV thiếu dữ liệu hoặc cột participant_id.")
    ids = table["participant_id"].str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise SignalError("Mã đối tượng trống hoặc trùng.")
    return table.assign(participant_id=ids)



def _pick(names, channels):
    if channels is None:
        return tuple(names)
    chosen = (channels,) if isinstance(channels, str) else tuple(channels)
    if not chosen or len(set(chosen)) != len(chosen):
        raise SignalError("Chọn ít nhất một kênh và không lặp tên.")
    missing = [name for name in chosen if name not in names]
    if missing:
        raise SignalError(f"Không có kênh {missing}. Các kênh hiện có: {list(names)}")
    return chosen


def select_channels(record, channels=None):
    """Giữ thứ tự do người dùng chọn, độc lập vị trí kênh trong file."""
    if record.signal_type != "EEG":
        raise SignalError("Cần bản ghi EEG.")
    names = _pick(record.channel_names, channels)
    if names == record.channel_names:
        return record
    indices = [record.channel_names.index(name) for name in names]
    return SignalRecord(record.record_id, "EEG", record.data[indices], record.fs, names,
                        record.units, source=record.source, metadata=record.metadata.copy())


@contextmanager
def _open_set(path):
    path = Path(path).resolve()
    if not path.is_file() or path.suffix.lower() != ".set":
        raise SignalError("Cần file .set EEGLAB liên tục.")
    try:
        raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
    except Exception as exc:
        raise SignalError(f"Không mở được SET liên tục. Kiểm tra dữ liệu và .fdt ({exc})") from exc
    try:
        if Path(raw.filenames[0]).resolve() != path:
            external = Path(raw.filenames[0]).resolve()
            if external.parent != path.parent or external.suffix.lower() != ".fdt":
                raise SignalError("Dữ liệu FDT phải nằm cùng thư mục với SET.")
            if not external.is_file() or external.stat().st_size != raw.n_times*len(raw.ch_names)*4:
                raise SignalError("Thiếu .fdt hoặc kích thước FDT float32 không đúng.")
        yield raw
    finally:
        raw.close()


def _metadata(raw):
    fs = float(raw.info["sfreq"])
    annotations = [(float(a), float(b), str(c)) for a,b,c in
                   zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)]
    return dict(fs=fs, n_samples=raw.n_times, duration=raw.n_times/fs,
                channel_names=tuple(raw.ch_names), n_channels=len(raw.ch_names),
                bad_channels=tuple(raw.info["bads"]), events=annotations,
                storage="embedded" if Path(raw.filenames[0]).suffix.lower() == ".set" else "fdt",
                float64_bytes=8*raw.n_times*len(raw.ch_names))


def inspect_eeg_set(path):
    """Đọc metadata qua MNE. SET nhúng có thể cần nạp dữ liệu khi mở."""
    with _open_set(path) as raw:
        return _metadata(raw)


def load_eeg_set(path, channels=None, *, start=0, stop=None, units="V", participants=None):
    """Đọc [start, stop) theo mẫu. Metadata sự kiện giữ mốc gốc của bản ghi."""
    path = Path(path)
    if units not in ("V", "µV"):
        raise SignalError("Đơn vị EEG phải là V hoặc µV.")
    with _open_set(path) as raw:
        meta = _metadata(raw)
        names = _pick(raw.ch_names, channels)
        start = count(start, "start", 0)
        stop = raw.n_times if stop is None else count(stop, "stop")
        if not start < stop <= raw.n_times:
            raise SignalError("Khoảng mẫu phải thỏa 0 ≤ start < stop ≤ N.")
        picks = [raw.ch_names.index(n) for n in names]
        try:
            data = raw.get_data(picks=picks, start=start, stop=stop)
        except (OSError, ValueError, RuntimeError) as exc:
            raise SignalError(f"Không đọc được tín hiệu EEG ({exc})") from exc
        if data.shape != (len(names), stop-start):
            raise SignalError("Số mẫu EEG không khớp metadata.")
        if units == "µV":
            data *= 1e6
    subject = path.stem.split("_")[0]
    meta.update(start_sample=start, stop_sample=stop, participant_id=subject)
    if participants is not None:
        table = load_participants(participants)
        match = table.loc[table.participant_id == subject]
        if match.empty:
            raise SignalError(f"Không tìm thấy {subject} trong TSV.")
        meta["participant"] = match.iloc[0].to_dict()
    return SignalRecord(path.stem, "EEG", data, meta["fs"], names, units,
                        source=str(path), metadata=meta)
