"""Read a bounded batch from browser uploads, without extracting archives to disk."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

MAX_FILES = 100
MAX_RECORDS = 20
MAX_BYTES = 300 * 1024**2
MAX_SESSION = 512 * 1024**2
TYPES = {".mat", ".hea", ".csv", ".set", ".fdt"}


@dataclass
class Item:
    name: str
    source: object
    member: str = ""

    def getbuffer(self):
        if not self.member:
            return self.source.getbuffer()
        with ZipFile(self.source) as z:
            return z.read(self.member)


def inventory(files):
    groups = defaultdict(list)
    notes = []
    total = 0
    count = 0

    def add(file, member, size):
        nonlocal total, count
        total += size
        count += 1
        if total > MAX_BYTES or count > MAX_FILES:
            raise ValueError("Mỗi lần nhập tối đa 100 tệp và 300 MiB sau giải nén.")
        path = PurePosixPath((member or file.name).replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or any(":" in p for p in path.parts):
            raise ValueError("Đường dẫn tệp không hợp lệ.")
        ext = path.suffix.lower()
        if ext == ".zip":
            raise ValueError("Không hỗ trợ ZIP lồng nhau.")
        if path.name.lower() == "reference.csv" or ext not in TYPES or path.name.startswith(".") or "__MACOSX" in path.parts:
            notes.append("Bỏ qua " + path.name)
            return
        family = "EEG" if ext in (".set", ".fdt") else "ECG"
        key = (id(file) if member else 0, path.parent, path.stem, family)
        groups[key].append(Item(path.name, file, member))
        if len(groups) > MAX_RECORDS:
            raise ValueError("Chia nhỏ dữ liệu, tối đa 20 bản ghi mỗi lần nhập.")

    for file in files:
        if file.name.lower().endswith(".zip"):
            try:
                with ZipFile(file) as z:
                    if len(z.infolist()) > 250:
                        raise ValueError("ZIP có quá nhiều mục.")
                    for info in z.infolist():
                        if not info.is_dir():
                            if info.flag_bits & 1:
                                raise ValueError("Không hỗ trợ ZIP có mật khẩu.")
                            add(file, info.filename, info.file_size)
            except BadZipFile as exc:
                raise ValueError("ZIP hỏng hoặc sai định dạng.") from exc
        else:
            add(file, "", file.size)
    return [(stem, kind, items) for (_, _, stem, kind), items in groups.items()], notes


def fingerprint(record):
    """Include acquisition parameters and event boundaries affecting the analysis."""
    context = (record.signal_type, record.fs, record.units, tuple(record.channel_names),
               record.metadata.get("events"), record.metadata.get("bad_channels"))
    digest = sha256(repr(context).encode())
    digest.update(record.data if record.data.flags.c_contiguous else record.data.copy())
    return digest.hexdigest()
