"""Chỉ tải bản ghi mẫu công khai khi người dùng chủ động gọi."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from backend.exceptions import SignalError

FILE_NAME = "sub-002_task-eyesclosed_eeg.set"
FILE_ID = "1Jy7_vTrCvq6iuHkalEFEOtMGP7yS3p7G"
EXPECTED_SIZE = 32186728
DIGEST = "7996d30b453a6438d39f0059547b8ef50669f9f084111d05bfec694a14b59a2c"


@contextmanager
def lab7_sample():
    """Giới hạn dung lượng, xác nhận đúng bản ghi trước khi mở và dọn khi thoát."""
    url = f"https://drive.usercontent.google.com/download?id={FILE_ID}&export=download&confirm=t"
    with TemporaryDirectory(prefix="biosignal-gd5-") as folder:
        path = Path(folder) / FILE_NAME
        digest = sha256()
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as response, path.open("xb") as f:
                response.raise_for_status()
                for block in response.iter_content(1024*256):
                    if f.tell()+len(block) > EXPECTED_SIZE:
                        raise SignalError("Tệp Drive lớn hơn bản LAB7 đã xác minh.")
                    f.write(block)
                    digest.update(block)
        except requests.RequestException as exc:
            raise SignalError("Không tải được mẫu LAB7. Kiểm tra mạng hoặc dùng file local.") from exc
        if digest.hexdigest() != DIGEST:
            raise SignalError("Nội dung tải về không khớp bản LAB7 đã xác minh.")
        yield path
