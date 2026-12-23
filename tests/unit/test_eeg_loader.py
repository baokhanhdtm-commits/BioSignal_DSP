from hashlib import sha256

import numpy as np
import pytest
from scipy.io import savemat

from backend.config import PARTICIPANTS
from backend.exceptions import SignalError
from backend.loaders.eeg_loader import inspect_eeg_set, load_eeg_set, select_channels
from backend.loaders import google_drive as drive


def make_set(folder, external=False, channels=("O1","Fp1","Cz"), trials=1):
    path = folder/"sub-002_task-eyesclosed_eeg.set"
    x = np.arange(len(channels)*1500, dtype="<f4").reshape(len(channels),1500)
    if external:
        x.T.tofile(path.with_suffix(".fdt"))
    savemat(path, dict(data=path.with_suffix(".fdt").name if external else x,
                       nbchan=len(channels),pnts=x.shape[1],srate=250,trials=trials,
                       chanlocs=[dict(labels=name) for name in channels]))
    return path,x


@pytest.mark.parametrize("external",[True,False])
def test_read(tmp_path, external):
    path,x = make_set(tmp_path, external)
    info = inspect_eeg_set(path)
    assert info["storage"] == ("fdt" if external else "embedded")
    assert info["duration"] == 6 and info["channel_names"] == ("O1","Fp1","Cz")
    rec = load_eeg_set(path, ["Cz","O1"], start=10,stop=50,participants=PARTICIPANTS)
    assert rec.metadata["participant"]["participant_id"] == "sub-002"
    assert rec.units == "V" and rec.channel_names == ("Cz","O1")
    np.testing.assert_allclose(rec.data,x[[2,0],10:50]*1e-6)
    np.testing.assert_allclose(load_eeg_set(path,"Fp1",units="µV").data[0],x[1])
    assert select_channels(rec,"O1").data.shape == (1,40)


def test_single_channel(tmp_path):
    path,x = make_set(tmp_path, channels=("Cz",))
    rec = load_eeg_set(path)
    np.testing.assert_allclose(rec.data,x*1e-6)


@pytest.mark.parametrize("kwargs",[dict(channels="Pz"),dict(channels=[]),
    dict(channels=["Cz","Cz"]),dict(start=-1),dict(stop=1501),dict(units="mV"),dict(start=50,stop=50)])
def test_invalid_request(tmp_path, kwargs):
    path,_ = make_set(tmp_path)
    with pytest.raises(SignalError):
        load_eeg_set(path, **kwargs)


@pytest.mark.parametrize("bad",["missing","truncated","trials","wrong_file","corrupt"])
def test_bad_file(tmp_path,bad):
    path,_ = make_set(tmp_path, True, trials=2 if bad=="trials" else 1)
    if bad=="missing":
        path.with_suffix(".fdt").unlink()
    elif bad=="truncated":
        path.with_suffix(".fdt").write_bytes(b"ab")
    elif bad=="wrong_file":
        path = path.with_suffix(".fdt")
    elif bad=="corrupt":
        path.write_bytes(b"not a set")
    with pytest.raises(SignalError):
        load_eeg_set(path)


@pytest.mark.parametrize("source", [b"data",b"html",b"oversize"])
def test_drive_offline(monkeypatch,source):
    class Response:
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def raise_for_status(self):
            pass
        def iter_content(self,size):
            yield source
    monkeypatch.setattr(drive.requests,"get",lambda *a,**kw:Response())
    monkeypatch.setattr(drive,"DIGEST",sha256(b"data").hexdigest())
    monkeypatch.setattr(drive,"EXPECTED_SIZE",4)
    if source==b"data":
        with drive.lab7_sample() as p:
            assert p.read_bytes()==source
        assert not p.exists()
    else:
        with pytest.raises(SignalError):
            with drive.lab7_sample():
                pytest.fail("Đã chấp nhận nội dung không hợp lệ")
