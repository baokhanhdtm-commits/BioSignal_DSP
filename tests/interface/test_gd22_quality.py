from io import BytesIO

import numpy as np
import pytest

from app.components.data_selector import read_upload
from app.components.ml_panel import demo
from backend.models import SignalRecord
from backend.services import ml_service, signal_quality as qc
from labs.Lab07_EEG.ml_features import CHANNELS, mean_psd
from tests.interface.test_gd22 import start


@pytest.mark.parametrize("fs", [360, 500])
def test_dsp_only(fs):
    record = demo("ECG")
    record.fs = fs
    checks = qc.inspect_input(record)
    assert not checks.dsp and "300 Hz" in checks.ml[0]
    assert record.fs == fs


def test_ecg_units_short_and_flat():
    rec = SignalRecord("short", "ECG", np.ones((1, 1199)), 300, ("I",))
    report = qc.inspect_input(rec)
    assert report.dsp and len(report.ml)==3
    assert "mV" in str(report.ml) and "4 giây" in str(report.ml)


@pytest.mark.parametrize("n", [32, 64])
def test_extra_channels(n):
    names = CHANNELS + tuple("X"+str(i) for i in range(n-19))
    r = SignalRecord("extra", "EEG", np.tile(np.arange(27500.), (n,1)), 500, names, "µV")
    report = qc.inspect_input(r)
    assert not report.dsp and report.ml and "đủ 19" in str(report.notes)


def test_missing_and_reordered():
    r = demo("EEG")
    r.channel_names = CHANNELS[::-1]
    assert not qc.inspect_input(r).ml
    r.channel_names = CHANNELS[:-1] + ("Other",)
    assert "Pz" in str(qc.inspect_input(r).ml)


def test_minimum_eeg_length():
    r = demo("EEG")
    r.data = r.data[:,:27500]
    assert not qc.inspect_input(r).ml
    r.data = r.data[:,:27499]
    report = qc.inspect_input(r)
    assert "55 giây" in str(report.ml) and not report.dsp


def test_bad_epoch_counts():
    r = demo("EEG")
    r.data[0,1000] = 3000
    _, q = mean_psd(r.data, [(55., 0, "bad")])
    assert q["jump_count"] == 1 and q["large_count"] >= 1
    assert q["annotation_count"] == 2 and q["usable"] == 8
    assert q["epochs"] == 11


def test_low_quality_never_scores(monkeypatch):
    def unexpected(*args):
        pytest.fail("Should not call classifier")
    monkeypatch.setattr(ml_service, "predict_features", unexpected)
    r = demo("ECG")
    r.data[:] = np.random.default_rng(8).normal(size=r.data.shape)
    out = ml_service.predict_record(r)
    assert out["status"]=="REVIEW" and out["score"] is None and out["label"] is None
    assert "SQI" in str(qc.review_reasons(r,out["quality"]))


@pytest.mark.parametrize("name,kind,msg", [("a.hea","ECG","Thiếu MAT"),("b.fdt","EEG","Thiếu SET"),
                                          ("c.csv","ECG","hữu hạn"),("d.set","EEG","EEGLAB")])
def test_bad_input(name,kind,msg):
    item = BytesIO(b"1\nNaN\n")
    item.name = name
    with pytest.raises(ValueError,match=msg):
        read_upload(kind,[item],300)


def test_preview_does_not_score_and_reuses_result(monkeypatch):
    from app.components import quality
    calls = []
    def measure(r):
        calls.append(r.record_id)
        return qc.prepare_record(r)
    monkeypatch.setattr(quality,"prepare_record",measure)
    app = start().switch_page("pages/library.py").run()
    next(b for b in app.button if b.label=="Thêm mẫu vào phiên").click().run()
    assert not calls
    next(b for b in app.button if b.label=="Kiểm tra chất lượng ML").click().run()
    assert not app.exception and not app.error and len(calls)==1
    item = next(iter(app.session_state["library22"].values()))
    assert not item["analyzed"] and item["prepared"]["status"]=="READY"
    assert item["prepared"]["score"] is None
    app.run()
    assert len(calls)==1
