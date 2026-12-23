import io
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import savemat

from app.components.data_selector import read_upload
from backend.services.ml_service import ROOT
from tests.interface.test_ui import open_page


@pytest.mark.parametrize("kind", ["ecg", "eeg"])
def test_ml_page(kind):
    if not ROOT.is_dir():
        pytest.skip("Requires GD20 models")
    app = open_page(kind)
    if kind=="ecg":
        assert [t.label for t in app.tabs]==["Tổng hợp","Tiền xử lý","Đặc trưng","Machine Learning"]
    else:
        assert "Machine Learning" in app.segmented_control[0].options
    key = "run_ml_"+kind.upper()
    assert app.button(key=key).disabled
    app.button(key="demo_ml_"+kind.upper()).click().run()
    app.button(key=key).click().run()
    assert not app.error and not app.exception
    assert app.session_state["ml_result_"+kind.upper()][1]["status"] == "OK"
    if kind == "eeg":
        app.segmented_control[0].set_value("Đặc trưng").run()
        assert len(app.dataframe[-1].value)==19
        app.segmented_control[0].set_value("Machine Learning").run()
        assert not app.exception and not app.error
    assert app.get("download_button")
    assert any(len(d.value)==(23 if kind=="ecg" else 19) for d in app.dataframe)
    if kind == "ecg":
        app.button(key="ecg_read").click().run()
    else:
        next(w for w in app.button if w.label=="Dùng EEG mô phỏng").click().run()
    assert app.button(key=key).disabled and "ml_result_"+kind.upper() not in app.session_state


def test_upload_pair():
    data = io.BytesIO()
    savemat(data, {"val": np.arange(3000)[None,:]})
    mat = SimpleNamespace(name="A.mat",getbuffer=data.getbuffer)
    hea = SimpleNamespace(name="A.hea",getbuffer=lambda: b"A 1 300 3000\nA.mat 16 1000/mV 16 0")
    rec = read_upload("ECG",[hea,mat],None)
    assert rec.fs == 300 and rec.units == "mV" and rec.data[0,1000] == 1
    hea.name="B.hea"
    with pytest.raises(ValueError):
        read_upload("ECG",[mat,hea],None)


def test_review_without_label():
    app = open_page("eeg")

    app.button(key="demo_ml_EEG").click().run()
    app.session_state["record_EEG"][1].metadata["bad_channels"] = ["Fp1"]
    app.button(key="run_ml_EEG").click().run()
    assert app.warning and not app.error and not app.exception
    data = app.session_state["ml_result_EEG"][1]
    assert data["status"] == "REVIEW" and data["score"] is None and data["label"] is None
