from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest


def open_page(name):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[2]/"src/app/main.py"),default_timeout=40).run()
    if name in ("ecg","eeg"):
        # Analysis now starts empty. Supply the same explicit fixtures as before GD22.
        from app.components.data_selector import sample
        token = "118e24" if name=="ecg" else "demo"
        app.session_state["record_"+name.upper()] = token, sample(token)
    if name != "home":
        app.switch_page("pages/"+{"compare":"comparison","noise":"noise_lab"}.get(name,name)+".py").run()
    assert not app.exception and not app.error
    return app


@pytest.mark.parametrize("name,plots",[("home",0),("ecg",4),("eeg",3),("compare",1),("noise",1)])
def test_page(name,plots):
    a = open_page(name)
    assert len(a.get("plotly_chart")) == plots
    if name!="home":
        assert a.get("download_button")


def test_detector():
    a = open_page("ecg")
    assert a.metric[0].value == "167"
    next(w for w in a.selectbox if w.label=="Phát hiện đỉnh R").select("Ngưỡng").run()
    assert not a.exception and not a.error and int(a.metric[0].value)>0


def test_eeg_modes():
    a = open_page("eeg")
    a.selectbox[0].select("Cz").run()
    a.segmented_control[0].set_value("FOOOF").run()
    assert not a.exception and not a.error and len(a.metric)==9


def test_noise_window():
    a = open_page("noise")
    assert a.metric[2].value=="21.70"
    a.selectbox[3].select("Từng đoạn").run()
    assert not a.exception and a.metric[0].value=="10.00"
    a.text_input[0].set_value("5-1").run()
    assert a.error and not a.exception


@pytest.mark.parametrize("mode", ["PSD & RBP", "FOOOF"])
@pytest.mark.parametrize("change", ["duration", "overlap"])
def test_eeg_epoch_cache(mode, change):
    import numpy as np
    from app.components.data_selector import sample
    from backend.services.eeg_service import create_epochs, spectrum

    app = open_page("eeg")
    if mode == "FOOOF":
        app.segmented_control[0].set_value(mode).run()
    if change == "overlap":
        app.number_input[0].set_value(2).run()
        app.selectbox[2].select(0).run()
        app.number_input[0].set_value(2).run()
        duration, overlap, index = 10, 0, 1
    else:
        app.selectbox[1].select(20).run()
        duration, overlap, index = 20, 10, 0

    assert not app.exception and not app.error
    table = app.dataframe[-1].value
    epochs = create_epochs(sample("demo"), duration, overlap)
    assert (table["start_s"] == epochs.starts[index] / epochs.record.fs).all()
    assert (table["duration_s"] == duration).all()
    _, expected = spectrum(epochs, index, mode)
    if mode == "FOOOF":
        cols = ["offset", "exponent", "r_squared"]
        np.testing.assert_allclose(table[cols], expected.table[cols])
    else:
        np.testing.assert_allclose(table[list(expected.bands)], expected.relative.T * 100)
