import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from backend.loaders.physionet import load_physionet_ecg
from backend.loaders.eeg_loader import load_eeg_set
from backend.services import ml_service as ml
from labs.Lab07_EEG.ml_features import CHANNELS, mean_psd
from labs.Lab06_ECG.ml_features import ecg_features


def require_models():
    if not ml.ROOT.is_dir():
        pytest.skip("Requires private GD16 and GD19 exports")


def test_ecg_pair(tmp_path):
    t = np.arange(6000)/300
    adc = 100 + 1000*np.exp(-((t % .8 - .3)/.02)**2)
    savemat(tmp_path/"A.mat", {"val": adc[None, :]})
    (tmp_path/"A.hea").write_text("A 1 300 6000\nA.mat 16 1000(100)/mV 16 0")
    rec = load_physionet_ecg(tmp_path/"A.mat")
    np.testing.assert_allclose(rec.data[0], (adc-100)/1000)
    features, _ = ecg_features(rec.data[0], rec.fs)
    assert len(features) == 23
    require_models()
    assert ml.predict_record(rec)["label"] in ("Normal", "AF")
    rec.units = "ADC"
    with pytest.raises(ValueError):
        ml.predict_record(rec)


def test_boundary_and_flat():
    x = np.tile(np.sin(2*np.pi*10*np.arange(15000)/500)*10, (19, 1))
    _, qc = mean_psd(x, [(15, 0, "boundary")])
    assert qc["epochs"] == 5 and qc["usable"] == 2
    with pytest.raises(ValueError):
        mean_psd(np.zeros_like(x))
    with pytest.raises(ValueError):
        ecg_features(np.ones(3000), 300)


def test_set_to_review(tmp_path):
    t = np.arange(7500)/500
    x = np.random.default_rng(10).normal(size=(19, len(t))) + 10*np.sin(2*np.pi*10*t)
    locs = np.array([(c,) for c in CHANNELS[::-1]], dtype=[("labels", object)])
    path = tmp_path/"example.set"
    savemat(path, {"EEG": dict(data=x, nbchan=19, srate=500., trials=1, pnts=len(t),
                              xmin=0., xmax=t[-1], chanlocs=locs)})
    record = load_eeg_set(path)
    result = ml.predict_record(record)
    assert result["status"] == "REVIEW" and result["label"] is None
    assert result["quality"]["usable"] == 2 and result["quality"]["alpha"] == 19
    assert list(result["features"]) == ["alpha_"+c for c in CHANNELS]


def test_eeg_export():
    require_models()
    tests = pd.read_csv(ml.ROOT/"eeg/test_cases/synthetic.csv")
    x = tests.iloc[:, :19]
    result = ml.predict_features("eeg", x)
    np.testing.assert_allclose(result.score, tests.expected_score, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(result.label.eq("A"), tests.expected_class)
    for bad in (x.iloc[:, ::-1], x.assign(alpha_F4=2), x.assign(alpha_F4=np.nan, alpha_F3=np.nan)):
        with pytest.raises(ValueError):
            ml.predict_features("eeg", bad)


def test_af_threshold(monkeypatch):
    class Dummy:
        def predict_proba(self, x):
            return np.array([[.611,.389],[.61,.39]])
    monkeypatch.setattr(ml, "_bundle", lambda kind: (Dummy(), ["x"]))
    assert ml.predict_features("ecg", pd.DataFrame({"x":[1,2]})).label.tolist() == ["N","A"]


def test_eeg_full_record():
    from backend.models import SignalRecord
    require_models()
    t = np.arange(27500)/500
    x = np.random.default_rng(20).normal(size=(19, len(t))) + 12*np.sin(2*np.pi*10*t)
    rec = SignalRecord("synthetic", "EEG", x, 500, CHANNELS, "µV")
    result = ml.predict_record(rec)
    assert result["status"] == "OK" and result["label"] == "Control"
    assert result["quality"]["usable"] == 10
    rec.fs = 250
    with pytest.raises(ValueError):
        ml.predict_record(rec)
