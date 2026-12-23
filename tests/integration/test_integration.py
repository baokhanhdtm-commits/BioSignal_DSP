"""Các mốc số đã duyệt, chạy ngoại tuyến kể cả khi đổi thư mục."""
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from labs.Lab06_ECG.preprocessing import ECGConfig, preprocess_ecg
from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from labs.Lab06_ECG.rr_bpm import calculate_rr_bpm
from labs.Lab07_EEG.epoching import create_epochs
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.relative_band_power import compute_relative_band_power
from labs.Lab07_EEG.feature_extraction import extract_channel_features
from backend.evaluation.ecg_benchmark import benchmark_r_peaks
from backend.services.noise_service import benchmark_noise
from backend.loaders.ecg_loader import load_sample
from research.Noise.cases import CASES
from app.components.data_selector import read_upload

DOCS = Path(__file__).resolve().parents[2]/"research"


def test_all_detectors():
    ref = pd.read_csv(DOCS/"ECG"/"results"/"GD3-benchmark.csv")
    df = benchmark_r_peaks(repeats=1).rename(columns={"record":"record_file"})
    df.record_file += ".csv"
    cols = ref.columns.drop(["median_ms","repeats"])
    assert len(df)==24
    pd.testing.assert_frame_equal(df[cols],ref[cols],check_dtype=False,rtol=0,atol=1e-8)


@pytest.mark.parametrize("row",pd.read_csv(DOCS/"ECG"/"results"/"GD4-summary.csv").to_dict("records"))
def test_rhythm_lab(row):
    rec = load_sample(Path(row["record_file"]).stem)
    cfg = ECGConfig(wavelet=None,bandstop=(45,55) if row["cell"]==45 else None)
    y = preprocess_ecg(rec.data[0],rec.fs,cfg).filtered
    idx = detect_r_pan_tompkins(y,rec.fs).indices
    rr = calculate_rr_bpm(idx,rec.fs,n_samples=len(y))
    assert (len(idx),len(rr.rr_seconds),rr.rules.flag)==(row["n_r"],row["n_rr"],row["flag"])
    for field in ["mean_rr","mean_bpm","std_bpm"]:
        expected = row["mean_rr_s" if field=="mean_rr" else field]
        assert getattr(rr,field)==pytest.approx(expected,abs=1e-6,rel=0)


@pytest.mark.parametrize("case",CASES)
def test_noise_pipeline(case):
    trial, features = benchmark_noise(load_sample("118e24"),CASES[case],repeats=1)
    for name,actual in [("metrics",trial.metrics.drop(columns="filter_ms")),("features",features)]:
        ref = pd.read_csv(DOCS/"Noise"/"results"/f"GD7-ECG-{name}.csv")
        expect = ref.loc[ref.case==case,actual.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expect,check_dtype=False,atol=1e-8,rtol=1e-8)


def upload(name,content):
    file = BytesIO(content)
    file.name = name
    return file


@pytest.mark.parametrize("external",[True,False])
def test_eeg_upload_to_features(external):
    t = np.arange(5000)/250
    data = np.asarray([10*np.sin(2*np.pi*f*t) for f in (10,18)],dtype="<f4")
    data += np.random.default_rng(42).normal(size=data.shape)
    buf = BytesIO()
    savemat(buf,dict(data="demo.fdt" if external else data,nbchan=2,pnts=len(t),
                     srate=250,trials=1,chanlocs=[dict(labels=k) for k in ("O1","Cz")]))
    files = [upload("demo.set",buf.getvalue())]
    if external:
        files.append(upload("demo.fdt",data.T.tobytes()))
    rec = read_upload("EEG",files,None)
    epochs = create_epochs(rec,10,5)
    assert len(epochs)==3
    rbp = compute_relative_band_power(compute_channel_psd(epochs,epoch_index=1))
    assert rbp.relative.argmax(axis=0).tolist()==[2,3]
    fit = extract_channel_features(compute_channel_psd(epochs,"mne",epoch_index=1))
    assert fit.table.loc["O1","alpha_cf_hz"]==pytest.approx(10,abs=.5)


def test_recover_bad_csv():
    with pytest.raises(ValueError):
        read_upload("ECG",[upload("bad.csv",b"1,2\n3,4")],360)
    rec = load_sample("118e24")
    copy = read_upload("ECG",[upload("sample.csv",Path(rec.source).read_bytes())],360)
    np.testing.assert_array_equal(copy.data,rec.data)
    assert copy.annotations is None
