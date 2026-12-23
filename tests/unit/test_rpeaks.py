import numpy as np
import pytest

from labs.Lab06_ECG.preprocessing import preprocess_ecg
from backend.evaluation.ecg_benchmark import DETECTORS, benchmark_r_peaks
from backend.evaluation.peak_metrics import evaluate_r_peaks
from backend.exceptions import SignalError
from backend.loaders.ecg_loader import load_sample


# Cell 41 theo thứ tự Threshold, Pan–Tompkins, Wavelet.
LAB = {
    ("118e24", "raw"): [(151,1,16,1.17), (167,0,0,1.14), (167,0,0,1.54)],
    ("118e24", "filtered"): [(167,0,0,1.49), (167,0,0,0.41), (167,0,0,1.65)],
    ("118e00", "raw"): [(14,49,148,3.64), (51,96,111,2.57), (96,85,66,2.24)],
    ("118e00", "filtered"): [(105,48,57,1.78), (52,91,110,2.35), (111,83,51,2.06)],
}


@pytest.mark.parametrize("name", ["118e24", "118e12", "118e06", "118e00"])
@pytest.mark.parametrize("state", ["raw", "filtered"])
@pytest.mark.parametrize("index", range(3))
def test_annotated_record(name, state, index):
    rec = load_sample(name)
    x = rec.data[0]
    if state == "filtered":
        x = preprocess_ecg(x, rec.fs).filtered
    saved = x.copy()
    y = DETECTORS[index](x, rec.fs)
    np.testing.assert_array_equal(saved, x)
    np.testing.assert_array_equal(y.amplitudes, x[y.indices])
    np.testing.assert_array_equal(y.times, y.indices/rec.fs)
    assert all(v.shape == x.shape for v in y.intermediate_signals.values())
    assert np.all(np.diff(y.indices) >= y.parameters["distance"])
    assert y.runtime_ms >= 0 and np.isfinite(y.threshold)
    labels = rec.annotations.indices
    a, b = [evaluate_r_peaks(y.indices, labels, rec.fs, method=m, n_samples=x.size)
            for m in ("lab", "optimal")]
    assert a.tp+a.fp == len(y.indices) and a.tp+a.fn == len(labels)
    assert a.mae_ms == pytest.approx(a.mae_samples*1000/360)
    np.testing.assert_array_equal(a.matching.pairs, b.matching.pairs)
    if (name, state) in LAB:
        tp, fp, fn, mae = LAB[name, state][index]
        assert (a.tp, a.fp, a.fn) == (tp, fp, fn)
        assert a.mae_samples == pytest.approx(mae, abs=0.005)


@pytest.mark.parametrize("detect", DETECTORS)
def test_mat_and_negative(detect):
    r = load_sample("A00027_AtrialPremature")
    x = r.data[0][:-1]
    a = detect(x, r.fs)
    b = detect(-x, r.fs, polarity="negative")
    assert a.indices.size > 0
    assert all(v.size == len(x) for v in a.intermediate_signals.values())
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(a.amplitudes, -b.amplitudes)
    assert evaluate_r_peaks(a.indices, None, r.fs) is None


@pytest.mark.parametrize("detect", DETECTORS)
def test_invalid_and_flat(detect):
    assert detect(np.zeros(701), 360).indices.size == 0
    for x, fs in [([1, 2], 360), ([np.inf]*500, 360), (np.ones(500), 0)]:
        with pytest.raises(SignalError):
            detect(x, fs)
    with pytest.raises(SignalError):
        detect(np.ones(500), 360, polarity="bad")


def test_benchmark(tmp_path):
    import pandas as pd
    from backend.evaluation.ecg_benchmark import export_benchmark
    table = benchmark_r_peaks(repeats=1)
    path = tmp_path / "benchmark.csv"
    export_benchmark(table, path)
    saved = pd.read_csv(path)
    assert saved.record_file.tolist() == (table.record + ".csv").tolist()
    assert len(table) == 24
    assert not table.duplicated(["record", "state", "detector"]).any()
    assert table.f1_pct.between(0, 100).all()
    assert (table.tolerance_samples == 18).all()
