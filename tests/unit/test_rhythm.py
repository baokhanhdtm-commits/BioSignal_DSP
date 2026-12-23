import numpy as np
import pytest

from labs.Lab06_ECG.preprocessing import ECGConfig, preprocess_ecg
from labs.Lab06_ECG.rr_bpm import calculate_rr_bpm, evaluate_rr_rules
from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from backend.exceptions import SignalError
from backend.loaders.ecg_loader import load_sample


@pytest.mark.parametrize("name,n,bpm", [
    ("118e24", 167, 83.61), ("118e12", 172, 86.10),
    ("118e06", 195, 97.68), ("118e00", 153, 98.23)])
def test_cell45(name, n, bpm):
    rec = load_sample(name)
    x = preprocess_ecg(rec.data[0], rec.fs, ECGConfig(wavelet=None)).filtered
    y = detect_r_pan_tompkins(x, rec.fs)
    result = calculate_rr_bpm(y.indices, rec.fs, n_samples=x.size)
    assert result.rr_seconds.size == n-1
    assert result.mean_bpm == pytest.approx(bpm, abs=.005)
    np.testing.assert_allclose(result.times, y.times[1:])


@pytest.mark.parametrize("name,bpm,std,n,total,flag", [
    ("118e24", 83.61, 8.75, 9, 166, "none"),
    ("A00027_AtrialPremature", 91.21, 16.63, 11, 45, "variable")])
def test_cell48(name, bpm, std, n, total, flag):
    rec = load_sample(name)
    cfg = ECGConfig(bandstop=None, wavelet=None)
    x = preprocess_ecg(rec.data[0], rec.fs, cfg).filtered
    peaks = detect_r_pan_tompkins(x, rec.fs).indices
    result = calculate_rr_bpm(peaks, rec.fs)
    assert result.mean_bpm == pytest.approx(bpm, abs=.005)
    assert result.std_bpm == pytest.approx(std, abs=.005)
    assert result.rules.short_rr_ratio == pytest.approx(n/total)
    assert result.rules.flag == flag
    assert result.short_intervals.shape == (n, 2)
    assert np.all(np.diff(result.short_intervals, axis=1) < result.rules.short_threshold_s)


def test_known_intervals():
    r = calculate_rr_bpm([100, 200, 250, 400], 100)
    np.testing.assert_allclose(r.rr_seconds, [1, .5, 1.5])
    np.testing.assert_allclose(r.instant_bpm, [60, 120, 40])
    np.testing.assert_allclose(r.short_intervals, [[2, 2.5]])
    assert r.mean_bpm == 60
    assert r.std_bpm == pytest.approx(np.std([60, 120, 40]))
    assert r.rules.triggered == ("short_ratio_above_10pct", "std_above_12")


@pytest.mark.parametrize("rr,expected", [
    ([1.2]*3, "none"), ([60/110]*3, "none"), ([1.3]*2, "low"),
    ([0.5]*2, "high"), ([0.2, 0.7], "high"), ([0.2, 3], "low"),
    ([0.75]+[1.0]*9, "none"), ([0.75]+[1.0]*8, "variable")])
def test_flag_order_and_thresholds(rr, expected):
    assert evaluate_rr_rules(rr).flag == expected


def test_strict_cutoffs():
    assert not evaluate_rr_rules([0.8, 1.2]).short_rr_mask.any()
    assert "std_above_12" not in evaluate_rr_rules([60/60, 60/84]).triggered
    assert "std_above_12" in evaluate_rr_rules([60/60, 60/85]).triggered


def test_single_rr():
    a = calculate_rr_bpm([0, 360], 360)
    assert a.mean_bpm == 60 and a.rules.warnings
    assert a.short_intervals.shape == (0, 2)


@pytest.mark.parametrize("peaks", [[], [1], [1,1], [2,1], [1,2.5], [1, np.nan], [-1,2], [1,100]])
def test_invalid_indices(peaks):
    with pytest.raises(SignalError):
        calculate_rr_bpm(peaks, 360, n_samples=100)


@pytest.mark.parametrize("rr", [[], [0], [-1], [np.inf], [np.nan]])
def test_invalid_rr(rr):
    with pytest.raises(SignalError):
        evaluate_rr_rules(rr)
