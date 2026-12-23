import numpy as np
import pytest

from labs.Lab06_ECG.pqrst import extract_beat_segments, extract_pqrst
from labs.Lab06_ECG.preprocessing import ECGConfig, preprocess_ecg
from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from backend.exceptions import SignalError
from backend.loaders.ecg_loader import load_sample


@pytest.mark.parametrize("snap,pr", [(False, 170.63), (True, 173.53)])
def test_lab6_morphology(snap, pr):
    rec = load_sample("118e24")
    cfg = ECGConfig() if snap else ECGConfig(wavelet=None)
    x = preprocess_ecg(rec.data[0], rec.fs, cfg).filtered
    peaks = detect_r_pan_tompkins(x, rec.fs).indices
    m = extract_pqrst(x, peaks, rec.fs, snap=snap)
    assert m.rejected == {43115: "edge"}
    assert m.segments.qrs.shape == (166,36)
    assert m.segments.pq.shape == (166,90)
    assert m.segments.qt.shape == (166,162)
    assert m.intervals_ms["pr"].mean() == pytest.approx(pr, abs=.005)
    if snap:
        assert m.intervals_ms["rt"].mean() == pytest.approx(193.79, abs=.005)
        assert np.all(abs(m.source_r-m.r) <= 10)
    else:
        assert m.intervals_ms["qs"].mean() == pytest.approx(66.00, abs=.005)
        np.testing.assert_array_equal(m.source_r, m.r)
    np.testing.assert_array_equal(m.segments.qt[:,0], x[m.q])
    np.testing.assert_array_equal(m.segments.qrs[:,18], x[m.r])
    np.testing.assert_array_equal(m.segments.pq[:,-1], x[m.r-1])
    np.testing.assert_array_equal(m.segments.qt_aligned[:,0], 0)
    assert m.segments.qt_mean.shape == m.segments.qt_std.shape == (162,)
    clean = extract_pqrst(x, peaks, rec.fs, snap=snap, strict=True)
    assert len(clean.r) == len(m.r)-len(m.warnings)
    assert len(clean.r)+len(clean.rejected) == len(peaks)


@pytest.mark.parametrize("fs", [300, 360, 500])
@pytest.mark.parametrize("sign", [1,-1])
def test_known_extrema(fs, sign):
    x = np.zeros(2*fs)
    points = [fs-int(.18*fs), fs-5, fs, fs+5, fs+int(.24*fs)]
    x[points] = sign*np.array([.2,-.3,1,-.2,.4])
    original = x.copy()
    m = extract_pqrst(x, [fs+2], fs, polarity="positive" if sign==1 else "negative",
                      strict=True)
    np.testing.assert_array_equal(original,x)
    assert [a.item() for a in (m.p,m.q,m.r,m.s,m.t)] == points
    assert m.segments.qt.shape == (1,int(.45*fs))
    assert m.segments.qrs[0,int(.05*fs)] == sign
    assert not m.warnings and not m.rejected


def test_no_usable_beat():
    m = extract_pqrst(np.zeros(701), [1,300,690], 360, snap=False)
    assert m.rejected == {1:"edge",300:"flat_qrs",690:"edge"}
    assert m.segments.qt.shape == (0,162)
    assert m.segments.qt_mean is m.segments.qt_std is None
    assert extract_pqrst(np.zeros(701), [], 360).r.size == 0


def test_empty_window_and_uncertain_peaks():
    x = np.zeros(850)
    x[[300,400]] = 1
    m = extract_pqrst(x, [300,400], 360)
    assert "neighbor_r" in m.warnings[300] and "uncertain_p" in m.warnings[400]
    assert extract_pqrst(x, [300], 360, strict=True).r.size == 0
    assert extract_pqrst(x, [300], 360, p_margin_samples=200).rejected[300] == "empty_window"
    assert extract_pqrst(x, [300,301], 360).rejected[301] == "duplicate_r"


@pytest.mark.parametrize("fs", [0, 20, np.inf])
def test_invalid_sampling(fs):
    with pytest.raises(SignalError):
        extract_pqrst(np.ones(500), [200], fs)


@pytest.mark.parametrize("q,r", [([10],[20]),([250],[200]),([],[200]),([401],[410])])
def test_invalid_segments(q,r):
    with pytest.raises(SignalError):
        extract_beat_segments(np.zeros(500),r,q,360)
