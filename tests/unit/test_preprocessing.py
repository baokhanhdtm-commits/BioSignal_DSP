from itertools import product

import heartpy as hp
import numpy as np
import pytest
import pywt
from scipy.signal import butter, sosfiltfilt

from backend.config import LAB_FS
from labs.DSP_Core.fft import compute_fft
from labs.DSP_Core.wavelet import DenoiseConfig, wavelet_denoise
from labs.Lab06_ECG.preprocessing import ECGConfig, bandstop_filter_50hz, preprocess_ecg
from backend.exceptions import SignalError
from backend.loaders.ecg_loader import load_sample


def test_lab6_cell19():
    rec = load_sample("118e00")
    x = rec.data[0] + 0.35 * np.sin(2 * np.pi * 50 * rec.times)
    y = bandstop_filter_50hz(x, rec.fs)
    before, after = [compute_fft(v, rec.fs, "lab").amplitude[6000] for v in (x, y)]
    assert before == pytest.approx(0.17589060, rel=0, abs=5e-9)
    assert after == pytest.approx(0.00005182, rel=0, abs=5e-9)
    assert 20 * np.log10(before / after) == pytest.approx(70.62, abs=0.005)


@pytest.mark.parametrize("name", LAB_FS)
def test_lab6_reference(name):
    """Đối chiếu từng mẫu với phép tính độc lập theo cell 19, 26, 29."""
    rec = load_sample(name)
    x = rec.data[0].copy()
    y = preprocess_ecg(rec.data[0], rec.fs)
    np.testing.assert_array_equal(x, rec.data[0])
    sos = butter(4, [45, 55], btype="bandstop", fs=rec.fs, output="sos")
    step1 = sosfiltfilt(sos, x)
    step2 = hp.remove_baseline_wander(step1, rec.fs, cutoff=0.05)
    c = pywt.wavedec(step2, "db4", mode="periodization")
    sigma = (1 / 0.65) * np.mean(np.abs(c[-2] - np.mean(c[-2])))
    limit = sigma * np.sqrt(2 * np.log(len(x)))
    c[2:] = [pywt.threshold(d, limit, mode="hard") for d in c[2:]]
    step3 = pywt.waverec(c, "db4", mode="periodization")
    assert list(y.stages) == ["bandstop", "baseline", "wavelet"]
    assert y.wavelet_info.depth == len(c)-1
    assert y.wavelet_info.threshold == pytest.approx(limit)
    for actual, ref in zip(y.stages.values(), (step1, step2, step3), strict=True):
        assert actual.shape == x.shape and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(y.filtered, step3)


@pytest.mark.parametrize("bs,base,wt", list(product([False, True], repeat=3)))
def test_switches(bs, base, wt):
    x = np.random.default_rng(3).normal(size=1025)
    cfg = ECGConfig(bandstop=(45, 55) if bs else None,
                    baseline="heartpy" if base else None,
                    wavelet=DenoiseConfig() if wt else None)
    y = preprocess_ecg(x, 360, cfg)
    enabled = {"bandstop": bs, "baseline": base, "wavelet": wt}
    assert list(y.stages) == [k for k, v in enabled.items() if v]
    assert (y.wavelet_info is not None) == wt
    assert y.filtered.shape == x.shape
    assert not np.shares_memory(x, y.filtered)
    if not y.stages:
        np.testing.assert_array_equal(y.filtered, x)


def test_highpass():
    x = np.sin(np.arange(3000) / 10)
    cfg = ECGConfig(bandstop=None, baseline="highpass", cutoff=0.5,
                    highpass_order=2, wavelet=None)
    ref = sosfiltfilt(butter(2, 0.5, btype="highpass", fs=300, output="sos"), x)
    np.testing.assert_allclose(preprocess_ecg(x, 300, cfg).filtered, ref)


def test_independent_levels():
    x = np.random.default_rng(9).normal(size=901)
    cfg = DenoiseConfig(depth=4, noise_level=1, threshold_levels=(2, 3))
    result = wavelet_denoise(x, cfg)
    c = pywt.wavedec(x, "db4", mode="periodization", level=4)
    assert result.depth == 4
    assert result.sigma == pytest.approx(np.abs(c[-1]-c[-1].mean()).mean()/0.65)
    for i in [-2, -3]:
        c[i][np.abs(c[i]) < result.threshold] = 0
    np.testing.assert_allclose(result.filtered, pywt.waverec(c,"db4",mode="periodization")[:901])


@pytest.mark.parametrize("cfg", [
    DenoiseConfig(depth=100), DenoiseConfig(noise_level=0),
    DenoiseConfig(depth=2, noise_level=3), DenoiseConfig(threshold_levels=()),
    DenoiseConfig(threshold_levels=(1,1)), DenoiseConfig(threshold_levels=(50,)),
    DenoiseConfig(wavelet="bad"), DenoiseConfig(mode="invalid")])
def test_invalid_wavelet(cfg):
    with pytest.raises(SignalError):
        wavelet_denoise(np.ones(512), cfg)


@pytest.mark.parametrize("x,fs,cfg", [
    ([], 360, ECGConfig()), ([np.nan]*100, 360, ECGConfig()),
    (np.zeros((2, 300)), 360, ECGConfig()), (np.zeros(100), 110, ECGConfig()),
    (np.ones(300), 360, ECGConfig(bandstop=(55,45))),
    (np.ones(300), 360, ECGConfig(baseline="other")),
    (np.ones(300), 360, ECGConfig(cutoff=1)),
    (np.ones(9), 360, ECGConfig(bandstop=None)),
    (np.ones(20), 360, ECGConfig()), (np.ones(512), 0, ECGConfig())])
def test_invalid_pipeline(x, fs, cfg):
    with pytest.raises(SignalError):
        preprocess_ecg(x, fs, cfg)


def test_zero_signal():
    result = preprocess_ecg(np.zeros(501), 300)
    assert result.wavelet_info.threshold == 0
    np.testing.assert_array_equal(result.filtered, np.zeros(501))
