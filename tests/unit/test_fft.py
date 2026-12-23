import numpy as np
import pytest

from labs.DSP_Core.signal import build_time_axis
from labs.DSP_Core.fft import compute_fft, compute_welch_psd
from backend.exceptions import SignalError


def test_fft():
    t = build_time_axis(3600, 360)
    x = 3 + 2*np.sin(2*np.pi*10*t) + 0.35*np.sin(2*np.pi*50*t)
    for mode, ratio in [("amplitude", 1), ("lab", 0.5)]:
        r = compute_fft(x, 360, mode)
        np.testing.assert_allclose(r.frequencies[[100, 500]], [10, 50])
        np.testing.assert_allclose(r.amplitude[[0, 100, 500]], [3, 2*ratio, 0.35*ratio])


@pytest.mark.parametrize("size", [99, 100])
def test_last_bin(size):
    x = np.cos(2*np.pi*(size//2)*np.arange(size)/size)
    assert compute_fft(x, 100).amplitude[-1] == pytest.approx(1)


def test_welch():
    t = build_time_axis(10000, 500)
    x = 2*np.sin(2*np.pi*10*t) + np.sin(2*np.pi*20*t)
    p = compute_welch_psd(x, 500, 2000, 1000, units="µV")
    assert p.units == "µV²/Hz"
    assert p.frequencies[1] == 0.25
    assert p.power.sum()*0.25 == pytest.approx(2.5, rel=0.05)
    for freq in [10, 20]:
        k = 4*freq
        assert p.power[k] > max(p.power[k-1], p.power[k+1])


@pytest.mark.parametrize("length, overlap, size", [(21, 0, 32), (10, 10, 10), (10, -1, 10), (10, 5, 8)])
def test_invalid_welch(length, overlap, size):
    with pytest.raises(SignalError):
        compute_welch_psd(np.ones(20), 500, length, overlap, size)
