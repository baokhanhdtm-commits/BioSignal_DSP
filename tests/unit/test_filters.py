import numpy as np
import pytest

from labs.DSP_Core.filters import design_butterworth, filter_signal
from labs.DSP_Core.signal import build_time_axis
from labs.DSP_Core.fft import compute_fft
from backend.exceptions import SignalError


@pytest.mark.parametrize("kind, edge, keep, reject", [
    ("lowpass", 25, 10, 80), ("highpass", 25, 80, 5),
    ("bandpass", [7, 15], 10, 50), ("bandstop", [45, 55], 10, 50)])
def test_filter(kind, edge, keep, reject):
    t = build_time_axis(360*12, 360)
    x = sum(np.sin(2*np.pi*f*t) for f in [5, 10, 50, 80])
    original = x.copy()
    r = filter_signal(x, 360, kind, edge)
    np.testing.assert_array_equal(original, x)
    assert r.filtered.shape == x.shape
    a = compute_fft(r.filtered[360:-360], 360).amplitude
    assert abs(a[keep*10] - 1) < 0.05
    assert a[reject*10] < 10**(-30/20)
    if kind == "bandstop":
        assert r.gain[1024] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("fs, edge", [(110, [45,55]), (100, [45,55]), (360, [55,45]), (360, [0,5]), (360, 5)])
def test_invalid_edges(fs, edge):
    with pytest.raises(SignalError):
        design_butterworth(fs, "bandstop", edge)


def test_too_short():
    with pytest.raises(SignalError):
        filter_signal([1, 2], 360, "lowpass", 40)
