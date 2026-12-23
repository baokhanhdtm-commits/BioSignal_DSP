import numpy as np
import pytest

from labs.DSP_Core.signal import build_time_axis
from backend.exceptions import SignalError
from backend.models import SignalRecord


def test_time():
    rec = SignalRecord("a", "ECG", np.ones((1, 9000)), 300, ("ch1",))
    assert rec.times[-1] == pytest.approx(30 - 1 / 300)
    assert rec.times[0] == 0


@pytest.mark.parametrize("fs", [0, -1, None, np.nan, np.inf, True])
def test_bad_fs(fs):
    with pytest.raises(SignalError):
        build_time_axis(10, fs)


def test_channel_shape():
    with pytest.raises(SignalError):
        SignalRecord("a", "EEG", np.ones((2, 10)), 500, ("Cz",))
