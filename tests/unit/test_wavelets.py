import numpy as np
import pytest

from labs.DSP_Core.wavelet import wavelet_decompose, wavelet_reconstruct
from backend.exceptions import SignalError


@pytest.mark.parametrize("size", [1023, 1024, 43200])
@pytest.mark.parametrize("mode", ["periodization", "symmetric"])
def test_roundtrip(size, mode):
    x = np.random.default_rng(42).normal(size=size)
    parts = wavelet_decompose(x, mode=mode)
    if size == 43200:
        assert len(parts.coefficients) == 13
    y = wavelet_reconstruct(parts)
    assert y.size == size
    assert np.linalg.norm(y-x)/np.linalg.norm(x) < 1e-10


def test_invalid_depth():
    with pytest.raises(SignalError):
        wavelet_decompose(np.ones(16), level=4)
