from importlib import import_module

import pytest


@pytest.mark.parametrize("package", ["streamlit", "plotly", "matplotlib", "neurodsp.spectral"])
def test_dependency(package):
    assert import_module(package) is not None


def test_eeg_api():
    from mne.io import BaseRaw, read_raw_eeglab
    from neurodsp.spectral import compute_spectrum
    from fooof import FOOOF
    from fooof.analysis import get_band_peak_fm

    assert all(callable(fn) for fn in (read_raw_eeglab, BaseRaw.compute_psd,
                                       compute_spectrum, get_band_peak_fm))
    assert FOOOF().aperiodic_mode == "fixed"
