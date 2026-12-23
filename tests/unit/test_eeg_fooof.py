import numpy as np
import pytest

from labs.Lab07_EEG.feature_extraction import extract_channel_features
from labs.Lab07_EEG.fooof import FitConfig, extract_alpha_peak, fit_spectral_model
from backend.exceptions import SignalError
from backend.models import PSDResult


def synthetic():
    f=np.arange(1,40.01,.25)
    base=2-1.8*np.log10(f)
    power=np.array([10**(base+.7*np.exp(-.5*((f-c)/1.0)**2)) for c in [10,20]])
    return PSDResult(f,power,"µV²/Hz",dict(channel_names=("O1","Cz"),fs=100))


def test_model():
    psd=synthetic()
    original=psd.power.copy()
    fit=fit_spectral_model(psd,"O1")
    assert fit.status=="ok" and fit.r_squared>=.95
    assert fit.offset==pytest.approx(2,abs=.1)
    assert fit.exponent==pytest.approx(1.8,abs=.1)
    np.testing.assert_allclose(fit.alpha_peak,[10,.7,2],atol=.1)
    np.testing.assert_allclose(fit.aperiodic,10**fit.offset/fit.frequencies**fit.exponent)
    assert np.all(fit.fitted>0)
    np.testing.assert_array_equal(original,psd.power)
    assert fit.error==pytest.approx(np.abs(np.log10(fit.observed/fit.fitted)).mean())


def test_volts():
    p=synthetic()
    a=fit_spectral_model(p,"O1")
    p.power/=1e12
    p.units="V²/Hz"
    b=fit_spectral_model(p,"O1")
    assert b.offset==pytest.approx(a.offset,abs=1e-6)
    np.testing.assert_allclose(a.observed,b.observed)


def test_missing_alpha_and_feature_order():
    features=extract_channel_features(synthetic())
    assert features.table.loc["Cz","status"]=="no_alpha"
    assert features.fits["Cz"].alpha_peak is None
    assert features.vector.shape==(10,) and np.isnan(features.vector[7:]).all()
    assert features.feature_names[0]=="O1_offset" and features.feature_names[5]=="Cz_offset"
    assert np.isfinite(features.vector[:7]).all()


def test_multiple_alpha():
    peaks=np.array([[8, .25, 1], [13, .45, 1], [13.1,1,2]])
    np.testing.assert_array_equal(extract_alpha_peak(peaks),peaks[1])
    assert extract_alpha_peak([]) is None


@pytest.mark.parametrize("bad",[0,-1,np.inf,np.nan])
def test_failed_channel_only(bad):
    p=synthetic()
    p.power[0,24]=bad
    r=extract_channel_features(p)
    assert r.table.loc["O1","status"]=="failed" and "O1" not in r.fits
    assert np.isnan(r.vector[:5]).all() and np.isfinite(r.vector[5:7]).all()


def test_no_peaks():
    result=fit_spectral_model(synthetic(),"O1",FitConfig(max_n_peaks=0))
    assert result.status=="no_alpha" and result.peaks.shape==(0,3)


@pytest.mark.parametrize("cfg", [FitConfig(freq_range=(0,40)),FitConfig(freq_range=(15,30)),
    FitConfig(max_n_peaks=-1),FitConfig(peak_width_limits=(5,2)),FitConfig(min_peak_height=-1)])
def test_invalid_config(cfg):
    with pytest.raises(SignalError):
        fit_spectral_model(synthetic(),"O1",cfg)


def test_bad_input():
    p=synthetic()
    with pytest.raises(SignalError):
        fit_spectral_model(p,"Fp1")
    p.power[:]=1
    result=extract_channel_features(p)
    assert result.table.status.eq("failed").all() and np.isnan(result.vector).all()
    p.frequencies[5]+=.01
    with pytest.raises(SignalError):
        fit_spectral_model(p,"Cz")
