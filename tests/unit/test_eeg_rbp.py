import numpy as np
import pytest

from labs.Lab07_EEG.epoching import create_epochs
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.relative_band_power import compute_relative_band_power, extract_rbp_features_per_channel
from backend.exceptions import SignalError
from backend.models import PSDResult, SignalRecord


def spectrum():
    f=np.arange(0,50.25,.25)
    return PSDResult(f,np.zeros((2,len(f))),"V²/Hz",dict(fs=100,channel_names=("B","A")))


def test_power_ratio_and_order():
    t=np.arange(10000)/500
    a=np.sin(2*np.pi*10*t)
    b=np.sin(2*np.pi*20*t)
    rec=SignalRecord("synthetic","EEG",np.array([2*a+b,a+2*b]),500,("Cz","O1"),"µV")
    res=compute_relative_band_power(compute_channel_psd(rec,units="µV"))
    np.testing.assert_allclose(res.relative[2:4],[[.8,.2],[.2,.8]],atol=.02)
    np.testing.assert_allclose(res.total_power,2.5,atol=1e-10)
    assert res.power_units=="µV²"
    assert res.feature_names[4:8]==("Alpha_Cz","Alpha_O1","Beta_Cz","Beta_O1")
    np.testing.assert_allclose(res.vector[4:8],[.8,.2,.2,.8],atol=.02)
    values=extract_rbp_features_per_channel(create_epochs(rec))
    assert values.shape==(3,5,2)
    np.testing.assert_allclose(values[0],res.relative,atol=1e-12)


@pytest.mark.parametrize("edge,band",[(4,1),(8,2),(13,3),(25,4)])
def test_boundary(edge,band):
    p=spectrum()
    p.power[:,p.frequencies==edge]=1
    lab=compute_relative_band_power(p)
    assert np.all(lab.relative[band-1:band+1]==1)
    assert np.all(lab.relative.sum(axis=0)==2)
    partition=compute_relative_band_power(p,"partition")
    assert np.all(partition.relative[band]==1)
    assert np.all(partition.relative.sum(axis=0)==1)


def test_outside_band():
    p=spectrum()
    p.power[:,[40,196]]=1
    assert compute_relative_band_power(p).relative[2,0]==.5
    assert compute_relative_band_power(p,"restricted").relative[2,0]==1


@pytest.mark.parametrize("method",["lab","restricted","partition","integral"])
def test_zero_total(method):
    p=spectrum()
    p.power[0]=1
    r=compute_relative_band_power(p,method)
    assert r.valid.tolist()==[True,False]
    assert np.isnan(r.relative[:,1]).all()


def test_integral_offgrid():
    p=spectrum()
    p.frequencies=np.linspace(0,50,p.power.shape[1]+1)[:-1]
    p.power[:]=2
    r=compute_relative_band_power(p,"integral")
    np.testing.assert_allclose(r.total_power,89)
    np.testing.assert_allclose(r.band_power[:,0],[7,8,10,24,40])
    np.testing.assert_allclose(r.relative.sum(axis=0),1)


@pytest.mark.parametrize("bad", ["range","cropped","negative","nan","unit","shape","grid","method"])
def test_invalid_input(bad):
    p=spectrum()
    if bad=="range":
        p.frequencies*=.5
    elif bad=="cropped":
        p.frequencies+=.25
    elif bad=="negative":
        p.power[1,2]=-1
    elif bad=="nan":
        p.power[0,1]=np.nan
    elif bad=="unit":
        p.units="dB"
    elif bad=="shape":
        p.power=p.power[0]
    elif bad=="grid":
        p.frequencies[2]+=.01
    with pytest.raises(SignalError):
        compute_relative_band_power(p,"other" if bad=="method" else "lab")
