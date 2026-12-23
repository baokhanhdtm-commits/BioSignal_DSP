import numpy as np
import pytest

from labs.Lab07_EEG.epoching import create_epochs
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from backend.exceptions import SignalError
from backend.models import SignalRecord


def synthetic(n=12550):
    t = np.arange(n)/500
    x = np.array([2*np.sin(2*np.pi*10*t),np.sin(2*np.pi*20*t)])
    return SignalRecord("demo","EEG",x,500,("O1","Cz"),"µV")


def test_epoch_layout():
    r = synthetic(396550)
    e = create_epochs(r)
    assert len(e)==157 and e.length==5000 and e.overlap==2500
    assert e.tail_samples==1550
    assert e.times[-1]==780
    assert np.shares_memory(e.get(1),r.data) and not e.get(1).flags.writeable
    np.testing.assert_array_equal(e.get(1),r.data[:,2500:7500])
    full = create_epochs(r,duration=None)
    assert len(full)==1 and full.get(0).shape==r.data.shape


def test_bad_and_boundary():
    r=synthetic(15000)
    r.metadata.update(start_sample=500,events=[(9,1,"BAD movement"),(22,0,"boundary")])
    e=create_epochs(r)
    assert e.times.tolist()==[11,16,21]
    assert list(e.dropped)==[0,2500]
    assert list(e.warnings)==[7500,10000]
    assert len(create_epochs(r,reject_boundary=True))==1
    with pytest.raises(SignalError):
        create_epochs(r,duration=None)
    assert len(create_epochs(r,duration=None,reject_bad=False))==1


@pytest.mark.parametrize("duration,overlap",[(0,0),(26,0),(10,10),(10,-1),(None,1),(2,3),(1,np.nan)])
def test_invalid_epoch(duration,overlap):
    with pytest.raises(SignalError):
        create_epochs(synthetic(),duration,overlap)


@pytest.mark.parametrize("method,size,overlap,bins",[
    ("neurodsp",1000,62,501),("scipy",2000,1000,1001),("mne",1024,0,79)])
def test_presets(method,size,overlap,bins):
    r=synthetic()
    p=compute_channel_psd(r,method,channels=["Cz","O1"],units="µV")
    assert p.power.shape==(2,bins) and p.units=="µV²/Hz"
    assert p.parameters["nperseg"]==size and p.parameters["noverlap"]==overlap
    assert p.parameters["channel_names"]==("Cz","O1")
    df = 500/size
    np.testing.assert_allclose(p.frequencies[p.power.argmax(axis=1)],[20,10],atol=df)
    np.testing.assert_allclose(p.power.sum(axis=1)*df,[0.5,2],rtol=0.05)
    volts=compute_channel_psd(r,method,units="V")
    np.testing.assert_allclose(p.power,volts.power[::-1]*1e12)
    if method=="mne":
        np.testing.assert_allclose(p.frequencies[[0,-1]],[1.46484375,39.55078125])
    ep=create_epochs(r,channels="Cz")
    q=compute_channel_psd(ep,method,epoch_index=1)
    assert q.power.shape==(1,bins) and q.parameters["start_sample"]==2500


def test_custom():
    p=compute_channel_psd(synthetic(),channels="Cz",nperseg=500,noverlap=0,nfft=2000,
                          window="hamming",fmin=10,fmax=30)
    assert p.power.shape==(1,81) and p.parameters["bin_hz"]==.25
    assert p.parameters["n_windows"]==25


@pytest.mark.parametrize("kwargs",[dict(preset="unknown"),dict(preset="mne",window="hann"),
    dict(fmin=20,fmax=10),dict(fmin=1.01,fmax=1.02),dict(fmax=251),dict(units="mV"),
    dict(nperseg=20000),dict(noverlap=2000),dict(epoch_index=1),dict(nfft=50)])
def test_invalid_psd(kwargs):
    with pytest.raises(SignalError):
        compute_channel_psd(synthetic(),**kwargs)


def test_missing_epoch():
    e=create_epochs(synthetic())
    for i in [None,-1,len(e)]:
        with pytest.raises(SignalError):
            compute_channel_psd(e,epoch_index=i)
