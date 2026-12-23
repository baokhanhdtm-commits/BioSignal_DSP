import numpy as np
import pytest

from backend.exceptions import SignalError
from backend.evaluation.signal_metrics import restoration_metrics, compare
from backend.services.noise_service import benchmark_noise
from backend.models import SignalRecord
from labs.Noise_Laboratory.noise_generation import NoiseConfig
from labs.Noise_Laboratory.noise_mixing import mix_noise
from labs.Noise_Laboratory.noise_filtering import run_experiment, filter_bank
from backend.loaders.ecg_loader import load_sample

FS = 250
T = np.arange(5000)/FS
X = 2 + np.sin(2*np.pi*10*T)


@pytest.mark.parametrize("kind", ["gaussian","impulse","baseline","powerline"])
@pytest.mark.parametrize("db", [-5.,0.,10.,24.])
@pytest.mark.parametrize("scope", ["active","whole"])
def test_snr(kind, db, scope):
    cfg = NoiseConfig(kind, db, intervals=((1,2),(3,6)), scope=scope, fade=.1)
    m = mix_noise(X, FS, cfg)
    assert m.active.sum() == 4*FS
    assert not m.noise[~m.active].any()
    i = m.active if scope=="active" else slice(None)
    snr = 10*np.log10(X[i].var()/np.mean((X[i]-m.noisy[i])**2))
    assert abs(db-snr) < .1
    np.testing.assert_array_equal(m.noisy, mix_noise(X, FS, cfg).noisy)


@pytest.mark.parametrize("params", [
    dict(kind="missing"), dict(kind="powerline", frequency=125),
    dict(kind="baseline", phase=np.nan), dict(kind="gaussian", seed=-1),
    dict(kind="impulse", density=1.1), dict(kind="impulse", density=0),
    dict(kind="baseline", intervals=((1,21),)), dict(kind="baseline", fade=-1),
    dict(kind="gaussian", intervals=((1,1),)), dict(kind="impulse", scope="all"),
    dict(kind="powerline", snr_db=None), dict(kind="baseline", amplitude=2.),
    dict(kind="baseline", snr_db=np.inf), dict(kind="gaussian", fade=12),
])
def test_invalid(params):
    with pytest.raises(SignalError):
        mix_noise(X, FS, NoiseConfig(**params))


def test_amplitude():
    cfg = NoiseConfig("powerline", None, 3., frequency=60, phase=.8)
    m = mix_noise(X, FS, cfg)
    np.testing.assert_allclose(m.noise, 3*np.sin(120*np.pi*T+.8), atol=1e-10)
    a = mix_noise(X, FS, NoiseConfig("gaussian", seed=1))
    b = mix_noise(X, FS, NoiseConfig("gaussian", seed=2))
    assert not np.array_equal(a.noisy, b.noisy)


def test_degenerate():
    with pytest.raises(SignalError):
        mix_noise(np.ones(10), FS, NoiseConfig("gaussian"))
    with pytest.raises(SignalError):
        restoration_metrics(X, X[:-1])
    assert np.isnan(restoration_metrics([1,1],[1,2])["snr_db"])
    assert np.isnan(restoration_metrics(X, X*0)["correlation"])
    assert np.isposinf(restoration_metrics(X,X)["snr_db"])
    assert np.isnan(compare(X,X,X)["improvement_db"])
    assert restoration_metrics(X,X+2)["rmse"] == pytest.approx(2)


def test_shared_input():
    def destroy(y):
        y[:] = 0
        return y
    x = X.copy()
    t = run_experiment(x, FS, NoiseConfig("gaussian", intervals=((1,2),)),
                       {"destroy":destroy, "identity":lambda y:y})
    np.testing.assert_array_equal(x, X)
    np.testing.assert_array_equal(t.outputs["identity"], t.mixture.noisy)
    assert set(t.metrics.region)=={"active","outside","whole"}
    assert t.metrics.query("method=='identity' and region=='active'").improvement_db.item()==0


@pytest.mark.parametrize("kind,method", [("powerline","bandstop"), ("baseline","highpass_mean"),
                                          ("impulse","median"), ("gaussian","wavelet")])
def test_recovery(kind, method):
    t = run_experiment(X, FS, NoiseConfig(kind), repeats=1)
    assert t.metrics.set_index("method").loc[method,"improvement_db"] > 0


def test_ecg():
    r = load_sample("118e24")
    _, s = benchmark_noise(r, NoiseConfig("impulse"), repeats=1)
    assert (s.ann_tp+s.ann_fn == len(r.annotations.indices)).all()
    assert s.iloc[0].shift_mae_ms == 0
    r.annotations = None
    _, s = benchmark_noise(r, NoiseConfig("gaussian"), filters={"same":lambda y:y})
    assert "ann_tp" not in s


def test_eeg():
    r = SignalRecord("test","EEG",np.stack([X*2,X]),FS,("A","B"),"µV")
    _, s = benchmark_noise(r, NoiseConfig("powerline"), "B", repeats=1)
    s = s.set_index("method")
    assert s.loc["reference","Alpha_pct"] == pytest.approx(100)
    assert s.loc["noisy","Alpha_delta_pp"] == pytest.approx(-100/11)
    assert s.loc["bandstop","rbp_mae_pp"] < .1
    with pytest.raises(SignalError):
        benchmark_noise(r, NoiseConfig("powerline"), "C")
    with pytest.raises(SignalError):
        filter_bank(FS, window=4)
