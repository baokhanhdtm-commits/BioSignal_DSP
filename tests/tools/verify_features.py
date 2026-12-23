"""Tái lập GD6 cho sub-002 từ Drive hoặc file cục bộ."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from fooof import FOOOF
from fooof.analysis import get_band_peak_fm
from scipy.signal import welch

from backend.config import PARTICIPANTS
from labs.Lab07_EEG.epoching import create_epochs
from labs.Lab07_EEG.feature_extraction import extract_channel_features
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.relative_band_power import BANDS, EDGES, compute_relative_band_power, extract_rbp_features_per_channel
from backend.loaders.eeg_loader import load_eeg_set
from backend.loaders.google_drive import lab7_sample

OUT = Path(__file__).resolve().parents[2]/"research/EEG/results/rerun"


def verify(path, rbp, features):
    """Tính lại trực tiếp bằng lời gọi LAB7, độc lập với backend GD5 và GD6."""
    with mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR") as raw:
        assert tuple(raw.ch_names) == rbp.channels == tuple(features.table.index)
        full = raw.get_data()
        spec = raw.compute_psd(method="welch", fmin=1, fmax=40, n_fft=1024, verbose="ERROR")
        densities, freqs = spec.get_data(return_freqs=True)
        for i,name in enumerate(raw.ch_names):
            f,p = welch(full[i],500,nperseg=2000,noverlap=1000,scaling="density")
            ref = [p[(f>=a)&(f<=b)].sum()/p.sum()
                   for a,b in [(0.5,4),(4,8),(8,13),(13,25),(25,45)]]
            np.testing.assert_allclose(rbp.relative[:,i],ref,rtol=1e-10,atol=1e-14)
            model = FOOOF(peak_width_limits=[1.,8.], max_n_peaks=6, min_peak_height=.1,
                          aperiodic_mode="fixed",verbose=False)
            model.fit(freqs,densities[i]*1e12,[1.5,39.5])
            actual = features.fits[name]
            alpha = get_band_peak_fm(model,[8.,13.],select_highest=True)
            np.testing.assert_allclose(features.vector.reshape(-1,5)[i],
                                       np.r_[model.aperiodic_params_,alpha],rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose(actual.peaks,model.peak_params_,rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose([actual.r_squared,actual.error],
                                       [model.r_squared_,model.error_],atol=1e-7)
    saved = [.698343,.700884,.706993,.703000,.720055,.721322,.700211,.704232,.680365,.685555,
             .004226,.009373,.009083,.009011,.010030,.004563,.004631,.004977,.003813,.003858]
    np.testing.assert_allclose(np.r_[rbp.vector[:10],rbp.vector[-10:]],saved,rtol=0,atol=5e-7)
    cz = features.fits["Cz"]
    np.testing.assert_allclose([cz.offset,cz.exponent,cz.r_squared,cz.error],
                               [2.5873,2.1852,.9970,.0325],atol=5e-5,rtol=0)
    np.testing.assert_allclose(cz.peaks[:,[0,2]],[[8.96,1.47],[35.95,1.07]],atol=.005,rtol=0)
    np.testing.assert_allclose(cz.peaks[:,1],[.2728,.2495],atol=5e-5,rtol=0)


def heatmap(data, title, name, labels):
    fig,ax=plt.subplots(figsize=(12,4.2),layout="constrained")
    lo=data.min(axis=1,keepdims=True)
    span=np.ptp(data,axis=1,keepdims=True)
    scaled=(data-lo)/np.where(span>0,span,1)
    ax.imshow(scaled,aspect="auto",vmin=0,vmax=1,cmap="Purples")
    ax.set_xticks(range(len(labels)),labels)
    ax.set_yticks(range(5),BANDS if name=="RBP" else
                  ("Offset","Exponent","Alpha CF (Hz)","Alpha PW (log10)","Alpha BW (Hz)"))
    for (i,j),value in np.ndenumerate(data):
        ax.text(j,i,f"{value:.2f}",ha="center",va="center",fontsize=8,
                color="white" if scaled[i,j]>.58 else "#191431")
    ax.set_title(title,fontsize=15,weight="bold",pad=14,color="#203452")
    ax.set_xlabel("Màu theo từng hàng  •  Đậm hơn biểu thị giá trị lớn hơn trong cùng hàng",labelpad=12)
    ax.tick_params(length=0,pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(OUT/f"GD6-{name}.png",dpi=160)
    plt.close(fig)


def draw_fit(cz):
    fig,(ax,resid)=plt.subplots(2,1,figsize=(10,5.8),height_ratios=[3,1],
                               sharex=True,layout="constrained")
    f=cz.frequencies
    ax.axvspan(8,13,color="#eee7ff")
    ax.loglog(f,cz.observed,color="#553399",lw=1.8,label="PSD đo được")
    ax.loglog(f,cz.fitted,color="#008573",lw=1.5,label="Mô hình FOOOF")
    ax.loglog(f,cz.aperiodic,"--",color="#475569",label="Nền phi tuần hoàn")
    for cf,pw,bw in cz.peaks:
        p=np.interp(cf,f,cz.fitted)
        ax.scatter(cf,p,color="#c54c28",zorder=4,s=28)
        ax.annotate(f"{cf:.2f} Hz",(cf,p),xytext=(-7,20),ha="right",textcoords="offset points",
                    arrowprops=dict(arrowstyle="-",color="#c54c28"))
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title(f"sub-002   /   Cz      •      R² = {cz.r_squared:.4f}      •      Error = {cz.error:.4f}",
                 loc="left",fontsize=14,weight="bold")
    ax.legend(frameon=False,loc="upper right")
    resid.axhline(0,color="#67798e",lw=1)
    resid.plot(f,np.log10(cz.observed/cz.fitted),color="#553399")
    resid.set_ylabel("Sai số log₁₀")
    resid.set_xlabel("Tần số (Hz, thang log)")
    ticks=[2,3,4,5,8,10,13,20,30,40]
    resid.set_xticks(ticks, list(map(str,ticks)))
    for a in (ax,resid):
        a.grid(alpha=.18)
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"GD6-Cz.png",dpi=160)
    plt.close(fig)


def export(results, features, epochs, timeline):
    lab=results["lab"]
    for key, result in results.items():
        pd.DataFrame(result.relative.T,index=lab.channels,columns=BANDS).to_csv(
            OUT/f"GD6-RBP-{key}.csv",index_label="channel")
    features.table.to_csv(OUT/"GD6-FOOOF.csv")
    for label,block in [("RBP",lab),("FOOOF",features)]:
        pd.DataFrame([block.vector],columns=block.feature_names,index=["sub-002"]).to_csv(
            OUT/f"GD6-{label}-95.csv",index_label="participant_id")
    frames=[]
    peaks=[]
    for name,fit in features.fits.items():
        frames.append(pd.DataFrame(dict(channel=name,hz=fit.frequencies,observed=fit.observed,
                                        fitted=fit.fitted,aperiodic=fit.aperiodic)))
        for cf,pw,bw in fit.peaks:
            peaks.append([name,cf,pw,bw,8<=cf<=13])
    pd.concat(frames).to_csv(OUT/"GD6-curves.csv",index=False)
    pd.DataFrame(peaks,columns=["channel","cf_hz","pw_log10","bw_hz","alpha"]).to_csv(
        OUT/"GD6-peaks.csv",index=False)
    t=pd.DataFrame(timeline.reshape(len(epochs),-1),columns=lab.feature_names)
    t.insert(0,"start_s",epochs.times)
    t.to_csv(OUT/"GD6-RBP-epochs.csv",index=False)
    heatmap(100*lab.relative,"sub-002   /   RBP theo LAB7 (%)","RBP",lab.channels)
    heatmap(features.vector.reshape(-1,5).T,"sub-002   /   Đặc trưng FOOOF","features",lab.channels)
    draw_fit(features.fits["Cz"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--set",type=Path)
    local=parser.parse_args().set
    with (nullcontext(local) if local else lab7_sample()) as path:
        record=load_eeg_set(path,participants=PARTICIPANTS)
        if record.record_id!="sub-002_task-eyesclosed_eeg" or record.fs!=500 or record.data.shape!=(19,396550):
            raise ValueError("Cần bản ghi sub-002 của LAB7.")
        full=create_epochs(record,duration=None)
        psd=compute_channel_psd(full,"scipy",epoch_index=0)
        results={key:compute_relative_band_power(psd,key)
                 for key in ("lab","restricted","partition","integral")}
        features=extract_channel_features(compute_channel_psd(record,"mne"))
        verify(path,results["lab"],features)
    if not local and path.exists():
        raise RuntimeError("Tệp tạm chưa được dọn.")
    epochs=create_epochs(record)
    timeline=extract_rbp_features_per_channel(epochs)
    assert timeline.shape==(157,5,19) and np.isfinite(timeline).all()
    export(results,features,epochs,timeline)
    print("PASS 95 RBP, 95 FOOOF, 19 peak lists, 19 fit metrics, LAB7 cells 13 and 23")
    print(timeline.shape,features.table.status.value_counts())
    print(features.table.loc[["Fp1","O1","Cz"]].to_string())
    print(features.fits["Cz"].peaks)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    main()
