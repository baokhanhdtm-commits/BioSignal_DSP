"""Tái lập GD5 trên mẫu Drive, hoặc dùng --set với tệp LAB7 đã tải."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from neurodsp.spectral import compute_spectrum
from scipy.signal import welch

from backend.config import PARTICIPANTS
from labs.Lab07_EEG.epoching import create_epochs
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from backend.loaders.eeg_loader import load_eeg_set
from backend.loaders.google_drive import lab7_sample

OUT = Path(__file__).resolve().parents[2]/"research/EEG/results/rerun"
CHANNELS = ("Fp1","O1","Cz")


def check_reference(path, rec, epochs, results):
    """So sánh với các lệnh gọi trực tiếp của LAB7 trên cùng tệp."""
    with mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR") as raw:
        ref = mne.make_fixed_length_epochs(raw, duration=10, overlap=5,
                                           preload=True, verbose="ERROR")
        ref.drop_bad(verbose="ERROR")
        np.testing.assert_array_equal(epochs.starts, ref.events[:,0])
        for name in CHANNELS:
            i = rec.channel_names.index(name)
            x = raw.get_data(picks=[name])[0]
            np.testing.assert_array_equal(x,rec.data[i])
            for method in results:
                if method == "neurodsp":
                    f,p = compute_spectrum(x*1e6,rec.fs,method="welch",avg_type="mean",
                                           window="hamming",nperseg=1000,noverlap=62)
                elif method == "scipy":
                    f,p = welch(x,rec.fs,nperseg=2000,noverlap=1000,scaling="density")
                else:
                    spectrum = raw.compute_psd(method="welch",picks=[name],fmin=1,fmax=40,
                                               n_fft=1024,verbose="ERROR")
                    psds,f = spectrum.get_data(return_freqs=True)
                    p = psds[0]*1e12
                np.testing.assert_allclose(f,results[method].frequencies,atol=1e-12,rtol=0)
                np.testing.assert_allclose(p,results[method].power[i],rtol=1e-9,atol=1e-30)


def export(rec, epochs, results):
    rows = []
    for method, res in results.items():
        freq, cfg = res.frequencies, res.parameters
        table = pd.DataFrame(res.power.T, columns=rec.channel_names)
        table.insert(0,"frequency_hz",freq)
        table.to_csv(OUT/f"GD5-{method}.csv",index=False,float_format="%.12g")
        for ch,power in zip(rec.channel_names,res.power):
            use = np.flatnonzero((freq>=1)&(freq<=40))
            k = use[np.argmax(power[use])]
            rows.append(dict(record=rec.record_id, channel=ch, backend=method, fs=rec.fs,
                             unit=res.units,window=cfg["window"],nperseg=cfg["nperseg"],
                             noverlap=cfg["noverlap"],nfft=cfg["nfft"],bin_hz=cfg["bin_hz"],
                             windows=cfg["n_windows"],bins=len(freq),first_hz=freq[0],
                             last_hz=freq[-1],max_bin_1_40_hz=freq[k],density_at_max=power[k]))
    pd.DataFrame(rows).to_csv(OUT/"GD5-summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(dict(epoch=np.arange(len(epochs)),start_sample=epochs.starts,
                      stop_exclusive=epochs.starts+epochs.length,start_s=epochs.times,
                      stop_s=epochs.times+epochs.length/rec.fs)).to_csv(OUT/"GD5-epochs.csv",index=False)
    fig, axes = plt.subplots(3,1,figsize=(11,7.8),layout="constrained")
    fig.suptitle(f"EEG   /   {rec.record_id}    •    {rec.fs:g} Hz",weight="bold",fontsize=15)
    colors = ["#6440a3","#007972","#b24733"]
    for ch,color in zip(CHANNELS,colors):
        i = rec.channel_names.index(ch)
        axes[0].plot(rec.times[:2500],rec.data[i,:2500]*1e6,lw=.8,color=color,label=ch)
        res = results["neurodsp"]
        axes[1].semilogy(res.frequencies,res.power[i],lw=1.2,color=color,label=ch)
    axes[0].set(xlabel="Thời gian (s)",ylabel="Điện áp (µV)",xlim=(0,5))
    axes[0].set_title("5 giây đầu của bản ghi",loc="left",fontsize=11)
    axes[1].set_title("NeuroDSP   /   So sánh ba kênh",loc="left",fontsize=11)
    for method,color in zip(results,colors):
        res=results[method]
        p=res.power[rec.channel_names.index("Cz")]
        axes[2].semilogy(res.frequencies,p*(1e12 if res.units=="V²/Hz" else 1),
                         color=color,label=f"{method} · {res.parameters['bin_hz']:.3f} Hz",lw=1.2)
    axes[2].set_title("Cz   /   Ba cấu hình Welch quy về cùng đơn vị",loc="left",fontsize=11)
    for ax in axes[1:]:
        ax.set(xlim=(1,40),xlabel="Tần số (Hz)",ylabel="PSD (µV²/Hz)")
    for ax in axes:
        ax.autoscale(axis="y",tight=False)
        if ax is not axes[0]:
            ax.set_ylim(auto=True)
            visible=np.concatenate([line.get_ydata()[(line.get_xdata()>=1)&(line.get_xdata()<=40)]
                                    for line in ax.lines])
            ax.set_ylim(visible.min()*.7,visible.max()*1.4)
        ax.legend(loc="lower right",bbox_to_anchor=(1,1),ncols=3,fontsize=9,frameon=False)
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"GD5-EEG.png",dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set",type=Path,help="Bản sub-002 của LAB7 trên máy")
    local=parser.parse_args().set
    with (nullcontext(local) if local else lab7_sample()) as path:
        rec=load_eeg_set(path,participants=PARTICIPANTS)
        if rec.record_id != "sub-002_task-eyesclosed_eeg" or rec.data.shape != (19,396550) or rec.fs!=500:
            raise ValueError("Tệp không đúng mẫu sub-002 của LAB7.")
        epochs=create_epochs(rec)
        full=create_epochs(rec,duration=None)
        results={name:compute_channel_psd(full,name,epoch_index=0) for name in ("neurodsp","scipy","mne")}
        check_reference(path,rec,epochs,results)
        print(rec.data.shape,rec.fs,len(epochs),epochs.tail_samples,rec.metadata["storage"])
        print("channel samples, epoch starts and 9 PSD comparisons passed")
    if not local and path.exists():
        raise RuntimeError("Tệp tạm chưa được dọn.")
    export(rec,epochs,results)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    main()
