"""Chạy tại thư mục project bằng python -m tests.tools.verify_ecg."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from labs.Lab06_ECG.pqrst import extract_pqrst
from labs.Lab06_ECG.preprocessing import ECGConfig, preprocess_ecg
from labs.Lab06_ECG.rr_bpm import calculate_rr_bpm
from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from backend.loaders.ecg_loader import load_sample

OUT = Path(__file__).resolve().parents[2]/"research/ECG/results/rerun"


def analyze(name, cfg):
    rec = load_sample(name)
    x = preprocess_ecg(rec.data[0], rec.fs, cfg).filtered
    r = detect_r_pan_tompkins(x, rec.fs).indices
    return rec, x, calculate_rr_bpm(r, rec.fs, n_samples=x.size)


def plot_rhythm(records):
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, sharey=True,
                             layout="constrained")
    fig.suptitle("LAB6   /   BPM tức thời trong 30 giây đầu", weight="bold", fontsize=16)
    for ax, (name, y) in zip(axes, records):
        short = y.rules.short_rr_mask
        ax.plot(y.times, y.instant_bpm, ".-", color="#17658c", lw=1.4, label="BPM tức thời")
        ax.scatter(y.times[short], y.instant_bpm[short], color="#b52a45", s=36,
                   zorder=3, label="Kết thúc RR ngắn")
        ax.axhline(y.mean_bpm, ls="--", color="#00776e", label="BPM trung bình toàn bản ghi")
        ax.set_xlim(0,30)
        ax.set_ylabel("BPM")
        ax.set_title(name, loc="left", fontsize=11, weight="bold")
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].legend(ncols=3, loc="lower right", bbox_to_anchor=(1,1), fontsize=9, frameon=False)
    axes[1].set_xlabel("Thời gian (s)")
    fig.savefig(OUT/"GD4-RR.png", dpi=150)
    plt.close(fig)


def plot_morphology(rec, x, m):
    fig, (ax, lower) = plt.subplots(2, 1, figsize=(11, 6.6), layout="constrained")
    fig.suptitle("118e24   /   Hình thái ECG sau ba tầng lọc", weight="bold", fontsize=16)
    keep = [i for i,r in enumerate(m.source_r) if r not in m.warnings]
    start = next(i for i in keep if i+1 in keep and i+2 in keep)
    sel = slice(start, start+3)
    region = slice(m.r[start]-int(.32*rec.fs), m.r[start+2]+int(.40*rec.fs))
    ax.plot(rec.times[region],x[region],lw=1.4,color="#274665")
    ax.margins(x=.01,y=.22)
    for label,indices,color in zip("PQRST",(m.p,m.q,m.r,m.s,m.t),
                                   ["#00756d","#9858a1","#bd2343","#2066b3","#9a5c00"]):
        for j in indices[sel]:
            ax.scatter(j/rec.fs,x[j],color=color,s=23,zorder=3)
            ax.annotate(label,(j/rec.fs,x[j]),xytext=(0,-15 if label in "QS" else 8),
                        textcoords="offset points",ha="center",color=color,weight="bold")
    ax.set_xlabel("Thời gian (s)")
    ax.set_title("Ba chu kỳ liên tiếp không có cảnh báo cửa sổ",loc="left",fontsize=11)
    seg = m.segments
    t = np.arange(seg.qt.shape[1])*1000/rec.fs
    lower.plot(t,seg.qt_aligned.T,color="#4e82ae",lw=.65,alpha=.10)
    lower.fill_between(t,seg.qt_mean-seg.qt_std,seg.qt_mean+seg.qt_std,
                       color="#08776d",alpha=.18,label="±1 độ lệch chuẩn")
    lower.plot(t,seg.qt_mean,color="#005f59",lw=2,label="Trung bình")
    lower.set_title(f"Chồng {len(m.r)} đoạn từ Q, trừ biên độ tại Q",loc="left",fontsize=11)
    lower.set_xlabel("Thời gian tính từ Q (ms)")
    lower.legend(frameon=False,fontsize=9)
    for axis in (ax,lower):
        axis.set_ylabel("Biên độ (đơn vị gốc)")
        axis.grid(alpha=.18)
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(OUT/"GD4-PQRST.png",dpi=150)
    plt.close(fig)


def main():
    summary, intervals, records, beats = [], [], [], []
    presets = [
        ("45", ECGConfig(wavelet=None), ["118e24","118e12","118e06","118e00"]),
        ("48", ECGConfig(bandstop=None,wavelet=None), ["118e24","A00027_AtrialPremature"]),
    ]
    for cell,cfg,names in presets:
        for name in names:
            rec,x,y = analyze(name,cfg)
            label = Path(rec.source).name
            flags = y.rules
            summary.append(dict(cell=cell,record_file=label,fs=rec.fs,n_r=len(y.r_indices),
                                n_rr=len(y.rr_seconds),mean_rr_s=y.mean_rr,mean_bpm=y.mean_bpm,
                                std_bpm=y.std_bpm,min_bpm=y.instant_bpm.min(),max_bpm=y.instant_bpm.max(),
                                short_count=int(flags.short_rr_mask.sum()),short_pct=100*flags.short_rr_ratio,
                                flag=flags.flag,triggered="|".join(flags.triggered)))
            intervals.append(pd.DataFrame(dict(cell=cell,record_file=label,start_sample=y.r_indices[:-1],
                                               end_sample=y.r_indices[1:],start_s=y.r_indices[:-1]/rec.fs,
                                               end_s=y.times,rr_s=y.rr_seconds,bpm=y.instant_bpm,
                                               short_threshold_s=flags.short_threshold_s,short=flags.short_rr_mask)))
            if cell=="48":
                records.append((name,y))
    plot_rhythm(records)
    for snap,cfg in [(False,ECGConfig(wavelet=None)),(True,ECGConfig())]:
        rec,x,y = analyze("118e24",cfg)
        m = extract_pqrst(x,y.r_indices,rec.fs,snap=snap)
        positions = {int(v):i for i,v in enumerate(m.source_r)}
        distances = m.intervals_ms
        for r in y.r_indices:
            row = dict(record_file="118e24.csv",preset="cell58" if snap else "cell52_55",
                       source_r=r,rejected=m.rejected.get(r,""),warnings="|".join(m.warnings.get(r,())))
            if r in positions:
                i = positions[r]
                row.update({k:getattr(m,k)[i] for k in "pqrs"})
                row.update(qs_ms=distances["qs"][i],pr_ms=distances["pr"][i])
                if snap:
                    row.update(t=m.t[i],rt_ms=distances["rt"][i])
                else:
                    row["warnings"] = "|".join(v for v in m.warnings.get(r,()) if v!="uncertain_t")
            beats.append(row)
        if snap:
            plot_morphology(rec,x,m)
    for key,table in [("summary",pd.DataFrame(summary)),("RR",pd.concat(intervals)),
                      ("PQRST",pd.DataFrame(beats))]:
        table.to_csv(OUT/f"GD4-{key}.csv",index=False,float_format="%.9g")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    main()
