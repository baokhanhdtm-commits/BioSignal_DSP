"""Chạy python -m tests.tools.verify_noise [--eeg đường_dẫn.set]."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.loaders.ecg_loader import load_sample
from backend.loaders.eeg_loader import load_eeg_set
from backend.loaders.google_drive import lab7_sample
from research.Noise.cases import CASES
from backend.services.noise_service import benchmark_noise
from backend.evaluation.ecg_benchmark import benchmark_r_peaks, export_benchmark

OUT = Path(__file__).resolve().parents[2]/"research/Noise/results/rerun"


def run(record, name):
    all_rows, features = [], []
    fig, axes = plt.subplots(5, 1, figsize=(12, 11), layout="constrained")
    for ax, (case, cfg), method in zip(axes, CASES.items(),
            ("bandstop", "wavelet", "highpass_mean", "median", "bandstop")):
        trial, scores = benchmark_noise(record, cfg, repeats=5)
        m = trial.metrics
        target = m[(m.region == cfg.scope) & (m.method == "noisy")].iloc[0]
        assert abs(target.snr_db-cfg.snr_db) < .1
        meta = dict(case=case, record=name, channel=record.channel_names[0],
                    fs=record.fs, units=record.units, seed=cfg.seed, scope=cfg.scope,
                    target_db=cfg.snr_db, scale=trial.mixture.scale)
        all_rows.append(m.assign(**meta))
        features.append(scores.assign(**meta))
        t = record.times
        a, b = {"baseline": (5,15), "intermittent": (9.75,10.75)}.get(case,(10,12))
        if case == "impulse":
            c = t[np.flatnonzero(trial.mixture.noise)[0]]
            a, b = max(0,c-.5), c+.5
        idx = (t >= a) & (t < b)
        for trace, label, color in [(trial.mixture.noisy, "Có nhiễu", "#db9463"),
                                    (trial.mixture.reference, "Tham chiếu", "#20385c"),
                                    (trial.outputs[method], "Sau lọc", "#009688")]:
            ax.plot(t[idx], trace[idx], lw=1.05, label=label, color=color)
        ax.set_title(f"{case}   /   {method}", loc="left", fontsize=11)
        ax.grid(alpha=.18)
        ax.set_ylabel(record.units)
    axes[0].legend(ncol=3, loc="lower right", fontsize=8)
    axes[-1].set_xlabel("Thời gian (s)")
    fig.suptitle(name+"   ·   "+record.channel_names[0]+"   |   Ví dụ lọc theo loại nhiễu")
    fig.savefig(OUT/f"GD7-{record.signal_type}.png", dpi=145)
    plt.close(fig)
    for key, tables in (("metrics", all_rows), ("features", features)):
        table = pd.concat(tables, ignore_index=True)
        table.to_csv(OUT/f"GD7-{record.signal_type}-{key}.csv", index=False, encoding="utf-8-sig")
    print(name, "OK", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg")
    args = parser.parse_args()
    run(load_sample("118e24"), "118e24.csv")
    export_benchmark(benchmark_r_peaks(), OUT/"GD7-R-peaks.csv")
    with (nullcontext(args.eeg) if args.eeg else lab7_sample()) as path:
        rec = load_eeg_set(path, channels=["Cz"], units="µV")
    run(rec, rec.record_id)
