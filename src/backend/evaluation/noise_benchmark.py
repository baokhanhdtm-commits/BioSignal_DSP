"""Đánh giá đặc trưng trên chuỗi liên tục, không nối các khoảng rời nhau."""
import numpy as np
import pandas as pd

from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.relative_band_power import compute_relative_band_power, BANDS
from backend.evaluation.peak_metrics import evaluate_r_peaks
from backend.models import SignalRecord


def feature_scores(record, channel, outputs, detector=detect_r_pan_tompkins, tolerance_ms=50):
    fs = record.fs
    rows = []
    if record.signal_type == "ECG":
        peaks = {key: detector(x, fs).indices for key, x in outputs.items()}
        targets = {"shift": peaks["reference"]}
        if record.annotations is not None:
            targets["ann"] = record.annotations.indices
        for name, indices in peaks.items():
            row = dict(method=name, detected=len(indices), detector=detector.__name__,
                       tolerance_ms=tolerance_ms)
            for label, ref in targets.items():
                s = evaluate_r_peaks(indices, ref, fs, tolerance_ms, "optimal",
                                     n_samples=record.n_samples)
                for field in ("tp", "fp", "fn", "mae_samples", "mae_ms", "f1"):
                    row[label+"_"+field] = getattr(s, field)
            rows.append(row)
    else:
        def bands(x):
            single = SignalRecord(record.record_id, "EEG", x[None, :], fs,
                                  (channel,), record.units)
            return compute_relative_band_power(compute_channel_psd(single)).vector
        ref = bands(outputs["reference"])
        for name, x in outputs.items():
            value = ref if name == "reference" else bands(x)
            delta = (value-ref)*100
            row = dict(method=name, rbp_mae_pp=np.mean(np.abs(delta)))
            for b, ratio, difference in zip(BANDS, value, delta):
                row[b+"_pct"] = ratio*100
                row[b+"_delta_pp"] = difference
            rows.append(row)
    return pd.DataFrame(rows)
