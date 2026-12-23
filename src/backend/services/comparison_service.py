from backend.evaluation.ecg_benchmark import benchmark_r_peaks, RECORDS
from labs.Lab07_EEG.welch_psd import compute_channel_psd


def bench(tol,match):
    return benchmark_r_peaks(tolerance_ms=tol,method=match)


def spectra(record,channel):
    return {k:compute_channel_psd(record,k,channels=[channel],units="µV")
            for k in ["scipy","neurodsp","mne"]}
