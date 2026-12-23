from labs.Lab06_ECG.preprocessing import ECGConfig, DenoiseConfig, preprocess_ecg
from labs.Lab06_ECG.rpeak_threshold import detect_r_threshold
from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins
from labs.Lab06_ECG.rpeak_wavelet import detect_r_wavelet
from labs.Lab06_ECG.rr_bpm import calculate_rr_bpm
from labs.Lab06_ECG.pqrst import extract_pqrst
from backend.evaluation.peak_metrics import evaluate_r_peaks


METHODS = {"Pan–Tompkins":detect_r_pan_tompkins,"Ngưỡng":detect_r_threshold,
           "Wavelet":detect_r_wavelet}


def analyze(record,cfg,method,polarity):
    y = preprocess_ecg(record.data[0],record.fs,cfg).filtered
    peaks = METHODS[method](y,record.fs,polarity=polarity).indices
    morph = extract_pqrst(y,peaks,record.fs,polarity=polarity) if len(peaks) else None
    return y,peaks,morph
