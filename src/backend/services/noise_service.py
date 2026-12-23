"""Chạy bộ lọc và đo ảnh hưởng lên đỉnh R hoặc RBP của cùng một kênh."""


from labs.Lab06_ECG.rpeak_pan_tompkins import detect_r_pan_tompkins


from labs.Noise_Laboratory.noise_filtering import run_experiment
from labs.Noise_Laboratory.noise_generation import NoiseConfig
from backend.exceptions import SignalError


from backend.evaluation.noise_benchmark import feature_scores


def benchmark_noise(record, config: NoiseConfig, channel=None, *, filters=None,
                    repeats=3, detector=detect_r_pan_tompkins, tolerance_ms=50):
    channel = record.channel_names[0] if channel is None else channel
    if channel not in record.channel_names:
        raise SignalError("Kênh không có trong bản ghi.")
    x = record.data[record.channel_names.index(channel)]
    trial = run_experiment(x, record.fs, config, filters, repeats)
    scores = feature_scores(record, channel, {"reference": x, **trial.outputs},
                            detector, tolerance_ms)
    return trial, scores
