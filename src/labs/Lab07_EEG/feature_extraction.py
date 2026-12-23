"""Tổng hợp đặc trưng theo kênh.
LAB7_EEG.ipynb · cell 25
PSD đa kênh → bảng và vector đặc trưng.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from labs.Lab07_EEG._spectral import spectral_axes
from labs.Lab07_EEG.fooof import FitConfig, SpectralFitResult, fit_spectral_model
from backend.exceptions import SignalError

FIELDS = ("offset", "exponent", "alpha_cf_hz", "alpha_pw_log10", "alpha_bw_hz")


@dataclass
class ChannelFeatures:
    table: pd.DataFrame
    fits: dict[str, SpectralFitResult]

    @property
    def vector(self):
        return self.table[list(FIELDS)].to_numpy(dtype=float).ravel()

    @property
    def feature_names(self):
        return tuple(f"{name}_{key}" for name in self.table.index for key in FIELDS)


def extract_channel_features(psd, config=FitConfig()):
    """Giữ kênh lỗi và ô thiếu dưới dạng NaN, không gán giá trị đỉnh giả."""
    _, _, names = spectral_axes(psd)
    rows, fits = [], {}
    for name in names:
        try:
            fit = fit_spectral_model(psd, name, config)
        except SignalError as exc:
            rows.append(dict(channel=name, status="failed", warnings=str(exc)))
            continue
        fits[name] = fit
        alpha = fit.alpha_peak if fit.alpha_peak is not None else np.full(3, np.nan)
        rows.append(dict(channel=name, offset=fit.offset, exponent=fit.exponent,
                         alpha_cf_hz=alpha[0], alpha_pw_log10=alpha[1], alpha_bw_hz=alpha[2],
                         n_peaks=len(fit.peaks), n_alpha=len(fit.alpha_peaks),
                         r_squared=fit.r_squared, error=fit.error, status=fit.status,
                         warnings=" | ".join(fit.warnings)))
    columns = [*FIELDS, "n_peaks", "n_alpha", "r_squared", "error", "status", "warnings"]
    return ChannelFeatures(pd.DataFrame(rows).set_index("channel").reindex(columns=columns), fits)
