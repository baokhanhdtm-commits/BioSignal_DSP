import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import validate_signal


def restoration_metrics(reference, estimate):
    """Công suất tham chiếu bỏ DC, sai số giữ cả lệch DC."""
    x, y = validate_signal(reference), validate_signal(estimate)
    if x.shape != y.shape:
        raise SignalError("Hai tín hiệu phải cùng độ dài.")
    mse = float(np.mean((x-y)**2))
    px = float(np.var(x)) if np.ptp(x) else 0.
    snr = corr = np.nan
    if px:
        snr = 10*(np.log10(px)-np.log10(mse)) if mse else np.inf
        if np.ptp(y):
            corr = float(np.corrcoef(x, y)[0, 1])
    return dict(snr_db=snr, mse=mse, rmse=np.sqrt(mse), correlation=corr)


def compare(reference, noisy, filtered):
    before = restoration_metrics(reference, noisy)
    after = restoration_metrics(reference, filtered)
    initial = before["snr_db"]
    gain = after["snr_db"]-initial if np.isfinite(initial) else np.nan
    return dict(snr_in_db=initial, improvement_db=gain, **after)
