"""Inference for the two frozen Colab models. No arbitrary model paths."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd

from backend.config import DATA_DIR
from backend.services.signal_quality import prepare_record

ROOT = DATA_DIR / "private" / "models"
MODELS = {
    "ecg": ("ecg_af_model.joblib", "b7c607ece61e060ca57af44d4ed0b0465ba22a536e73192963d2bdeac45c6889"),
    "eeg": ("eeg_model.joblib", "3dda6e89160e1ba2054ec10baca247fcf35d3d7c664ebca29e5055bc412d777f"),
}


@lru_cache(maxsize=2)
def _bundle(kind):
    filename, expected = MODELS[kind]
    folder = ROOT / kind
    raw = (folder / filename).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Sai SHA256 của mô hình đã duyệt.")
    model = joblib.load(BytesIO(raw))
    if kind == "ecg":
        config = json.loads((folder / "model_config.json").read_bytes())
        columns = config["features"]
        if config["threshold"] != .39:
            raise ValueError("Sai ngưỡng GD16.")
    else:
        columns = json.loads((folder / "feature_schema.json").read_bytes())["columns"]
    if list(model.feature_names_in_) != columns or list(model.classes_) != [0, 1]:
        raise ValueError("Sai thứ tự biến hoặc nhãn.")
    return model, columns


def predict_features(kind, frame):
    """Strict feature API. Scores are not calibrated probabilities."""
    model, columns = _bundle(kind)
    if not isinstance(frame, pd.DataFrame) or list(frame) != columns or frame.empty:
        raise ValueError("Sai tên hoặc thứ tự đặc trưng.")
    x = frame.astype(float)
    if np.isinf(x.values).any() or x.isna().all(axis=1).any():
        raise ValueError("Dữ liệu không hợp lệ.")
    if kind == "eeg":
        if not x.fillna(0).isin([0, 1]).all().all() or x.isna().sum(axis=1).max() > 1:
            raise ValueError("Cờ Alpha sai hoặc quá một kênh fit lỗi.")
        scores = model.decision_function(x)
        labels = np.where(model.predict(x) == 1, "A", "C")
    else:
        scores = model.predict_proba(x)[:, 1]
        labels = np.where(scores >= .39, "A", "N")
    return pd.DataFrame({"label": labels, "score": scores}, index=x.index)


def predict_prepared(prepared):
    """Only score the unmodified GD20 features after all quality gates pass."""
    if prepared["status"] != "READY" or prepared["quality"]["review"]:
        return dict(prepared, status="REVIEW", label=None, score=None)
    kind = prepared["kind"]
    classes = {"N": "Normal", "A": "AF"} if kind == "ecg" else {"C": "Control", "A": "Alzheimer"}
    row = predict_features(kind, pd.DataFrame([prepared["features"]])).iloc[0]
    return dict(prepared, status="OK", label=classes[row.label], score=float(row.score))


def predict_record(record):
    return predict_prepared(prepare_record(record))
