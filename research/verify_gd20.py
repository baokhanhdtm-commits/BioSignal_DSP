"""Run from project root with python -m research.verify_gd20 D:/DSP/LAB6."""
from pathlib import Path
from io import BytesIO
import argparse
import zipfile

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from backend.services.ml_service import ROOT, _bundle, predict_features
from backend.loaders.ecg_loader import load_sample
from labs.Lab06_ECG.ml_features import ecg_features
from labs.Lab07_EEG.ml_features import alpha_flags


def verify(folder, eeg_set=None):
    def archive(stamp):
        path, = folder.glob(f"*{stamp}Z-1-001.zip")
        with zipfile.ZipFile(path) as z:
            return {Path(n).name: z.read(n) for n in z.namelist() if not n.endswith("/")}

    def table(data, name):
        return pd.read_csv(BytesIO(data[name + ".csv"]), index_col=0, float_precision="round_trip")

    features = table(archive("20261222T082918"), "ecg_features")
    ref = table(archive("20261222T101142"), "test_predictions")
    if not ref.index.is_unique or len(ref) != 1167:
        raise ValueError("Sai tập GD16")
    result = predict_features("ecg", features.loc[ref.index])
    np.testing.assert_array_equal(result.label, ref.prediction)
    np.testing.assert_allclose(result.score, ref.score_A, atol=1e-12, rtol=0)
    # The bundled PhysioNet sample uses 1000 ADC units/mV. This is not a general MAT default.
    sample = load_sample("A00027_AtrialPremature")
    row, _ = ecg_features(sample.data[0]/1000., sample.fs)
    np.testing.assert_allclose(list(row.values()), features.loc["A00027"], atol=1e-10, rtol=0)
    print("ECG PASS", len(ref), "max score error", abs(result.score-ref.score_A).max(),
          "A00027 max feature error", abs(pd.Series(row)-features.loc["A00027"]).max(), flush=True)

    folder_eeg = ROOT / "eeg"
    cases = pd.read_csv(folder_eeg/"test_cases/synthetic.csv", float_precision="round_trip")
    model, cols = _bundle("eeg")
    preds = predict_features("eeg", cases[cols])
    np.testing.assert_array_equal(preds.label.eq("A"), cases.expected_class)
    np.testing.assert_allclose(preds.score, cases.expected_score, atol=1e-10, rtol=0)
    sources = archive("20261222T112114")
    expected = table(sources, "alpha_flags19")
    index = table(sources, "eeg_index").loc[expected.index]
    if expected.shape != (65, 19) or not expected.index.is_unique:
        raise ValueError("Sai tập GD17.5")
    psds = archive("20261222T103118")
    rows = []
    for i, key in enumerate(expected.index, 1):
        with np.load(BytesIO(psds[key+".npz"]), allow_pickle=False) as data:
            rows.append(alpha_flags(data["psd"]))
        if i % 10 == 0:
            print("FOOOF", i, "/ 65", flush=True)
    actual = pd.DataFrame(rows, index=expected.index)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    y = index.Group.eq("A").astype(int)
    scores = predict_features("eeg", actual)
    rebuilt = clone(model).fit(expected, y)
    np.testing.assert_array_equal(scores.label.eq("A"), rebuilt.predict(expected))
    error = abs(scores.score-rebuilt.decision_function(expected)).max()
    np.testing.assert_allclose(error, 0, atol=1e-10)
    print("EEG PASS 1235 flags, 4 synthetic cases, 65 refit predictions, max score error", error)
    if eeg_set is None:
        print("No external EEG test. Real EEG verification starts at GD17 PSD.")
        return
    from hashlib import sha256
    from backend.loaders.eeg_loader import load_eeg_set
    from labs.Lab07_EEG.ml_features import CHANNELS, mean_psd

    record = load_eeg_set(eeg_set, channels=CHANNELS)
    if record.fs != 500 or record.record_id not in expected.index:
        raise ValueError("Cần bản ghi GD17 gốc 500 Hz thuộc nhóm A/C.")
    with np.load(BytesIO(psds[record.record_id+".npz"]), allow_pickle=False) as data:
        if sha256(record.data.tobytes()).hexdigest() != str(data["signal"]):
            raise ValueError("Khác tín hiệu gốc GD17.")
        spectrum, qc = mean_psd(record.data*1e6, record.metadata["events"])
        np.testing.assert_allclose(spectrum, data["psd"], rtol=1e-7, atol=1e-10)
        flags = alpha_flags(spectrum)
        np.testing.assert_equal(np.array(list(flags.values())), expected.loc[record.record_id].values)
        print("SET PASS", record.record_id, qc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--eeg-set", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        verify(args.folder, args.eeg_set)
