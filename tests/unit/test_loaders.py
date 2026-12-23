from hashlib import sha256

import numpy as np
import pytest
from scipy.io import savemat

from backend.config import DATA_DIR, ECG_DIR, PARTICIPANTS
from backend.exceptions import SignalError
from backend.loaders.ecg_loader import load_ecg_csv, load_ecg_mat, load_sample
from backend.loaders.eeg_loader import load_participants
from backend.loaders.validation import validate_annotations


def test_sample_integrity():
    entries = (DATA_DIR / "SHA256SUMS").read_text().splitlines()
    assert len(entries) == 10
    for entry in entries:
        digest, name = entry.split("  ")
        assert sha256((DATA_DIR.parent / name).read_bytes()).hexdigest().upper() == digest


@pytest.mark.parametrize("rid", ["118e24", "118e12", "118e06", "118e00"])
def test_csv(rid):
    rec = load_sample(rid)
    assert rec.data.shape == (1, 43200)
    assert rec.duration == 120 and rec.fs == 360
    peaks = rec.annotations.indices
    expected = (167, 229, 43115) if rid == "118e24" else (162, 73, 42973)
    assert (len(peaks), peaks[0], peaks[-1]) == expected
    np.testing.assert_array_equal(rec.data[0], np.loadtxt(rec.source))


def test_heartpy():
    import heartpy as hp
    rec = load_sample("118e24")
    x = hp.get_data(rec.source)
    np.testing.assert_array_equal(x, rec.data[0])
    y = hp.remove_baseline_wander(x, rec.fs, cutoff=0.05)
    assert y.shape == x.shape and np.isfinite(y).all()


def test_mat():
    rec = load_sample("A00027_AtrialPremature")
    assert rec.data.shape == (1, 9000) and rec.annotations is None
    assert (rec.fs, rec.duration, rec.data.min(), rec.data.max()) == (300, 30, -719, 368)


def test_mat_key(tmp_path):
    path = tmp_path / "other.mat"
    savemat(path, {"a": np.arange(20), "val": np.zeros((2, 4))})
    for key in ["missing", "val"]:
        with pytest.raises(SignalError):
            load_ecg_mat(path, 200, key)
    assert load_ecg_mat(path, 200, "a").n_samples == 20


def test_metadata():
    df = load_participants(PARTICIPANTS)
    assert df.participant_id.nunique() == 88
    assert df.Group.value_counts().to_dict() == {"A": 36, "C": 29, "F": 23}


@pytest.mark.parametrize("content", ["a\n1", "participant_id\na\na", "participant_id\n"])
def test_invalid_metadata(tmp_path, content):
    path = tmp_path / "test.tsv"
    path.write_text(content)
    with pytest.raises(SignalError):
        load_participants(path)


@pytest.mark.parametrize("content", ["", "x", "1,2", "NaN", "Inf", "1\n\n2"])
def test_invalid_csv(tmp_path, content):
    path = tmp_path / "test.csv"
    path.write_text(content)
    with pytest.raises(SignalError):
        load_ecg_csv(path, 360)


@pytest.mark.parametrize("peaks", [[-1], [10], [3, 3], [5, 2], [1.5], [np.nan]])
def test_invalid_peaks(peaks):
    with pytest.raises(SignalError):
        validate_annotations(peaks, 10)


def test_wrong_pair():
    with pytest.raises(SignalError, match="Annotation"):
        load_ecg_csv(ECG_DIR / "118e24.csv", 360, ECG_DIR / "118e00_ann.csv")


def test_empty_annotations(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("1\n2")
    ann = tmp_path / "a_ann.csv"
    ann.write_text("")
    assert load_ecg_csv(path, 1).annotations is None
    assert load_ecg_csv(path, 1, ann).annotations.indices.size == 0
