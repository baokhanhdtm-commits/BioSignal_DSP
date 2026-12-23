"""Đối chiếu số liệu EEG thật. Không sửa báo cáo giai đoạn trước."""
from pathlib import Path
import numpy as np
import pandas as pd

from labs.Lab07_EEG.epoching import create_epochs
from labs.Lab07_EEG.feature_extraction import extract_channel_features,FIELDS
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.relative_band_power import compute_relative_band_power
from backend.services.noise_service import benchmark_noise
from backend.loaders.eeg_loader import load_eeg_set
from backend.loaders.google_drive import lab7_sample
from research.Noise.cases import CASES
from tests.tools.verify_features import verify

ROOT = Path(__file__).resolve().parents[2]/"research"


def run():
    with lab7_sample() as path:
        rec = load_eeg_set(path,units="µV")
        assert rec.data.shape==(19,396550) and len(create_epochs(rec,10,5))==157
        rbp = compute_relative_band_power(compute_channel_psd(rec))
        features = extract_channel_features(compute_channel_psd(rec,"mne"))
        verify(path,rbp,features)
        print("PASS LAB7 direct Welch, FOOOF, 19 channels, 157 epochs")
    assert not path.exists()
    print("PASS temporary SET removed")
    for name,values,cols,tol in [("RBP-lab",rbp.relative.T,rbp.bands,1e-10),
            ("FOOOF",features.table[list(FIELDS)].to_numpy(),FIELDS,1e-5)]:
        baseline = pd.read_csv(ROOT/"EEG"/"results"/f"GD6-{name}.csv",index_col="channel")
        y = baseline.loc[list(rec.channel_names),list(cols)].to_numpy()
        np.testing.assert_allclose(values,y,rtol=0,atol=tol,equal_nan=True)
        print("PASS",name,values.size,"max abs error",np.nanmax(abs(values-y)))
    for case,cfg in CASES.items():
        res,scores = benchmark_noise(rec,cfg,"Cz",repeats=1)
        for name,df in [("metrics",res.metrics.drop(columns="filter_ms")),("features",scores)]:
            ref = pd.read_csv(ROOT/"Noise"/"results"/f"GD7-EEG-{name}.csv")
            expected = ref.loc[ref.case==case,df.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(df,expected,check_dtype=False,atol=1e-8,rtol=1e-8)
        print("PASS Cz",case,len(res.metrics),"metrics rows",len(scores),"feature rows")


if __name__=="__main__":
    run()
