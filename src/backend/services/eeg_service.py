from labs.Lab07_EEG.epoching import create_epochs
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.relative_band_power import compute_relative_band_power
from labs.Lab07_EEG.feature_extraction import extract_channel_features


def spectrum(epochs,i,mode):
    if mode=="FOOOF":
        psd = compute_channel_psd(epochs,"mne",epoch_index=i)
        return psd,extract_channel_features(psd)
    psd = compute_channel_psd(epochs,epoch_index=i,units="µV")
    return psd,compute_relative_band_power(psd)
