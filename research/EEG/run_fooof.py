from research._output import eeg,save,plt
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.feature_extraction import extract_channel_features


def main():
    r = eeg()
    features = extract_channel_features(compute_channel_psd(r,"mne"))
    if not features.fits:
        raise ValueError("Không có kênh khớp mô hình.")
    fit = features.fits.get("Cz",next(iter(features.fits.values())))
    fig,ax = plt.subplots(figsize=(10,5))
    for series,label in [(fit.observed,"PSD"),(fit.fitted,"FOOOF"),(fit.aperiodic,"Nền")]:
        ax.semilogy(fit.frequencies,series,label=label)
    ax.set(title=fit.channel,xlabel="Hz",ylabel="µV²/Hz")
    ax.legend()
    save("EEG","fooof",features.table.reset_index(),fig)


if __name__ == "__main__":
    main()
