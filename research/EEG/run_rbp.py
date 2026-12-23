import pandas as pd
from research._output import eeg,save,plt
from labs.Lab07_EEG.welch_psd import compute_channel_psd
from labs.Lab07_EEG.relative_band_power import compute_relative_band_power


def main():
    r = eeg()
    rbp = compute_relative_band_power(compute_channel_psd(r))
    df = pd.DataFrame(rbp.relative.T,index=r.channel_names,columns=rbp.bands)
    fig,ax = plt.subplots(figsize=(11,5))
    (df*100).plot.bar(ax=ax)
    ax.set_ylabel("Công suất tương đối (%)")
    save("EEG","rbp",df.rename_axis("channel").reset_index(),fig)


if __name__ == "__main__":
    main()
