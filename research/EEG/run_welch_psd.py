import pandas as pd
from research._output import eeg,save,plt
from backend.services.comparison_service import spectra


def main():
    r = eeg()
    name = "Cz" if "Cz" in r.channel_names else r.channel_names[0]
    rows = []
    fig,ax = plt.subplots(figsize=(10,5))
    for method,p in spectra(r,name).items():
        ax.semilogy(p.frequencies,p.power[0],label=method)
        rows.append(pd.DataFrame(dict(channel=name,method=method,hz=p.frequencies,power=p.power[0])))
    ax.set(xlim=(1,40),xlabel="Hz",ylabel="µV²/Hz",title=name)
    ax.legend()
    save("EEG","welch_psd",pd.concat(rows),fig)


if __name__ == "__main__":
    main()
