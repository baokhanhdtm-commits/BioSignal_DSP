from research._output import ecg,save,plt
from labs.Lab06_ECG.preprocessing import preprocess_ecg
import pandas as pd


def main():
    r = ecg()
    y = preprocess_ecg(r.data[0],r.fs)
    df = pd.DataFrame(dict(time_s=r.times,raw=y.original,**y.stages))
    fig,axes = plt.subplots(len(df.columns)-1,1,figsize=(11,7),sharex=True)
    for ax,k in zip(axes,df.columns[1:]):
        ax.plot(r.times,df[k],lw=1)
        ax.set_ylabel(k)
    ax.set(xlim=(0,min(10,r.duration)),xlabel="Thời gian (s)")
    save("ECG",r.record_id+"_preprocessing",df,fig)


if __name__ == "__main__":
    main()
