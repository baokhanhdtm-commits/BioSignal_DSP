import pandas as pd
from research._output import ecg,save,plt
from backend.services.ecg_service import analyze,ECGConfig


def main():
    r = ecg()
    y,_,m = analyze(r,ECGConfig(),"Pan–Tompkins","positive")
    if m is None or not len(m.r):
        raise ValueError("Không có nhịp đủ cửa sổ.")
    df = pd.DataFrame({k:getattr(m,k.lower()) for k in "PQRST"})
    pos = df.iloc[len(df)//2].to_numpy()
    fig,ax = plt.subplots(figsize=(9,4))
    ax.plot(r.times,y,color="tomato")
    for k,i in zip("PQRST",pos):
        ax.scatter(i/r.fs,y[i])
        ax.annotate(k,(i/r.fs,y[i]),xytext=(0,8),textcoords="offset points")
    ax.set(xlim=(pos[2]/r.fs-.31,pos[2]/r.fs+.43),xlabel="Thời gian (s)",ylabel=r.units)
    save("ECG",r.record_id+"_pqrst",df.assign(source_r=m.source_r),fig)


if __name__ == "__main__":
    main()
