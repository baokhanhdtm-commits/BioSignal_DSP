import pandas as pd
from research._output import ecg,save,plt
from backend.services.ecg_service import analyze,ECGConfig
from labs.Lab06_ECG.rr_bpm import calculate_rr_bpm


def main():
    r = ecg()
    _,idx,_ = analyze(r,ECGConfig(),"Pan–Tompkins","positive")
    rr = calculate_rr_bpm(idx,r.fs)
    df = pd.DataFrame(dict(time_s=rr.times,RR_s=rr.rr_seconds,BPM=rr.instant_bpm,short=rr.rules.short_rr_mask))
    print("BPM trung bình",rr.mean_bpm,"· Cờ LAB 6",rr.rules.flag)
    fig,axes = plt.subplots(2,1,figsize=(11,5),sharex=True)
    for ax,k in zip(axes,["RR_s","BPM"]):
        ax.plot(rr.times,df[k],color="teal")
        ax.set_ylabel(k)
    ax.set_xlabel("Thời gian (s)")
    save("ECG",r.record_id+"_rr_bpm",df,fig)


if __name__ == "__main__":
    main()
