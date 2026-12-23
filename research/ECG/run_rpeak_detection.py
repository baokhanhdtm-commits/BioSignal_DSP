import pandas as pd
from research._output import ecg,save,plt
from labs.Lab06_ECG.preprocessing import preprocess_ecg
from backend.evaluation.ecg_benchmark import DETECTORS
from backend.evaluation.peak_metrics import evaluate_r_peaks


def main():
    r = ecg()
    y = preprocess_ecg(r.data[0],r.fs).filtered
    fig,axes = plt.subplots(3,1,figsize=(11,7),sharex=True)
    rows = []
    for ax,detect in zip(axes,DETECTORS):
        out = detect(y,r.fs)
        rows.append(pd.DataFrame(dict(method=out.method,sample=out.indices,time_s=out.times)))
        if r.annotations is not None:
            score = evaluate_r_peaks(out.indices,r.annotations.indices,r.fs)
            print(out.method,"F1 (%)",score.f1)
        ax.plot(r.times,y,color="tomato")
        ax.scatter(out.times,y[out.indices],s=13)
        ax.set(title=out.method,xlim=(0,10))
    ax.set_xlabel("Thời gian (s)")
    save("ECG",r.record_id+"_rpeaks",pd.concat(rows),fig)


if __name__ == "__main__":
    main()
