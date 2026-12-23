from research._output import ecg,save,plt
from research.Noise.cases import CASES
from backend.services.noise_service import benchmark_noise
import pandas as pd


def main():
    r = ecg()
    from dataclasses import replace
    rows = []
    for name,cfg in CASES.items():
        if cfg.intervals and r.duration < 60:
            cfg = replace(cfg,intervals=((1,4),(8,12)))
        trial,_ = benchmark_noise(r,cfg)
        rows.append(trial.metrics.assign(case=name,scope=cfg.scope))
    df = pd.concat(rows)
    fig,ax = plt.subplots(figsize=(11,6))
    df[df.region==df.scope].pivot(index="case",columns="method",values="improvement_db").plot.bar(ax=ax)
    ax.set_ylabel("Mức cải thiện SNR (dB)")
    ax.tick_params(axis="x",rotation=0)
    save("Noise",r.record_id+"_benchmark",df,fig)


if __name__ == "__main__":
    main()
