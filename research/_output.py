from pathlib import Path
import argparse
from contextlib import nullcontext

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def ecg():
    from backend.config import LAB_FS
    from backend.loaders.ecg_loader import load_sample
    parser = argparse.ArgumentParser()
    parser.add_argument("--record",choices=list(LAB_FS),default="118e24")
    return load_sample(parser.parse_args().record)


def eeg():
    from backend.loaders.google_drive import lab7_sample
    from backend.loaders.eeg_loader import load_eeg_set
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg",type=Path,help="Tệp SET cục bộ, mặc định dùng mẫu Drive")
    local = parser.parse_args().eeg
    with (nullcontext(local) if local else lab7_sample()) as path:
        return load_eeg_set(path,units="µV")


def save(folder,name,table,fig):
    output = ROOT/folder/"results/rerun"
    output.mkdir(parents=True,exist_ok=True)
    table.to_csv(output/(name+".csv"),index=False,encoding="utf-8-sig")
    fig.tight_layout()
    fig.savefig(output/(name+".png"),dpi=145)
    plt.close(fig)
    print(name,len(table),"dòng ·",output)
