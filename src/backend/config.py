from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ECG_DIR = DATA_DIR / "ECG"
PARTICIPANTS = DATA_DIR / "metadata" / "participants.tsv"
LAB_FS = {"118e24": 360, "118e12": 360, "118e06": 360, "118e00": 360,
          "A00027_AtrialPremature": 300}
