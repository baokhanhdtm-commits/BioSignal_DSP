from pathlib import Path
import ast
import importlib
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_labs_without_ui():
    for p in (ROOT/"src/labs").rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in ("streamlit","app","ui")
            if isinstance(node,ast.Import):
                assert not any(n.name.split(".")[0] in ("streamlit","app","ui") for n in node.names)


@pytest.mark.parametrize("module",[
    "ECG.run_preprocessing","ECG.run_rpeak_detection","ECG.run_rr_bpm","ECG.run_pqrst",
    "EEG.run_welch_psd","EEG.run_rbp","EEG.run_fooof","Noise.run_noise_benchmark"])
def test_standalone_entry(module):
    assert callable(importlib.import_module("research."+module).main)


def test_all_labs_in_mapping():
    mapping = (ROOT/"docs/lab_mapping/05_Algorithm_Mapping.md").read_text(encoding="utf-8-sig")
    for p in (ROOT/"src/labs").rglob("*.py"):
        if p.name!="__init__.py":
            assert p.relative_to(ROOT).as_posix() in mapping
