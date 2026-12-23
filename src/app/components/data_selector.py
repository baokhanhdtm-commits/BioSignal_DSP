from pathlib import Path
from tempfile import TemporaryDirectory
from app.components.library import register, activate

import numpy as np
import streamlit as st

from backend.config import LAB_FS
from backend.loaders.physionet import load_physionet_ecg
from backend.loaders.ecg_loader import load_sample, load_ecg_mat, load_ecg_csv
from backend.loaders.eeg_loader import load_eeg_set
from backend.loaders.google_drive import lab7_sample
from backend.models import SignalRecord


@st.cache_data(show_spinner=False)
def sample(name):
    if name != "demo":
        return load_sample(name)
    fs = 500
    t = np.arange(60*fs)/fs
    rng = np.random.default_rng(42)
    data = np.array([a*np.sin(2*np.pi*f*t)+3*np.sin(2*np.pi*6*t)
                     +2*np.sin(2*np.pi*18*t)+rng.normal(0,4,len(t))
                     for a,f in [(4,9),(12,10),(7,11)]])
    return SignalRecord("EEG mô phỏng","EEG",data,fs,("Fp1","O1","Cz"),"µV")


def current(kind):
    if "record_"+kind in st.session_state:
        return st.session_state["record_"+kind]
    token = "118e24" if kind=="ECG" else "demo"
    return token,sample(token)


def commit(kind, record):
    origin = "Mô phỏng" if record.metadata.get("ml_demo") or record.record_id=="EEG mô phỏng" else "Đã mở"
    key, _ = register(record, origin)
    activate(key)
    st.rerun()


def read_upload(kind, files, fs, units="Đơn vị gốc"):
    with TemporaryDirectory() as folder:
        paths = {}
        for item in files:
            path = Path(folder)/Path(item.name).name
            ext = path.suffix.lower()
            if ext in paths or ext not in (".set",".fdt",".csv",".mat",".hea"):
                raise ValueError("Kiểm tra số lượng và định dạng tệp.")
            path.write_bytes(item.getbuffer())
            paths[ext] = path
        if kind=="EEG" and set(paths) in ({".set"}, {".set",".fdt"}):
            if ".fdt" in paths and paths[".set"].stem != paths[".fdt"].stem:
                raise ValueError("Tên SET và FDT phải cùng mã bản ghi.")
            try:
                return load_eeg_set(paths[".set"], units="µV")
            except (OSError, ValueError, EOFError) as exc:
                raise ValueError("Không đọc được EEG liên tục. Nếu SET lưu dữ liệu ngoài, chọn cả SET và FDT cùng tên. "
                                 "Kiểm tra định dạng EEGLAB và kích thước tệp.") from exc
        if set(paths)=={".fdt"}:
            raise ValueError("Thiếu SET. Chọn thêm tệp SET cùng tên với FDT.")
        if set(paths)=={".hea"}:
            raise ValueError("Thiếu MAT. Chọn thêm tệp MAT cùng tên với HEA.")
        if kind=="ECG" and set(paths)=={".mat",".hea"}:
            if paths[".mat"].stem != paths[".hea"].stem:
                raise ValueError("Tên MAT và HEA phải cùng mã bản ghi.")
            return load_physionet_ecg(paths[".mat"])
        if kind=="ECG" and set(paths)=={".csv"}:
            try:
                return load_ecg_csv(paths[".csv"],fs,units=units)
            except (OSError, ValueError) as exc:
                raise ValueError("CSV cần một cột số hữu hạn, không tiêu đề, không ô trống, NaN hoặc Inf.") from exc
        if kind=="ECG" and set(paths)=={".mat"}:
            try:
                return load_ecg_mat(paths[".mat"],fs,units=units)
            except (OSError, ValueError, EOFError) as exc:
                raise ValueError("MAT cần biến val một kênh chứa số hữu hạn. Kiểm tra tệp và đơn vị.") from exc
        raise ValueError("Chưa có tệp tín hiệu phù hợp.")


def source(kind):
    token,r = current(kind)
    label = "Mô phỏng" if r.record_id=="EEG mô phỏng" or r.metadata.get("ml_demo") else r.record_id.split("_")[0][:14]
    with st.popover(label,icon=":material/database:",width="stretch",key="source"+token):
        st.write(f"**{r.record_id}** · {r.fs:g} Hz · {r.duration:.2f} s")
        fs = None
        units = "Đơn vị gốc"
        if kind=="ECG":
            name = st.selectbox("Mẫu LAB 6",list(LAB_FS),
                                index=list(LAB_FS).index(r.record_id) if r.record_id in LAB_FS else 0)
            if st.button("Mở bản ghi",key="ecg_read"):
                commit(kind,sample(name))
            st.caption("PhysioNet 2017 · Chọn cùng lúc MAT và HEA. Ứng dụng tự đọc tần số và hệ số chuyển đổi.")
            files = st.file_uploader("ECG cá nhân",type=["mat","hea","csv"],accept_multiple_files=True)
            if not any(f.name.lower().endswith(".hea") for f in files):
                st.caption("CSV một cột hoặc MAT biến val. Chỉ chọn mV nếu dữ liệu đã quy đổi.")
                fs = st.number_input("Tần số lấy mẫu của tệp (Hz)",1.,100000.,360.)
                if st.checkbox("Giá trị trong tệp đã ở đơn vị mV"):
                    units = "mV"
        else:
            if st.button("Tải sub-002 từ Drive",icon=":material/cloud_download:"):
                with st.spinner("Đang kiểm tra mẫu LAB 7…"):
                    with lab7_sample() as path:
                        rec = load_eeg_set(path,units="µV")
                commit(kind,rec)
            st.caption("Mẫu Drive khoảng 31 MiB. Tệp tạm được dọn sau khi đọc.")
            if st.button("Dùng EEG mô phỏng"):
                commit(kind,sample("demo"))
            files = st.file_uploader("EEGLAB liên tục (.set và .fdt nếu có)",
                                     type=["set","fdt"],accept_multiple_files=True)
        if st.button("Mở tệp đã chọn",disabled=not files):
            try:
                record = read_upload(kind,files,fs,units)
            except (ValueError, OSError, EOFError, TypeError, IndexError) as exc:
                st.error(f"Chưa đổi bản ghi. {exc}")
            else:
                commit(kind,record)
