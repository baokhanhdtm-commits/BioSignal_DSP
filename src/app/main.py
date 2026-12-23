from pathlib import Path
import streamlit as st
from app.components.sidebar import sidebar

st.set_page_config(page_title="BioSignal DSP", page_icon=":material/ecg_heart:",
                   layout="wide", initial_sidebar_state="expanded")
st.html(Path(__file__).parent / "assets" / "style.css")
routes = [
    ("home", "Tổng quan", "dashboard"),
    ("library", "Quản lý dữ liệu", "folder_open"),
    ("ecg", "Phân tích ECG", "ecg_heart"),
    ("eeg", "Phân tích EEG", "neurology"),
    ("compare", "So sánh thuật toán", "balance"),
    ("noise", "Thực nghiệm DSP", "science"),
]
FILES = {'home': 'overview', 'library': 'library', 'ecg': 'ecg', 'eeg': 'eeg', 'noise': 'noise_lab', 'compare': 'comparison'}
pages = [st.Page(f"pages/{FILES[path]}.py", title=title, icon=f":material/{icon}:",
                 url_path=path, default=i==0) for i,(path,title,icon) in enumerate(routes)]
page = st.navigation(pages, position="hidden")
sidebar(pages,page)
try:
    page.run()
except (ValueError, OSError, RuntimeError, EOFError) as exc:
    st.error(f"Không thể xử lý cấu hình này. {exc}")
