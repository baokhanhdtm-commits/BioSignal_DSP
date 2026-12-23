import streamlit as st

from app.components.charts import title, heading
from app.components.library import records
from app.components.upload_center import listing, notices, upload

store = records()
a,b = st.columns([4,1], vertical_alignment="center")
with a:
    title("Tổng quan")
    st.caption("Theo dõi và phân tích tín hiệu sinh học trong phiên hiện tại.")
b.page_link("pages/library.py", label="Quản lý dữ liệu",icon=":material/folder_open:")
total = len(store)
ecg = sum(v["record"].signal_type=="ECG" for v in store.values())
done = sum(v["analyzed"] for v in store.values())
cards = [
    ("Tổng bản ghi", total, "layers", "blue"),
    ("Điện tâm đồ", ecg, "ecg_heart", "red"),
    ("Điện não đồ", total-ecg, "neurology", "purple"),
    ("Đã phân tích", done, "task_alt", "green"),
]
for col,(name,count,icon,tint) in zip(st.columns(4),cards):
    with col.container(border=True,key="panel_stat_"+tint):
        a,b = st.columns([3,1],vertical_alignment="center")
        a.metric(name,count)
        b.markdown(f":material/{icon}:")
notices()
left,right = st.columns([1.6,1])
with left.container(border=True,key="panel_drop"):
    heading("Tải dữ liệu lên")
    st.caption("Chọn nhiều tệp cùng lúc. Các tệp cùng tên sẽ được ghép tự động.")
    upload("home")
with right:
    for kind,name,info,icon in [
        ("ecg","Phân tích ECG","Đỉnh R, RR, PQRST và phân loại rung nhĩ","ecg_heart"),
        ("eeg","Phân tích EEG","Phổ Welch, FOOOF và phân loại nhóm Alzheimer","neurology")]:
        with st.container(border=True,key="panel_quick_"+kind):
            st.page_link(f"pages/{kind}.py",label=name,icon=f":material/{icon}:",width="stretch")
            st.caption(info)
listing(recent=True)
