import streamlit as st
from app.components.charts import title, heading
from app.components.upload_center import upload, listing, references, drive, notices

title("Quản lý dữ liệu")
st.caption("Bản ghi chỉ được giữ trong phiên này. Tải lại toàn bộ trang có thể làm mất phiên.")
notices()
with st.container(border=True,key="panel_drop"):
    tabs = st.tabs(["Tải từ máy tính", "Mẫu tham khảo", "Google Drive"])
    with tabs[0]:
        heading("Nhập tín hiệu ECG và EEG")
        upload("library")
        st.caption("Tối đa 100 tệp và 300 MiB sau giải nén mỗi lượt. Mỗi phiên giữ tối đa 20 bản ghi hoặc 512 MiB tín hiệu.")
    with tabs[1]:
        references()
    with tabs[2]:
        drive()
listing()
