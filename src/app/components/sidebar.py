import streamlit as st


def sidebar(pages, page):
    with st.sidebar:
        st.html('<div class="brand"><i class="pulse"></i>BioSignal DSP</div>')
        for i, item in enumerate(pages):
            if i in (0, 2, 4):
                st.html(f'<div class="nav22">{["Dữ liệu", "Phân tích", "Nghiên cứu DSP"][i//2]}</div>')
            with st.container(key="nav_active" if item.url_path==page.url_path else "nav_"+str(i)):
                st.page_link(item, width="stretch")
        st.divider()
        st.caption("Dùng cho học tập và nghiên cứu tín hiệu y sinh.")
