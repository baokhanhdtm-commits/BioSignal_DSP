import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from app.components.export_csv import csv
from app.components.charts import header, heading, plot, line, TEAL, PURPLE, BLUE
from app.components.data_selector import current
from backend.services import comparison_service as service
from backend.services.comparison_service import RECORDS

@st.cache_data(show_spinner="Đang đo ba bộ dò trên bốn bản ghi…",max_entries=6)
def bench(tol,match):
    return service.bench(tol,match)

@st.cache_data(scope="session",show_spinner=False,max_entries=5)
def spectra(token,_record,channel):
    return service.spectra(_record,channel)

slot = header("So sánh thuật toán")
kind = st.segmented_control("Tác vụ",["ECG · Đỉnh R","EEG · Welch"],default="ECG · Đỉnh R",
                           required=True,label_visibility="collapsed")
if kind.startswith("ECG"):
    with st.container(border=True,key="panel0"):
        a,b,c,d = st.columns(4)
        rec = a.selectbox("Bản ghi có nhãn",RECORDS)
        tol = b.selectbox("Dung sai (ms)",[25,50,75,100],1)
        match = c.selectbox("Ghép đỉnh",["lab","optimal"],
                             format_func=lambda x:"LAB 6" if x=="lab" else "Tối ưu")
        metric = d.selectbox("Chỉ số",["f1_pct","se_pct","ppv_pct","mae_ms","median_ms"],
            format_func=lambda x:dict(f1_pct="F1 (%)",se_pct="Độ nhạy (%)",ppv_pct="PPV (%)",
                                       mae_ms="Sai lệch (ms)",median_ms="Thời gian (ms)")[x])
    full = bench(tol,match)
    df = full[full.record==rec]
    with st.container(border=True,key="panel1"):
        heading(f"Trước và sau tiền xử lý · {rec}")
        fig = go.Figure()
        for k,label,color in [("raw","Tín hiệu gốc",BLUE),("filtered","Sau lọc",TEAL)]:
            part = df[df.state==k]
            fig.add_bar(x=part.detector,y=part[metric],name=label,marker_color=color,
                        texttemplate="%{y:.2f}",textposition="outside")
        fig.update_layout(bargap=.34)
        plot(fig,"%" if metric.endswith("pct") else "ms","Bộ dò",340)
        st.dataframe(df[["state","detector","tp","fp","fn","se_pct","ppv_pct","f1_pct","mae_ms","median_ms"]],hide_index=True)
        st.caption("Bốn bản ghi chuẩn LAB 6 có nhãn. Thời gian là trung vị 5 lượt đo bộ dò. CSV gồm cả 24 cấu hình.")
    csv(slot,full.assign(record=full.record+".csv"),"benchmark-ECG")
else:
    token,r = current("EEG")
    with st.container(border=True,key="panel2"):
        heading("Phổ Welch trên toàn bản ghi")
        channel = st.selectbox("Kênh EEG",r.channel_names)
        st.caption(f"{r.record_id} · {r.fs:g} Hz · Cùng đơn vị và cùng khoảng 1–40 Hz")
        fig = go.Figure()
        rows = []
        for (name,p),color in zip(spectra(token,r,channel).items(),[TEAL,PURPLE,BLUE]):
            sel = (p.frequencies>=1)&(p.frequencies<=40)
            f,y = p.frequencies[sel],p.power[0,sel]
            line(fig,f,y,name,color)
            rows.append(dict(backend=name,channel=channel,peak_hz=f[y.argmax()] if y.any() else None,
                             **{k:p.parameters[k] for k in ("window","nfft","bin_hz","n_windows")}))
        fig.update_yaxes(type="log")
        plot(fig,"µV²/Hz","Tần số (Hz)",370)
        table = pd.DataFrame(rows)
        st.dataframe(table,hide_index=True)
        st.caption("Cấu hình cửa sổ, độ dài FFT và chồng lấn khác nhau theo LAB 7. Đỉnh phổ là bin có PSD lớn nhất trong dải hiển thị.")
        csv(slot,table,"benchmark-EEG")
