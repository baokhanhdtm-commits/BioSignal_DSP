import streamlit as st
from app.components.ml_panel import demo, result_view
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from backend.services.ecg_service import (ECGConfig, DenoiseConfig, METHODS, analyze as process_ecg,
                                          calculate_rr_bpm, evaluate_r_peaks)
from app.components.export_csv import csv
from app.components.metrics import metrics
from app.components.charts import header, heading, plot, line, window, RED, TEAL, BLUE, SLATE
from app.components.data_selector import current,source

@st.cache_data(scope="session",max_entries=6,show_spinner=False)
def analyze(token,_r,cfg,method,polarity):
    return process_ecg(_r,cfg,method,polarity)


from app.components.upload_center import require_record
from app.components.library import mark_analyzed

require_record("ECG")
slot = header("Phân tích ECG", "", lambda: source("ECG"))
token,r = current("ECG")

from app.components.quality import quality_panel, entry
from backend.services.ml_service import predict_prepared
from app.components.data_selector import commit


a,b = st.columns([4,1],vertical_alignment="center")
a.text(f"{r.record_id}   ·   {r.fs:g} Hz   ·   {r.duration:g} s   ·   {r.units}   ·   1 kênh")
b.page_link("pages/library.py", label="Tải ECG", icon=":material/upload:")
if r.metadata.get("ml_demo"):
    st.info("Tín hiệu mô phỏng dùng để kiểm thử.")
st.html('<div class="flow24">01　Dữ liệu　 →　 02　Tiền xử lý　 →　 03　Đặc trưng　 →　 04　Phân loại</div>')
report = entry(token,r)["input"]
if report.dsp:
    quality_panel(token,r)
    st.stop()

top = st.container()
trace = st.container()
overview, filters, features, ml = st.tabs(["Tổng hợp", "Tiền xử lý", "Đặc trưng", "Machine Learning"])
with filters:
    heading("Cấu hình DSP")
    st.caption("Thay đổi tại đây chỉ tác động đến biểu đồ và thống kê DSP. Random Forest dùng tín hiệu gốc.")
    a,b,c,d = st.columns([1.4,1.25,1,1.55],vertical_alignment="bottom")
    stop = a.checkbox("Chặn dải 45–55 Hz",value=r.fs>110,disabled=r.fs<=110,help="Butterworth hai chiều bậc 4")
    base = b.selectbox("Khử trôi nền",["HeartPy","Thông cao","Tắt"])
    wave = c.selectbox("Wavelet",["db4","sym4","db6","Tắt"])
    method = d.selectbox("Phát hiện đỉnh R",list(METHODS))
    with st.popover("Tùy chỉnh tín hiệu",icon=":material/tune:"):
        a=b=c=st
        polarity = a.radio("Hướng đỉnh R",["positive","negative"],horizontal=True,
                           format_func=lambda v:"Dương" if v=="positive" else "Âm")
        length = b.selectbox("Cửa sổ hiển thị (s)",[5,10,20,30],1)

cfg = ECGConfig(bandstop=(45.,55.) if stop else None,
                baseline={"HeartPy":"heartpy","Thông cao":"highpass","Tắt":None}[base],
                cutoff=.5 if base=="Thông cao" else .05,
                wavelet=DenoiseConfig(wavelet=wave) if wave!="Tắt" else None)
y,idx,m = analyze(token,r,cfg,method,polarity)
fs = r.fs
table = pd.DataFrame({"R_sample":idx,"time_s":idx/fs,"amplitude":y[idx]})
table["RR_s"] = table.time_s.diff()
table["BPM"] = 60/table.RR_s
if m is not None and len(m.r):
    points = pd.DataFrame({k+"_sample_refined":getattr(m,k.lower()) for k in "PQRST"})
    points["R_sample"] = m.source_r
    table = table.merge(points,how="left",on="R_sample")

rr = calculate_rr_bpm(idx,fs) if len(idx)>=2 else None
with top:
    with st.container(border=True,key="panel_stats24"):
        summary_slot = st.container()
    with summary_slot:
        stats = st.empty()
    def draw_stats(sqi):
        metrics([("Đỉnh R",len(idx)),("BPM trung bình",f"{rr.mean_bpm:.1f}" if rr else "—"),
                 ("RR trung bình",f"{rr.mean_rr*1000:.0f} ms" if rr else "—"),
                 ("SQI · ML", sqi)])
    with ml:
        heading("Chất lượng đầu vào · ECG gốc")
        prepared = quality_panel(token,r,automatic=True)
        if st.button("Dùng mẫu mô phỏng ECG",key="demo_ml_ECG"):
            commit("ECG",demo("ECG"))
    ready = prepared and prepared["status"]=="READY"
    with stats.container():
        draw_stats(f"{prepared['quality']['sqi']:.3f}" if prepared else "—")
    left, right = st.columns([2,1],vertical_alignment="center")
    left.caption(f"DSP · {method} · {wave} · Toàn bản ghi   |   ML · Random Forest V1 · Chỉ dùng trong nghiên cứu")
    run = right.button("Chạy phân tích tự động",key="run_ml_ECG",type="primary",
                       width="stretch",disabled=not ready)
    if report.ml:
        st.caption("ML chưa khả dụng · " + " ".join(report.ml))
    elif not prepared or prepared["status"]!="READY":
        st.warning("Tạm dừng phân loại. Xem nguyên nhân ở thẻ Machine Learning.")
    if run and prepared and prepared["status"]=="READY":
        st.session_state.pop("ml_result_ECG",None)
        try:
            st.session_state["ml_result_ECG"] = token,predict_prepared(prepared)
        except (OSError,ValueError,RuntimeError,ImportError,EOFError) as exc:
            st.error(f"Không thể chạy mô hình. {exc}")
    saved = st.session_state.get("ml_result_ECG")
    if saved and saved[0]==token and prepared and prepared["status"]=="READY":
        result = saved[1]
        score = result["score"]
        label = "Rung nhĩ (AF)" if result["label"]=="AF" else "Nhịp bình thường (N)"
        with st.container(border=True,key="panel_score24"):
            heading(f"Mô hình dự đoán · {label}　 /　 Điểm AF {score:.4f}")
            st.html(f'<div class="scale24"><i style="left:{score*100}%"></i></div><div class="ticks24">0<span>Ngưỡng 0,39</span>1</div>')
            st.caption("Điểm ≥ 0,39 được xếp vào nhóm AF. Điểm chưa hiệu chuẩn thành xác suất. Không dùng để chẩn đoán.")
        with ml:
            result_view(st.empty(),r,result)
        mark_analyzed(token)
with features:
    heading("Đặc trưng ML · Bộ dò cố định GD14")
    if prepared:
        f=prepared["features"]
        metrics([(name, f"{f[k]:.2f}") for name,k in [("RMSSD (ms)","rmssd_ms"),("SDRR (ms)","sdrr_ms"),
                 ("pRR50 (%)","prr50_pct"),("SD1 / SD2","sd1_sd2")]])
        st.dataframe(pd.DataFrame({"Đặc trưng":list(f),"Giá trị":list(f.values())}),hide_index=True)
    else:
        st.info("Cần tín hiệu tương thích để trích xuất 23 đặc trưng ML.")
    if rr and len(rr.rr_seconds)>=3:
        heading("Poincaré · Các khoảng RR liên tiếp của bộ dò DSP")
        ms = np.asarray(rr.rr_seconds)*1000
        fig = go.Figure(go.Scatter(x=ms[:-1],y=ms[1:],mode="markers",marker_color=TEAL))
        fig.update_yaxes(scaleanchor="x",scaleratio=1)
        plot(fig,"RR tiếp theo (ms)","RR hiện tại (ms)",legend=False)
with trace:
    csv(slot,table,"ECG")
    with st.container(border=True,key="panel1"):
        label, nav = st.columns([2,1],vertical_alignment="center")
        with label:
            heading("Tín hiệu ECG và các đỉnh R")
        with nav:
            view = window(r,length,"ecg")
        a,b,c,d = st.columns(4)
        show_raw = a.checkbox("Tín hiệu gốc")
        filtered = b.checkbox("Sau lọc", True)
        peaks = c.checkbox("Đỉnh R", True)
        markers = d.checkbox("PQRST")
        t = np.arange(view.start,view.stop)/fs
        fig = go.Figure()
        if show_raw:
            line(fig,t,r.data[0,view],"Tín hiệu gốc",SLATE,1)
        if filtered or not show_raw:
            line(fig,t,y[view],"ECG phân tích",RED)
        visible = idx[(idx>=view.start)&(idx<view.stop)]
        if peaks:
            fig.add_scatter(x=visible/fs,y=y[visible],mode="markers",name="Đỉnh R",
                        marker=dict(color=BLUE,size=8))
        if markers and m is not None:
            for name in "PQRST":
                pos = np.asarray(getattr(m,name),dtype=int)
                pos = pos[(pos>=view.start)&(pos<view.stop)]
                fig.add_scatter(x=pos/fs,y=y[pos],mode="markers+text",text=[name]*len(pos),
                                textposition="top center",name=name,marker_size=6)
        plot(fig,r.units,height=285)
        if not filtered:
            st.caption("Các mốc đánh dấu lấy từ tín hiệu đã lọc. Khi tắt cả hai đường, hiển thị đường sau lọc.")
        st.caption(f"{r.record_id}  ·  {fs:g} Hz  ·  {r.duration:g} s  ·  Thống kê toàn bản ghi")

if rr is None:
    overview.warning("Chưa đủ hai đỉnh R. Đổi bộ dò hoặc hướng đỉnh trong Tiền xử lý.")
else:
    with overview:
        left,right = st.columns(2)
        with left.container(border=True,key="panel2"):
            heading("Khoảng RR theo thời gian")
            fig = go.Figure()
            mask = (rr.times>=view.start/fs)&(rr.times<view.stop/fs)
            fig.add_scatter(x=rr.times[mask],y=rr.rr_seconds[mask],mode="lines+markers",
                            line_color=TEAL,name="RR")
            plot(fig,"RR (s)",height=235,legend=False)
        with right.container(border=True,key="panel3"):
            heading("Một nhịp tim phóng to")
            if len(m.r):
                k = np.argmin(abs(m.r-(view.start+view.stop)/2))
                pos = np.array([getattr(m,v)[k] for v in "pqrst"])
                clip = np.arange(max(0,min(pos[0]-10,m.r[k]-int(.3*fs))),
                                 min(len(y),max(pos[-1]+10,m.r[k]+int(.45*fs))))
                fig = go.Figure()
                line(fig,clip/fs,y[clip],"ECG",RED)
                fig.add_scatter(x=pos/fs,y=y[pos],mode="markers+text",text=list("PQRST"),
                                marker_color=BLUE,cliponaxis=False,textposition=["top center","middle left","top center","middle right","top center"],name="PQRST")
                fig.update_yaxes(range=[min(y[clip])-.12*np.ptp(y[clip]),max(y[clip])+.23*np.ptp(y[clip])])
                plot(fig,r.units,height=235,legend=False)
            else:
                st.info("Chưa có nhịp đủ cửa sổ PQRST.")
        with st.container(border=True,key="panel4"):
            flags = {"none":"Không vượt ngưỡng","low":"BPM trung bình thấp","high":"BPM trung bình cao",
                     "variable":"Biến thiên lớn"}
            st.caption(f"Quy tắc LAB 6 · {flags[rr.rules.flag]} · RR ngắn {rr.rules.short_rr_ratio:.1%} · Chỉ dùng trong thực hành.")
            if r.annotations is not None:
                s = evaluate_r_peaks(idx,r.annotations.indices,fs)
                st.write(f"Đối chiếu nhãn ±50 ms · TP {s.tp} · FP {s.fp} · FN {s.fn} · F1 {s.f1:.2f}%")
            st.caption(f"PQRST dùng cực trị R đã tinh chỉnh. {len(m.rejected)} nhịp bị loại, {len(m.warnings)} nhịp cần kiểm tra cửa sổ.")
            with st.expander("Bảng RR, BPM và vị trí PQRST theo mẫu"):
                st.dataframe(table,hide_index=True)


    mark_analyzed(token)
