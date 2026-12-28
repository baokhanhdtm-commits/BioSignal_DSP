import streamlit as st
import plotly.graph_objects as go
import numpy as np
from app.components.export_csv import csv
from app.components.metrics import metrics
from app.components.charts import header, heading, line, plot, window, TEAL, SLATE
from app.components.data_selector import current
from app.components.ecg_noise_benchmark import show_ecg_noise_benchmark
from labs.Noise_Laboratory.noise_generation import NoiseConfig
from backend.services.noise_service import benchmark_noise

NOISE = {"Điện lưới":"powerline","Gaussian":"gaussian","Trôi nền":"baseline","Xung":"impulse"}
FILTERS = {"bandstop":"Chặn dải","highpass":"Thông cao","highpass_mean":"Thông cao + bù trung bình",
           "heartpy":"HeartPy","wavelet":"Wavelet","median":"Trung vị"}


@st.cache_data(scope="session",max_entries=2,show_spinner="Đang so sánh sáu bộ lọc…")
def trial(token,_record,channel,cfg):
    return benchmark_noise(_record,cfg,channel)


slot = header("Thực nghiệm DSP","Noise Laboratory")
mode = st.radio("Chế độ thực nghiệm", ["Thử trên một bản ghi", "Benchmark rung nhĩ"],
                horizontal=True, key="noise_mode")
if mode == "Benchmark rung nhĩ":
    show_ecg_noise_benchmark()
    st.stop()

with st.container(border=True,key="panel0"):
    a,b,c,d = st.columns(4)
    kind = a.selectbox("Tín hiệu",["ECG","EEG"])
    token,r = current(kind)
    chan = b.selectbox("Kênh",r.channel_names)
    noise = NOISE[c.selectbox("Loại nhiễu",list(NOISE))]
    block = d.selectbox("Phạm vi",["Liên tục","Từng đoạn"])=="Từng đoạn"
    st.caption(f"{r.record_id} · {r.fs:g} Hz · {r.duration:g} s · Đổi bản ghi ở trang phân tích {kind}.")
    a,b,c,d = st.columns(4)
    snr = a.selectbox("Cách đặt mức",["SNR (dB)","Biên độ"])=="SNR (dB)"
    db = b.number_input("SNR mục tiêu (dB)",-30.,80.,10.) if snr else None
    amp = None if snr else b.number_input("Biên độ",min_value=.000001,value=1.,format="%.6f")
    freq,phase,density,seed = None,0.,.005,42
    if noise in ("powerline","baseline"):
        freq = c.number_input("Tần số (Hz)",min_value=.01,value=50. if noise=="powerline" else .3)
        phase = d.number_input("Pha (rad)",value=0.)
    else:
        seed = c.number_input("Seed",0,2**31-1,42)
        if noise=="impulse":
            density = d.number_input("Mật độ (%)",.01,100.,.5)/100
    intervals,fade = (),0.
    if block:
        a,b = st.columns([3,1])
        text = a.text_input("Khoảng nhiễu (s), ví dụ 1-3, 5-8",value="1-3, 5-8")
        fade = b.number_input("Biên mềm (s)",min_value=0.,value=.1)
        try:
            intervals = tuple(tuple(map(float,p.split("-"))) for p in text.split(","))
        except ValueError:
            st.error("Nhập từng cặp bắt đầu và kết thúc theo giây, cách nhau bằng dấu phẩy.")
            st.stop()
cfg = NoiseConfig(noise,db,amp,freq,phase,seed,density,intervals,fade,"active" if block else "whole")
res,scores = trial(token,r,chan,cfg)
with st.container(border=True,key="panel1"):
    a,b = st.columns([2,1],vertical_alignment="center")
    with a:
        heading("Tham chiếu, tín hiệu có nhiễu và sau lọc")
    method = b.selectbox("Bộ lọc hiển thị",list(FILTERS),format_func=FILTERS.get,
                         index={"powerline":0,"gaussian":4,"baseline":2,"impulse":5}[noise])
    sl = window(r,10,"noise")
    t = np.arange(sl.start,sl.stop)/r.fs
    fig = go.Figure()
    for x,label,color in [(res.mixture.noisy,"Có nhiễu","#e99346"),
                          (res.mixture.reference,"Tham chiếu",SLATE),
                          (res.outputs[method],"Sau lọc",TEAL)]:
        line(fig,t,x[sl],label,color,1.3)
    plot(fig,r.units,height=330)
    region = st.radio("Vùng đánh giá",res.metrics.region.unique().tolist(),
                 format_func=lambda k:{"whole":"Toàn bộ","active":"Trong đoạn","outside":"Ngoài đoạn"}[k],
                 horizontal=True,index=int(block))
    part = res.metrics[res.metrics.region==region]
    row = part[part.method==method].iloc[0]
    fmt = lambda v: "—" if np.isnan(v) else ("∞" if np.isinf(v) else f"{v:.2f}")
    metrics([("SNR vào (dB)",fmt(row.snr_in_db)),("SNR ra (dB)",fmt(row.snr_db)),
             ("Cải thiện (dB)",fmt(row.improvement_db)),("RMSE",f"{row.rmse:.4g}"),
             ("Tương quan",fmt(row.correlation))])
    st.caption("Tham chiếu là bản ghi trước khi thêm nhiễu. Với chế độ từng đoạn, SNR mục tiêu áp dụng trên vùng bật.")
with st.container(border=True,key="panel2"):
    heading("Đánh giá bộ lọc")
    st.dataframe(part,hide_index=True)
    heading("Đặc trưng trên toàn bản ghi")
    st.dataframe(scores,hide_index=True)
    st.caption("Thời gian đo bằng ms trên toàn chuỗi. " + ("shift so với đỉnh tham chiếu, ann so với nhãn." if kind=="ECG" else "Độ lệch RBP theo điểm phần trăm."))
    table = res.metrics.merge(scores.assign(region="whole"),how="outer",on=["method","region"])
    csv(slot,table.assign(record=r.record_id,channel=chan,config=str(cfg)),"noise-"+kind)
