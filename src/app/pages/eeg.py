import numpy as np
import pandas as pd
import streamlit as st
from app.components.eeg_map import render_map
from app.components.ml_panel import demo, result_view
from app.components.quality import quality_panel, entry
from backend.services.ml_service import predict_prepared
from app.components.data_selector import commit
import plotly.graph_objects as go

from app.components.export_csv import csv
from app.components.metrics import metrics
from app.components.charts import header, heading, plot, line, PURPLE, TEAL, SLATE
from app.components.data_selector import current, source
from backend.services.eeg_service import create_epochs, spectrum as calculate_spectrum


@st.cache_data(scope="session",max_entries=10,show_spinner=False)
def spectrum(token, _ep, i, mode, *, start_sample, length, overlap):
    # Streamlit bỏ qua _ep khi tạo khóa, nên truyền riêng các thông số theo mẫu.
    return calculate_spectrum(_ep,i,mode)


from app.components.upload_center import require_record
from app.components.library import mark_analyzed

require_record("EEG")
slot = header("Phân tích EEG", "", lambda: source("EEG"))
token,r = current("EEG")

a,b = st.columns([4,1],vertical_alignment="center")
a.text(f"{r.record_id}   ·   {r.fs:g} Hz   ·   {r.duration:g} s   ·   {r.units}")
b.page_link("pages/library.py", label="Tải EEG", icon=":material/upload:")
st.html('<div class="flow24">01　Dữ liệu　 →　 02　Phân tích phổ　 →　 03　Đặc trưng Alpha　 →　 04　Phân loại</div>')
if entry(token,r)["input"].dsp:
    quality_panel(token,r)
    st.stop()

summary = st.container()
with st.container(border=True, key="panel_eeg_quality"):
    prepared = quality_panel(token,r,automatic=True)
    ready = prepared is not None and prepared["status"] == "READY"
    if r.metadata.get("ml_demo"):
        st.info("Tín hiệu mô phỏng dùng để kiểm thử.")
    a,b = st.columns(2)
    run = a.button("Chạy phân tích tự động", type="primary", icon=":material/play_arrow:",
                   disabled=not ready, width="stretch", key="run_ml_EEG")
    if b.button("Dùng mẫu mô phỏng EEG", icon=":material/experiment:",
                width="stretch", key="demo_ml_EEG"):
        commit("EEG",demo("EEG"))
    st.caption("SVM dùng toàn bản ghi với epoch 10 s, chồng 5 s. Các tùy chọn xem phổ bên dưới chỉ áp dụng cho DSP.")
    key = "ml_result_EEG"
    if not ready or run or st.session_state.get(key,(None,))[0] != token:
        st.session_state.pop(key,None)
    if prepared and prepared["status"] == "REVIEW":
        st.session_state[key] = (token,prepared)
    if run and ready:
        try:
            st.session_state[key] = (token,predict_prepared(prepared))
        except (ValueError,RuntimeError,OSError,EOFError,ImportError) as exc:
            st.error(f"Chưa thể phân loại EEG. {exc}")
    prediction = st.session_state.get(key,(token,None))[1]
    if prediction and prediction["status"] == "OK":
        group = {"Alzheimer":"Alzheimer (A)", "Control":"Đối chứng (C)"}[prediction["label"]]
        st.info(f"Nhóm dự đoán **{group}** · Điểm SVM {prediction['score']:+.4f} · Ngưỡng 0 · Chỉ dùng cho nghiên cứu, không dùng để chẩn đoán.")

names = list(r.channel_names)
with st.container(border=True,key="panel0"):
    a,b,c,d = st.columns([1.3,1,1,1])
    channel = a.selectbox("Kênh phân tích",names,index=names.index("O1") if "O1" in names else 0)
    duration = b.selectbox("Độ dài epoch",[v for v in [10,5,20,30] if v<=r.duration]+[None],
                           format_func=lambda v:f"{v} s" if v else "Toàn bộ")
    overlap = c.selectbox("Chồng lấn (s)",[duration/2,0] if duration else [0])
    ep = create_epochs(r,duration,overlap)
    i = int(d.number_input(f"Epoch / {len(ep)}",1,len(ep),1))-1
    q = prepared["quality"] if prepared else None
    with summary:
        metrics([("Điện cực",len(names)),("Epoch ML",q["epochs"] if q else "—"),
                 ("Epoch đạt",q["usable"] if q else "—"),
                 ("Tỷ lệ giữ",f"{q['retained']:.1%}" if q else "—")])
    start = ep.starts[i]
    seconds = ep.length/r.fs
    st.caption(f"{r.record_id}  ·  {r.fs:g} Hz  ·  {len(names)} kênh  ·  {start/r.fs:g}–{(start+ep.length)/r.fs:g} s  ·  Bỏ {len(ep.dropped)} đoạn")
with st.container(border=True,key="panel1"):
    a,b = st.columns([1.3,2],vertical_alignment="center")
    with a:
        heading("Tín hiệu EEG đa kênh")
    defaults = list(dict.fromkeys([n for n in ["Fp1","O1","Cz"] if n in names]+[channel]))
    chosen = b.multiselect("Kênh hiển thị",names,default=defaults,max_selections=6,
                           label_visibility="collapsed",key="channels"+token)
    if chosen:
        fig = go.Figure()
        n = min(ep.length,round(30*r.fs))
        t = (start+np.arange(n))/r.fs
        for j,name in enumerate(chosen[::-1]):
            x = ep.get(i)[names.index(name),:n]
            fig.add_scatter(x=t,y=j+(x-x.mean())/max(float(np.ptp(x))*1.1,1e-12),
                            name=name,mode="lines",line=dict(width=1.1,color=PURPLE),
                            customdata=x,hovertemplate="%{x:.3f} s · %{customdata:.2f} µV")
        fig.update_yaxes(tickvals=list(range(len(chosen))),ticktext=chosen[::-1])
        plot(fig,height=105+48*len(chosen),legend=False)
        st.caption("Từng kênh được căn giữa và co theo biên độ riêng. Rê chuột để xem µV."+
                   (" Hiển thị 30 giây đầu, tính phổ trên toàn đoạn." if seconds>30 else ""))
    else:
        st.info("Chọn ít nhất một kênh để vẽ tín hiệu.")
with st.container(border=True,key="panel2"):
    mode = st.segmented_control("Phân tích",["PSD & RBP","FOOOF","Topomap","Đặc trưng","Machine Learning"],default="PSD & RBP",
                                label_visibility="collapsed",required=True)
    if mode == "Machine Learning":
        heading("Phân loại EEG · SVM RBF")
        st.caption("Lọc 0,5–45 Hz → Epoch đạt → Welch → FOOOF → 19 cờ Alpha → SVM RBF")
        if prediction:
            result_view(slot,r,prediction)
        elif ready:
            st.info("Chọn Chạy phân tích tự động ở đầu trang để xem kết quả.")
        else:
            st.warning("Bản ghi chưa đủ điều kiện phân loại. Xem kiểm tra đầu vào ở trên.")
    elif mode == "Đặc trưng":
        heading("Đỉnh Alpha 8–13 Hz theo điện cực · Toàn bản ghi")
        if prepared:
            f = prepared["features"]
            frame = pd.DataFrame({"Điện cực":[k[6:] for k in f],"Cờ Alpha":list(f.values())})
            frame["Kết quả"] = frame["Cờ Alpha"].map({1:"Có đỉnh",0:"Không có đỉnh"}).fillna("Không khớp được phổ")
            st.caption(f"{q['alpha']}/19 điện cực có đỉnh Alpha · {q['failed']} lỗi FOOOF. Cờ Alpha biểu thị sự hiện diện của đỉnh, không đo công suất.")
            st.dataframe(frame,hide_index=True,width="stretch")
            csv(slot,frame,"EEG-Alpha")
        else:
            st.info("Cần bản ghi tương thích với mô hình 19 điện cực để trích xuất cờ Alpha.")
    else:
        psd, result = spectrum(token, ep, i, "PSD & RBP" if mode=="Topomap" else mode, start_sample=int(start),
                               length=ep.length, overlap=ep.overlap)
        j = names.index(channel)
        if mode=="Topomap":
            render_map(slot,result,r,i,start/r.fs,seconds)
        elif mode=="PSD & RBP":
            frame = pd.DataFrame(result.relative.T*100,columns=result.bands,index=names)
            frame.index.name="channel"
            a,b = st.columns(2)
            with a:
                heading(f"PSD (Welch) · {channel}")
                fig = go.Figure()
                mask = psd.frequencies<=45
                line(fig,psd.frequencies[mask],psd.power[j,mask],"PSD",PURPLE)
                if result.valid[j]:
                    fig.update_yaxes(type="log")
                else:
                    st.warning("Kênh không có công suất để tính RBP.")
                plot(fig,"µV²/Hz","Tần số (Hz)",legend=False)
            with b:
                heading(f"Công suất tương đối · {channel}")
                fig = go.Figure(go.Bar(x=result.bands,y=frame.loc[channel],marker_color=PURPLE,
                                       texttemplate="%{y:.1f}%",textposition="outside"))
                fig.update_yaxes(rangemode="tozero")
                plot(fig,"RBP (%)","Dải tần",legend=False)
            st.caption("Delta 0,5–4 · Theta 4–8 · Alpha 8–13 · Beta 13–25 · Gamma 25–45 Hz. Mẫu số dùng toàn phổ, các biên chung được tính cho cả hai dải theo LAB 7.")
        else:
            frame = result.table
            fit = result.fits.get(channel)
            if fit is None:
                st.warning(str(frame.loc[channel,"warnings"]))
            else:
                heading(f"Mô hình phổ · {channel}")
                fig = go.Figure()
                for arr,label,color in [(fit.observed,"PSD quan sát",PURPLE),(fit.fitted,"FOOOF",TEAL),
                                        (fit.aperiodic,"Nền phi tuần hoàn",SLATE)]:
                    line(fig,fit.frequencies,arr,label,color)
                fig.update_yaxes(type="log")
                plot(fig,"µV²/Hz","Tần số (Hz)",340)
                metrics([("Offset",f"{fit.offset:.3f}"),("Số mũ",f"{fit.exponent:.3f}"),
                         ("R²",f"{fit.r_squared:.4f}"),("Sai số",f"{fit.error:.4f}"),
                         ("Đỉnh Alpha","Không có" if fit.alpha_peak is None else f"{fit.alpha_peak[0]:.2f} Hz")])
                if len(fit.peaks):
                    st.dataframe(pd.DataFrame(fit.peaks,columns=["Tần số (Hz)","Độ cao (log₁₀)","Độ rộng (Hz)"]),hide_index=True)
        if mode != "Topomap":
            out = frame.reset_index().assign(epoch=i+1,start_s=start/r.fs,duration_s=seconds)
            csv(slot,out,"EEG-"+("RBP" if mode!="FOOOF" else "FOOOF"))
            with st.expander("Bảng kết quả tất cả các kênh"):
                st.dataframe(out,hide_index=True)

mark_analyzed(token)
