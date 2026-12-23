"""Streamlit view of the frozen GD20 inference service."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.charts import heading, line, plot, PURPLE, RED
from app.components.data_selector import commit
from app.components.export_csv import csv
from app.components.metrics import metrics
from app.components.library import mark_analyzed
from backend.models import SignalRecord
from backend.services.ml_service import predict_prepared
from app.components.quality import quality_panel, entry, input_summary, status
from labs.Lab07_EEG.ml_features import CHANNELS


def demo(kind):
    rng = np.random.default_rng(21)
    if kind == "ECG":
        fs, channels, unit = 300, ("ECG",), "mV"
        t = np.arange(30*fs)/fs
        phase = t % .8
        x = rng.normal(0, .007, len(t)) + .03*np.sin(2*np.pi*.3*t)
        for center, width, amp in [(.14,.032,.11), (.27,.012,-.16), (.30,.014,1.),
                                   (.33,.015,-.24), (.55,.06,.27)]:
            x += amp*np.exp(-((phase-center)/width)**2)
        data = x[None, :]
    else:
        fs, channels, unit = 500, CHANNELS, "µV"
        t = np.arange(60*fs)/fs
        data = rng.normal(0, 2, (19, len(t)))
        for j in range(19):
            data[j] += (7+j%6)*np.sin(2*np.pi*(9+j%4*.5)*t+j)
    return SignalRecord(f"{kind} mô phỏng ML", kind, data, fs, channels, unit,
                        metadata={"ml_demo": True})


def result_view(slot, record, result):
    kind = record.signal_type
    ecg = kind == "ECG"
    q, f = result["quality"], result["features"]
    ok = result["status"] == "OK"
    export = dict(signal=kind, simulated=bool(record.metadata.get("ml_demo")), fs=record.fs,
                  duration_s=record.duration, status=result["status"], label=result["label"],
                  score=result["score"], score_type=result["score_type"], threshold=.39 if ecg else 0.,
                  **q, **f)
    csv(slot, pd.DataFrame([export]), kind+"-ML")
    with st.container(border=True, key="panel_ml_result"):
        if ok:
            labels = {"AF":"Rung nhĩ (AF)", "Normal":"Nhịp bình thường (N)",
                      "Alzheimer":"Nhóm Alzheimer (A)", "Control":"Nhóm đối chứng (C)"}
            score = result["score"]
            heading("Mô hình dự đoán · " + labels[result["label"]])
            st.caption("Đạt tiêu chí chất lượng của mô hình · Điểm mô hình chưa được hiệu chuẩn thành xác suất.")
            if ecg:
                metrics([("Điểm AF", f"{score:.4f}"), ("SQI", f"{q['sqi']:.3f}"),
                         ("Khoảng RR", q["n_rr"]), ("Nhịp đủ cửa sổ", q["beats"])])
                st.caption("Random Forest chọn nhóm rung nhĩ khi điểm AF ≥ 0,39. Mô hình chỉ phân biệt N và AF.")
            else:
                metrics([("Điểm SVM", f"{score:+.4f}"), ("Epoch đạt", f"{q['usable']}/{q['epochs']}"),
                         ("Tỷ lệ giữ", f"{q['retained']:.1%}"), ("Có đỉnh Alpha", f"{q['alpha']}/19")])
                st.caption("Điểm dương nghiêng về nhóm Alzheimer, điểm âm nghiêng về nhóm đối chứng. Mô hình chưa đánh giá FTD.")
        if not ok:
            heading("Chi tiết tín hiệu cần xem lại")
        if not ecg:
            chips = "".join(f'<span class="alpha-{int(v) if np.isfinite(v) else 2}">{name[6:]}</span>'
                            for name,v in f.items())
            st.html('<div class="alpha-map">'+chips+'</div>')
            st.caption("Đỉnh Alpha 8–13 Hz · Xanh có đỉnh · Xám không có đỉnh · Vàng lỗi khớp phổ")
        with st.expander(f"Xem {len(f)} đặc trưng đầu vào"):
            st.dataframe(pd.DataFrame({"Đặc trưng":list(f), "Giá trị":list(f.values())}),
                         hide_index=True, width="stretch")


def analysis_mode(slot, token, record):
    kind = record.signal_type
    ecg = kind == "ECG"
    mode = st.radio("Chế độ phân tích", ["Phân tích DSP", "Phân loại ML"],
                    horizontal=True, key="analysis_"+kind, label_visibility="collapsed")
    if mode == "Phân tích DSP":
        item = entry(token, record)
        report = item["input"]
        if report.ml or report.notes or report.dsp:
            input_summary(report, status(item))
        if report.dsp:
            st.page_link("pages/library.py", label="Xem trước hoặc thay bản ghi")
            st.stop()
        return
    key = "ml_result_" + kind
    with st.container(border=True, key="panel_ml_input"):
        heading("Phân loại nhịp tim · Random Forest" if ecg else "Phân loại EEG · SVM RBF")
        st.caption("ML dùng toàn bộ tín hiệu gốc với cấu hình cố định, độc lập với tùy chỉnh ở chế độ DSP.")
        st.text(f"{record.record_id}   ·   {record.fs:g} Hz   ·   {record.duration:g} s   ·   {len(record.channel_names)} kênh   ·   {record.units}")
        prepared = quality_panel(token, record, automatic=True)
        ready = prepared is not None and prepared["status"] == "READY"
        if not ready:
            st.session_state.pop(key, None)
        if prepared and prepared["status"] == "REVIEW":
            st.session_state[key] = (token, prepared)
        if record.metadata.get("ml_demo"):
            st.info("Tín hiệu tổng hợp để thử giao diện. Kết quả không đại diện cho người thật.")
        a, b = st.columns(2)
        run = a.button("Chạy phân loại", type="primary", icon=":material/play_arrow:",
                       disabled=not ready, width="stretch", key="run_ml_"+kind)
        if b.button("Dùng mẫu mô phỏng "+kind, icon=":material/experiment:",
                    width="stretch", key="demo_ml_"+kind):
            commit(kind, demo(kind))
        st.caption("Chỉ dùng cho thực hành và nghiên cứu. Kết quả không dùng để chẩn đoán.")
    if run and ready:
        st.session_state.pop(key, None)
        try:
            with st.spinner("Đang chạy mô hình trên các đặc trưng đã kiểm tra…"):
                st.session_state[key] = (token, predict_prepared(prepared))
        except FileNotFoundError:
            st.error("Thiếu gói mô hình. Kiểm tra thư mục data/private/models/"+kind.lower()+".")
        except (ValueError, RuntimeError, OSError, EOFError, ImportError) as exc:
            st.error(f"Chưa thể phân loại. {exc}")
    saved = st.session_state.get(key)
    if saved and saved[0] == token and prepared is not None:
        result_view(slot, record, saved[1])
        if saved[1]["status"] == "OK":
            mark_analyzed(token)
    with st.container(border=True,key="panel_ml_trace"):
        j = 0 if ecg else record.channel_names.index("O1") if "O1" in record.channel_names else 0
        n = min(record.n_samples, int(record.fs*(10 if ecg else 3)), 10000)
        heading(f"Tín hiệu gốc · {record.channel_names[j]} · {n/record.fs:g} giây đầu")
        fig = go.Figure()
        line(fig, np.arange(n)/record.fs, record.data[j,:n], kind, RED if ecg else PURPLE)
        plot(fig, record.units, height=210, legend=False)
        st.caption("Lọc 0,5–40 Hz → Phát hiện đỉnh R → 23 đặc trưng → Random Forest" if ecg else
                   "Lọc 0,5–45 Hz → Epoch 10 giây, chồng 5 giây → Welch → FOOOF → 19 cờ Alpha → SVM")
    st.stop()
