from html import escape

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.components.charts import heading, line, plot, PURPLE, RED
from app.components.data_selector import read_upload, sample
from app.components.quality import quality_panel, status
from app.components.library import activate, forget, records, register
from backend.config import LAB_FS
from backend.loaders.batch import inventory
from backend.loaders.eeg_loader import load_eeg_set
from backend.loaders.google_drive import lab7_sample


def notices():
    for level, text in st.session_state.pop("notice22", []):
        getattr(st, level)(text)


def finish(messages, key=None):
    if key:
        st.session_state["focus22"] = key
    st.session_state["notice22"] = messages
    st.session_state["upload_rev"] = st.session_state.get("upload_rev", 0)+1
    st.rerun()


def upload(prefix, kind_filter=None):
    rev = st.session_state.get("upload_rev", 0)
    files = st.file_uploader("Kéo thả hoặc chọn tệp",
        type=["mat","hea","csv","set","fdt","zip"], accept_multiple_files=True,
        key=f"upload_{prefix}_{rev}", label_visibility="collapsed")
    st.caption("ECG · MAT + HEA, CSV, MAT đơn　 /　 EEG · SET + FDT nếu có　 /　 ZIP · tối đa 20 bản ghi · 200 MB/tệp")
    if not files:
        return
    try:
        groups, notes = inventory(files)
    except ValueError as exc:
        st.error(str(exc))
        return
    if notes:
        st.caption(" · ".join(notes[:4]))
    if not groups:
        st.warning("Không tìm thấy tệp tín hiệu được hỗ trợ.")
        return
    loose = any(kind=="ECG" and not any(i.name.lower().endswith(".hea") for i in items)
                for _,kind,items in groups)
    fs, units = None, "Đơn vị gốc"
    if loose:
        st.caption("Chỉ áp dụng cho CSV và MAT rời. Nếu tần số hoặc đơn vị khác nhau, hãy nhập từng nhóm riêng.")
        a,b = st.columns(2)
        fs = a.number_input("Tần số lấy mẫu (Hz)", 1., 100000., value=None,
                            placeholder="Nhập tần số thực", key="fs_"+prefix+str(rev))
        units = b.selectbox("Đơn vị đã lưu", ["Đơn vị gốc", "mV"], key="units_"+prefix+str(rev))
        st.caption("Chọn mV khi giá trị trong tệp đã được quy đổi. Với tệp ADC, chọn kèm HEA.")
    if st.button(f"Nhập {len(groups)} bản ghi", icon=":material/upload:", type="primary",
                 disabled=loose and fs is None, key="import_"+prefix):
        added, duplicates, errors, focus = 0, 0, [], None
        with st.spinner("Đang đọc và kiểm tra từng bản ghi…"):
            for stem, kind, items in groups:
                try:
                    if kind_filter and kind != kind_filter:
                        raise ValueError("Đổi trang hoặc vào Quản lý dữ liệu để nhập cả hai loại.")
                    record = read_upload(kind, items, fs, units)
                    key, fresh = register(record, "Tải lên")
                    if fresh:
                        added += 1
                    else:
                        duplicates += 1
                    focus = key
                except Exception as exc:
                    # A malformed file must not discard the other records in this batch.
                    errors.append(("error", f"{stem} · {str(exc)[:180]}"))
        if kind_filter and focus and not records()[focus]["input"].dsp:
            activate(focus)
        messages = [("success" if added else "info", f"Đã thêm {added} bản ghi · Trùng {duplicates} · Lỗi {len(errors)}")]
        finish(messages+errors, focus)


def references():
    from app.components.ml_panel import demo
    options = {"ECG mô phỏng · 300 Hz": "ECG", "EEG mô phỏng · 19 kênh": "EEG",
               **{f"ECG · {name}": name for name in LAB_FS}}
    choice = st.selectbox("Chọn bản ghi tham khảo", options)
    if st.button("Thêm mẫu vào phiên", icon=":material/add:"):
        value = options[choice]
        synthetic = value in ("ECG","EEG")
        record = demo(value) if synthetic else sample(value)
        key, fresh = register(record, "Mô phỏng" if synthetic else "Tham khảo")
        finish([("success" if fresh else "info", "Đã thêm mẫu." if fresh else "Mẫu đã có trong phiên.")], key)


def drive():
    st.write("**sub-002** · EEG nghỉ nhắm mắt · 19 kênh · 500 Hz · khoảng 31 MiB")
    st.caption("Chỉ tải bản LAB 7 đã xác minh. Với bản ghi khác, tải từ Drive về máy rồi chọn Tải từ máy tính.")
    if st.button("Tải sub-002 từ Drive", icon=":material/cloud_download:"):
        with st.spinner("Đang tải và đối chiếu SHA256…"):
            with lab7_sample() as path:
                key, fresh = register(load_eeg_set(path, units="µV"), "Drive")
        finish([("success" if fresh else "info", "Đã thêm sub-002." if fresh else "Bản ghi đã có trong phiên.")], key)


def jump(key):
    activate(key)
    st.switch_page("pages/"+records()[key]["record"].signal_type.lower()+".py")


def preview(key):
    rec = records()[key]["record"]
    with st.container(border=True, key="panel_preview"):
        a,b = st.columns([3,2], vertical_alignment="center")
        with a:
            heading("Xem trước tín hiệu gốc")
            st.text(rec.record_id)
        with b:
            channel = st.selectbox("Kênh", rec.channel_names, key="preview_channel_"+key)
        j = rec.channel_names.index(channel)
        n = min(rec.n_samples, max(1, round(10*rec.fs)))
        t = np.linspace(0, n-1, min(n, 6000), dtype=int)
        fig = go.Figure()
        line(fig, t/rec.fs, rec.data[j,t], channel, RED if rec.signal_type=="ECG" else PURPLE)
        plot(fig, rec.units, height=218, legend=False)
        st.caption(f"{rec.n_samples:,} mẫu/kênh · {rec.fs:g} Hz · {rec.duration:.2f} s · Hiển thị {n/rec.fs:g} s đầu")
        heading("Kiểm tra đầu vào và chất lượng")
        quality_panel(key, rec)
        a,b = st.columns([3,1])
        if a.button("Phân tích "+rec.signal_type, key="go_preview", type="primary",
                    disabled=bool(records()[key]["input"].dsp), icon=":material/arrow_forward:"):
            jump(key)
        with b.popover("Xóa", icon=":material/delete:"):
            st.write("Xóa bản ghi này khỏi phiên?")
            if st.button("Xác nhận xóa", key="delete22"):
                forget(key)
                finish([("info", "Đã xóa bản ghi khỏi phiên.")])


def listing(recent=False):
    store = records()
    keys = list(reversed(store))
    with st.container(border=True, key="panel_records"):
        a,b = st.columns([3,1], vertical_alignment="center")
        with a:
            heading("Bản ghi gần đây" if recent else f"Dữ liệu trong phiên ({len(keys)})")
        if recent:
            b.page_link("pages/library.py", label="Xem tất cả", icon=":material/arrow_forward:")
            keys = keys[:4]
        if not store:
            st.html('<div class="empty22">Chưa có bản ghi. Tải tệp lên để xem trước và bắt đầu phân tích.</div>')
            return
        if not recent:
            a,b = st.columns([3,1])
            query = a.text_input("Tìm bản ghi", placeholder="Tìm theo tên bản ghi", label_visibility="collapsed")
            kind = b.selectbox("Loại", ["Tất cả","ECG","EEG"], label_visibility="collapsed")
            keys = [k for k in keys if query.lower() in store[k]["record"].record_id.lower()
                    and kind in ("Tất cả", store[k]["record"].signal_type)]
        if not keys:
            st.info("Không có bản ghi phù hợp.")
            return
        for k in keys:
            row = store[k]
            rec = row["record"]
            a,b,c = st.columns([4,1.15,1.15],vertical_alignment="center")
            state = "Đã phân tích" if row["analyzed"] else "Đã nhập"
            a.html(f'<div class="row22"><b>{rec.signal_type}</b> {escape(rec.record_id)}</div>')
            a.caption(f"{row['origin']} · {len(rec.channel_names)} kênh · {rec.fs:g} Hz · {rec.duration:.1f} s · {state}")
            a.caption(("DSP · Chỉ xem trước" if row["input"].dsp else "DSP · Có thể phân tích") + "　 /　 ML · " + status(row))
            if b.button("Xem trước",key="view_"+k,width="stretch"):
                st.session_state["focus22"] = k
            if c.button("Phân tích",key="go_"+k,width="stretch",disabled=bool(row["input"].dsp)):
                jump(k)
    focus = st.session_state.get("focus22")
    if focus in keys:
        preview(focus)


def require_record(kind):
    notices()
    if "record_"+kind in st.session_state:
        return
    with st.container(border=True, key="panel_drop"):
        heading("Tải dữ liệu " + kind)
        upload(kind, kind)
        st.page_link("pages/library.py", label="Quản lý dữ liệu và mẫu tham khảo", icon=":material/folder_open:")
    matches = [k for k,v in records().items() if v["record"].signal_type==kind]
    if matches:
        selected = st.selectbox("Bản ghi đã nhập", matches,
                                format_func=lambda k: records()[k]["record"].record_id)
        if st.button("Mở bản ghi đã nhập", type="primary"):
            activate(selected)
            st.rerun()
    st.stop()
