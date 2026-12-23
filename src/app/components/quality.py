"""Display acquisition checks separately from computed signal quality."""
import streamlit as st

from app.components.library import records
from backend.services.signal_quality import inspect_input, prepare_record, review_reasons


def entry(key, record):
    item = records().get(key, {})
    # Token identifies immutable samples. Recheck acquisition metadata if edited in-session.
    meta = record.metadata
    signature = (record.fs, record.units, tuple(record.channel_names), tuple(meta.get("bad_channels", [])),
                 meta.get("start_sample"), meta.get("n_samples"), repr(meta.get("events")))
    if "qc_signature" in item and item["qc_signature"] != signature:
        for field in ("input", "prepared", "failure"):
            item.pop(field, None)
        st.session_state.pop("ml_result_"+record.signal_type, None)
    item["qc_signature"] = signature
    if "input" not in item:
        item["input"] = inspect_input(record)
    return item


def status(item):
    if item["input"].ml:
        return "Không tương thích"
    if item.get("failure") or item.get("prepared", {}).get("status") == "REVIEW":
        return "Cần xem lại"
    return "Đạt chất lượng" if "prepared" in item else "Chưa đo"


def input_summary(report, label):
    left = "DSP · Chỉ xem trước" if report.dsp else "DSP · Có thể phân tích"
    style = {"Không tương thích":"hold", "Cần xem lại":"hold",
             "Chưa đo":"wait", "Đạt chất lượng":"ok"}[label]
    st.html(f'<div class="qc23"><span class="{"hold" if report.dsp else "ok"}">{left}</span>'
            f'<span class="{style}">ML · {label}</span></div>')
    if report.dsp or report.ml:
        st.warning("\n\n".join(report.dsp + report.ml))
    for note in report.notes:
        st.caption(note)


def _details(record, prepared):
    q = prepared["quality"]
    if record.signal_type == "ECG":
        st.write(f"**SQI {q['sqi']:.3f}**  ·  {q['n_rr']} khoảng RR  ·  {q['beats']} nhịp đủ cửa sổ")
        st.progress(float(q["sqi"]))
        st.caption(f"Hai bộ dò R tìm thấy {q['n_primary']} và {q['n_secondary']} đỉnh. "
                   "SQI đo mức đồng thuận trong ±80 ms. Cần SQI ≥ 0,80, ít nhất 5 khoảng RR và 3 nhịp đủ cửa sổ.")
    else:
        st.write(f"**{q['usable']}/{q['epochs']} epoch đạt**  ·  Giữ {q['retained']:.1%}  ·  "
                 f"{q['alpha']}/19 kênh có Alpha  ·  {q['failed']} kênh lỗi FOOOF")
        st.progress(float(q["retained"]))
        st.caption("Cần giữ ít nhất 10 epoch và 50% tổng số epoch. Mỗi epoch dài 10 giây, chồng 5 giây.")
        with st.expander("Chi tiết kiểm tra epoch"):
            st.write(f"Sự kiện hoặc biên đoạn: {q['annotation_count']}  ·  "
                     f"Biên độ dưới 1 µV: {q['flat_count']}  ·  Trên 200 µV: {q['large_count']}  ·  "
                     f"Bước nhảy trên 50 µV/mẫu: {q['jump_count']}")
            st.caption("Một epoch có thể vi phạm nhiều điều kiện. Biên độ đỉnh–đỉnh đo sau lọc, bước nhảy đo trên đầu vào.")
    if q["review"]:
        st.warning("Tạm dừng phân loại vì " + ", ".join(review_reasons(record, q)) + ". Kiểm tra tín hiệu hoặc chọn bản ghi khác.")


def quality_panel(key, record, *, automatic=False):
    item = entry(key, record)
    report = item["input"]
    if not report.ml and "prepared" not in item:
        if (automatic and not item.get("failure")) or st.button(
            "Kiểm tra lại" if item.get("failure") else "Kiểm tra chất lượng ML",
            key="check_"+key, icon=":material/fact_check:"
        ):
            with st.spinner("Đang đo chất lượng tín hiệu gốc…"):
                try:
                    item["prepared"] = prepare_record(record)
                    item.pop("failure", None)
                except (ValueError, RuntimeError, ArithmeticError) as exc:
                    item["failure"] = str(exc)
            if not automatic and "prepared" in item:
                st.rerun()
    input_summary(report, status(item))
    if item.get("failure"):
        st.warning("Chưa thể phân loại. " + item["failure"])
    if "prepared" in item:
        _details(record, item["prepared"])
    return item.get("prepared")
