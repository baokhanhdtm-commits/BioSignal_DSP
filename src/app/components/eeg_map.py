"""Spatial view of a single LAB 7 Welch epoch."""
from io import BytesIO
from threading import RLock

import numpy as np
import pandas as pd
import streamlit as st

from app.components.export_csv import csv
from app.components.charts import heading

_DRAW = RLock()
_ALIASES = {"t3":"t7", "t4":"t8", "t5":"p7", "t6":"p8"}


def canonical(name):
    key = name.strip().lower()
    return _ALIASES.get(key,key)


def electrodes(channels, values, bad=()):
    from mne.channels import make_standard_montage
    montage = make_standard_montage("colin27_1020")
    known = {n.lower():n for n in montage.ch_names}
    blocked = {canonical(n) for n in bad}
    positions = montage.get_positions()["ch_pos"]
    used, selected, skipped = set(), [], []
    for name, value in zip(channels,values,strict=True):
        key = canonical(name)
        if key not in known or key in blocked or not np.isfinite(value):
            skipped.append(name)
            continue
        pos = tuple(positions[known[key]].round(6))
        if pos in used:
            raise ValueError(f"Vị trí điện cực trùng tại {name}. Kiểm tra tên kênh.")
        used.add(pos)
        selected.append((name,known[key],float(value)))
    if len(selected)<4:
        raise ValueError("Cần ít nhất 4 điện cực hợp lệ có vị trí khác nhau trong hệ 10–20.")
    return selected, skipped


@st.cache_data(scope="session",max_entries=12,show_spinner=False)
def image(rows,unit,title,fixed):
    import mne
    from matplotlib.figure import Figure
    from matplotlib import patheffects
    labels,names,values = zip(*rows)
    info = mne.create_info(list(names), 1., "eeg")
    info.set_montage("colin27_1020")
    with _DRAW:
        fig = Figure(figsize=(5.6,4.8),layout="constrained")
        ax = fig.subplots()
        vmax = 100 if fixed else max(values) or 1.
        im,_ = mne.viz.plot_topomap(
            np.asarray(values),info,axes=ax,show=False,names=list(labels),
            sensors="k.",cmap="viridis",vlim=(0,vmax),contours=0,
            image_interp="linear",extrapolate="head",border="mean",res=160)
        for label in ax.texts:
            label.set_color("white")
            label.set_fontsize(9)
            label.set_path_effects([patheffects.withStroke(linewidth=2,foreground="#16243b")])
        ax.set_title(title,fontsize=12,color="#16243b")
        fig.colorbar(im,ax=ax,shrink=.76,label=unit)
        stream = BytesIO()
        fig.savefig(stream,format="png",dpi=160)
        return stream.getvalue()


def render_map(slot,result,record,i,start,seconds):
    from scipy.spatial import QhullError
    heading("Phân bố công suất trên da đầu")
    a,b,c = st.columns([1,1.4,1],vertical_alignment="bottom")
    band = a.selectbox("Dải tần",result.bands,index=result.bands.index("Alpha"))
    k = result.bands.index(band)
    relative = b.selectbox("Công suất",["Tương đối (%)","Tuyệt đối (µV²)"])=="Tương đối (%)"
    fixed = c.checkbox("Cố định 0–100%",disabled=not relative) and relative
    values = result.relative[k]*100 if relative else result.band_power[k]
    unit = "%" if relative else result.power_units
    title = f"{band} · {result.edges[k]:g}–{result.edges[k+1]:g} Hz · {start:g}–{start+seconds:g} s"
    try:
        rows, skipped = electrodes(result.channels,np.where(result.valid,values,np.nan),
                                    record.metadata.get("bad_channels",[]))
        png = image(tuple(rows),unit,title,fixed)
    except (ValueError,QhullError,RuntimeError) as exc:
        st.warning("Chưa thể vẽ Topomap. "+(str(exc) if isinstance(exc,ValueError) else "Kiểm tra phân bố vị trí điện cực."))
        return
    if skipped:
        st.warning("Bỏ qua kênh lỗi, thiếu vị trí hoặc không có công suất: "+", ".join(skipped))
    frame = pd.DataFrame(rows,columns=["Kênh","Vị trí",unit]).sort_values(unit,ascending=False)
    left,right = st.columns([1.4,1])
    with left:
        st.image(png,width="stretch")
        st.caption("Nhìn từ trên xuống, mũi hướng lên. Màu giữa các điện cực là nội suy tuyến tính theo vị trí chuẩn 10–20. Vùng biên có ngoại suy.")
    with right:
        heading(f"Epoch {i+1} · {len(rows)} điện cực")
        st.caption("Dùng tất cả điện cực hợp lệ của epoch, độc lập với các kênh đang hiển thị. "+ 
                   ("Tỷ lệ tính trên toàn phổ của từng kênh." if relative else "Công suất dải theo Welch."))
        st.dataframe(frame,hide_index=True,width="stretch",height=330)
        st.download_button("Tải bản đồ PNG",png,f"EEG-{band}-epoch-{i+1}.png","image/png",on_click="ignore")
    st.caption("Thang màu "+("cố định." if fixed else "tự điều chỉnh theo bản đồ.")+" Bản đồ công suất độc lập với cờ đỉnh Alpha của SVM.")
    csv(slot,frame.assign(epoch=i+1,start_s=start,duration_s=seconds,band=band),"EEG-Topomap")
