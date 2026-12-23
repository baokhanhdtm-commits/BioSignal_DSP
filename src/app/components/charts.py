from html import escape
import numpy as np
import streamlit as st

RED, PURPLE, TEAL, BLUE, SLATE = "#ef504d", "#743fd0", "#008f80", "#1356de", "#576b85"


def title(label, sub=""):
    st.html(f'<div class="title">{escape(label)}<span>{escape(sub)}</span></div>')


def heading(text):
    st.html(f'<div class="section">{escape(text)}</div>')


def header(label, sub="", source=None):
    cols = st.columns([5,2.1,1.45] if source else [6,1.5], vertical_alignment="center")
    with cols[0]:
        title(label, sub)
    if source:
        with cols[1]:
            source()
    return cols[-1].empty()


def line(fig,x,y,label,color,width=1.55,**kwargs):
    fig.add_scatter(x=x,y=y,name=label,mode="lines",line=dict(color=color,width=width),
                    **kwargs)


def plot(fig, y="", x="Thời gian (s)", height=285, legend=True, key=None):
    fig.update_layout(height=height,margin=dict(l=5,r=14,t=12,b=4),
        font=dict(family="Arial, sans-serif",size=13,color="#263951"),
        paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="white",hovermode="closest",
        showlegend=legend,legend=dict(orientation="h",x=.5,xanchor="center",y=1.02,yanchor="bottom"),
        dragmode="zoom")
    for update, name in [(fig.update_xaxes,x),(fig.update_yaxes,y)]:
        update(title_text=name,gridcolor="#dfe6ef",zerolinecolor="#bccbda",automargin=True)
    st.plotly_chart(fig,theme=None,width="stretch",key=key,
                    config={"displaylogo":False,"scrollZoom":True,
                            "modeBarButtonsToRemove":["select2d","lasso2d"]})


def window(record, seconds=10, prefix="view"):
    max_start = max(0, int(np.ceil(record.duration-seconds)))
    start = st.slider("Bắt đầu hiển thị (s)",0,max_start,0,key=prefix+str(max_start),label_visibility="collapsed",help="Bắt đầu hiển thị (s)") if max_start else 0
    return slice(round(start*record.fs),min(record.n_samples,round((start+seconds)*record.fs)))
