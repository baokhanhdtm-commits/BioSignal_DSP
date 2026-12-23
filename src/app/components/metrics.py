import streamlit as st


def metrics(items):
    for col,(name,value) in zip(st.columns(len(items)),items):
        col.metric(name,value)
