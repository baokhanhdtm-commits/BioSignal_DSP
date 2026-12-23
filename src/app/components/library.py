"""Session-only record collection shared by dashboard, library and analysis pages."""
import streamlit as st

from backend.services.signal_quality import inspect_input
from backend.loaders.batch import MAX_RECORDS, MAX_SESSION, fingerprint


def records():
    return st.session_state.setdefault("library22", {})


def register(record, origin):
    store = records()
    key = fingerprint(record)
    if key in store:
        return key, False
    if (len(store) >= MAX_RECORDS or
            record.data.nbytes + sum(v["record"].data.nbytes for v in store.values()) > MAX_SESSION):
        raise ValueError("Phiên đã đầy. Xóa bớt bản ghi trước khi nhập thêm.")
    store[key] = dict(record=record, origin=origin, analyzed=False, input=inspect_input(record))
    return key, True


def activate(key):
    record = records()[key]["record"]
    kind = record.signal_type
    state = st.session_state
    if state.get("record_"+kind, (None,))[0] != key:
        state.pop("ml_result_"+kind, None)
    state["record_"+kind] = key, record
    state["focus22"] = key


def forget(key):
    record = records().pop(key)["record"]
    kind = record.signal_type
    if st.session_state.get("record_"+kind, (None,))[0] == key:
        st.session_state.pop("record_"+kind, None)
        st.session_state.pop("ml_result_"+kind, None)
    if st.session_state.get("focus22") == key:
        st.session_state.pop("focus22", None)


def mark_analyzed(key):
    if key in records():
        records()[key]["analyzed"] = True
