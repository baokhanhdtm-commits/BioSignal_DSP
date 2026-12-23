from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import pytest
from streamlit.testing.v1 import AppTest

from backend.loaders.batch import inventory, fingerprint
from app.components.data_selector import read_upload


def file(name, b):
    f = BytesIO(b)
    f.name, f.size = name, len(b)
    return f


def archive(names):
    b = BytesIO()
    with ZipFile(b, "w") as z:
        for name in names:
            z.writestr(name, b"1\n2\n3\n")
    return file("data.zip", b.getvalue())


def test_batches():
    groups, skip = inventory([archive(["one/a.mat","one/a.hea","two/a.set","two/a.fdt",
                                        "third/a.mat","meta.txt"])])
    assert len(skip)==1
    assert [(k,len(v)) for _,k,v in groups] == [("ECG",2), ("EEG",2), ("ECG",1)]
    assert groups[0][2][0].getbuffer() == b"1\n2\n3\n"


@pytest.mark.parametrize("names",[["../a.csv"],["nested.zip"],["d:/foo.mat"],
                                   [str(i)+".csv" for i in range(21)]])
def test_unsafe_zip(names):
    with pytest.raises(ValueError):
        inventory([archive(names)])


def test_duplicate():
    groups,_ = inventory([archive(["a.csv","b.csv"])])
    a,b = [read_upload(k,items,300,"mV") for _,k,items in groups]
    assert fingerprint(a)==fingerprint(b)
    b.fs = 500
    assert fingerprint(a)!=fingerprint(b)


def start():
    return AppTest.from_file(str(Path("src/app/main.py").resolve()),default_timeout=40).run()


@pytest.mark.parametrize("page",["ecg","eeg"])
def test_empty_analysis(page):
    a=start().switch_page("pages/"+page+".py").run()
    assert not a.error and not a.exception and not a.get("plotly_chart")
    assert a.get("file_uploader")


def test_library():
    a=start()
    assert [m.value for m in a.metric]==["0"]*4
    a.switch_page("pages/library.py").run()
    next(b for b in a.button if b.label=="Thêm mẫu vào phiên").click().run()
    assert not a.exception and len(a.session_state["library22"])==1
    next(b for b in a.button if b.label=="Thêm mẫu vào phiên").click().run()
    assert len(a.session_state["library22"])==1 and a.get("plotly_chart")
    a.button(key="delete22").click().run()
    assert not a.exception and not a.session_state["library22"]
