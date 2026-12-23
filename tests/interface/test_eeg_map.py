import pytest
from app.components.eeg_map import electrodes
from tests.interface.test_ui import open_page


def test_map_positions():
    rows,excluded = electrodes(["O2","T3","Fz","Cz","unknown","Fp1","Pz"],
                               [1,2,3,4,5,6,float("nan")],["Fp1"])
    assert rows[1]==("T3","T7",2)
    assert excluded==["unknown","Fp1","Pz"]
    with pytest.raises(ValueError):
        electrodes(["T3","T7","Fp1","Cz"],[1]*4)
    with pytest.raises(ValueError):
        electrodes(["Cz","O1","O2"],[1]*3)


def test_eeg_map():
    app=open_page("eeg")
    app.button(key="demo_ml_EEG").click().run()
    rbp=app.dataframe[-1].value.set_index("channel")
    app.segmented_control[0].set_value("Topomap").run()
    assert not app.exception and not app.error
    data=app.dataframe[-1].value.set_index("Kênh")
    assert len(data)==19
    assert data["%"].to_dict()==pytest.approx(rbp.Alpha.to_dict())
    app.selectbox[-2].set_value("Beta").run()
    assert app.dataframe[-1].value.set_index("Kênh")["%"].to_dict()==pytest.approx(rbp.Beta.to_dict())
    app.selectbox[-1].set_value("Tuyệt đối (µV²)").run()
    assert "µV²" in app.dataframe[-1].value.columns
