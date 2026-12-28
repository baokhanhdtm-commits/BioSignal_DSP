import pandas as pd

from app.components import ecg_noise_benchmark
from test_ui import open_page


def test_ecg_benchmark_matches_offline_table():
    source = pd.read_csv(ecg_noise_benchmark.BENCHMARK_CSV, index_col="condition")
    app = open_page("noise")
    app.radio(key="noise_mode").set_value("Benchmark rung nhĩ").run()
    for db in (24, 12, 6, 0):
        app.selectbox(key="ecg_benchmark_snr").select(db).run()
        assert not app.exception and not app.error and not app.warning
        assert len(app.dataframe) == 1
        actual = app.dataframe[0].value.set_index("Chỉ số")
        for column, method in (("Trước lọc", "noisy"), ("Sau wavelet db4", "wavelet")):
            reference = source.loc[f"{db}_{method}"]
            for key, label in ecg_noise_benchmark.COUNTS.items():
                assert int(actual.at[label, column]) == reference[key]
            for key, label in ecg_noise_benchmark.SCORES.items():
                format_spec = {
                    "snr_median_db": ".2f", "coverage": ".2%", "recall_A_all": ".2%", "F1_ready": ".4f"
                }[key]
                assert actual.at[label, column] == format(reference[key], format_spec).replace(".", ",")
    assert actual.at["Lỗi xử lý · AF", "Sau wavelet db4"] == "1"
    assert actual.at["Cần xem lại · bình thường", "Sau wavelet db4"] == "474"


def test_missing_benchmark_keeps_single_record_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(ecg_noise_benchmark, "BENCHMARK_CSV", tmp_path / "missing.csv")
    app = open_page("noise")
    app.radio(key="noise_mode").set_value("Benchmark rung nhĩ").run()
    assert not app.exception and not app.error and not app.dataframe
    assert "Thiếu bảng kết quả benchmark" in app.warning[0].value
    app.radio(key="noise_mode").set_value("Thử trên một bản ghi").run()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 1
