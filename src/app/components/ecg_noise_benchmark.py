"""Display the aggregate results of the offline ECG experiment."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from app.components.charts import heading

BENCHMARK_CSV = Path(__file__).resolve().parents[1] / "assets/ecg_noise_gd16.csv"
LEVELS = (24, 12, 6, 0)
COUNTS = {
    "TP": "Phát hiện đúng rung nhĩ (AF)",
    "FP": "Báo nhầm AF trên bản bình thường",
    "FN": "Bản AF bị xếp bình thường",
    "TN": "Nhận đúng bản bình thường",
    "review_A": "Cần xem lại · AF",
    "review_N": "Cần xem lại · bình thường",
    "error_A": "Lỗi xử lý · AF",
    "error_N": "Lỗi xử lý · bình thường",
}
SCORES = {
    "snr_median_db": "SNR trung vị (dB)",
    "coverage": "Độ phủ phân loại",
    "recall_A_all": "Tỷ lệ phát hiện AF trên 152 bản AF",
    "F1_ready": "F1 trên các bản được phân loại",
}


def read_results():
    report = pd.read_csv(BENCHMARK_CSV, index_col="condition")
    conditions = ["original", *(f"{db}_{method}" for db in LEVELS for method in ("noisy", "wavelet"))]
    if not report.index.is_unique or set(report.index) != set(conditions):
        raise ValueError("Invalid benchmark conditions")
    counts = report[list(COUNTS)].astype(float)
    scores = report[list(SCORES)].astype(float)
    a = counts[["TP", "FN", "review_A", "error_A"]].sum(axis=1)
    n = counts[["TN", "FP", "review_N", "error_N"]].sum(axis=1)
    if (not np.isfinite(counts).all().all() or not (counts % 1 == 0).all().all()
            or (counts < 0).any().any() or not a.eq(152).all() or not n.eq(1015).all()
            or not np.isfinite(scores.drop(index="original")).all().all()
            or not scores[list(SCORES)[1:]].apply(lambda col: col.between(0, 1)).all().all()):
        raise ValueError("Invalid benchmark counts or scores")
    return report


def show_ecg_noise_benchmark():
    heading("Ảnh hưởng của wavelet đến phát hiện rung nhĩ")
    st.caption("PhysioNet 2017 · 1.167 bản kiểm tra gồm 152 bản AF và 1.015 bản bình thường. "
               "Hai cột dùng cùng các bản ghi và cùng nhiễu Gaussian. "
               "Mô hình RF GD16 dùng ngưỡng 0,39 ở cả hai cột.")
    try:
        report = read_results()
    except FileNotFoundError:
        st.warning("Thiếu bảng kết quả benchmark. Khôi phục tệp assets/ecg_noise_gd16.csv "
                   "hoặc chuyển sang Thử trên một bản ghi.")
        return
    except (OSError, ValueError, KeyError):
        st.warning("Không đọc được bảng kết quả benchmark. Kiểm tra tệp assets/ecg_noise_gd16.csv.")
        return

    db = st.selectbox("SNR khi thêm nhiễu", LEVELS, format_func=lambda val: f"{val} dB",
                      key="ecg_benchmark_snr")
    conditions = {"Trước lọc": f"{db}_noisy", "Sau wavelet db4": f"{db}_wavelet"}
    table = {}
    for label, condition in conditions.items():
        row = report.loc[condition]
        table[label] = {
            **{name: str(int(row[key])) for key, name in COUNTS.items()},
            SCORES["snr_median_db"]: f"{row.snr_median_db:.2f}".replace(".", ","),
            SCORES["coverage"]: f"{row.coverage:.2%}".replace(".", ","),
            SCORES["recall_A_all"]: f"{row.recall_A_all:.2%}".replace(".", ","),
            SCORES["F1_ready"]: f"{row.F1_ready:.4f}".replace(".", ","),
        }
    st.dataframe(pd.DataFrame(table).rename_axis("Chỉ số").reset_index(),
                 hide_index=True, width="stretch", height="auto")
    st.caption("Cần xem lại là bản trích xuất được đặc trưng nhưng chưa đạt điều kiện chất lượng. "
               "Lỗi xử lý là bản không hoàn tất xử lý hoặc trích xuất. "
               "Độ phủ tính trên 1.167 bản. F1 tính trên các bản được phân loại.")
    st.caption("Nguồn: bảng tổng hợp benchmark ngoại tuyến ngày 28/12/2026 · tập chia 7592f7489416. "
               "SNR trung vị đo so với bản ghi trước khi thêm nhiễu.")
