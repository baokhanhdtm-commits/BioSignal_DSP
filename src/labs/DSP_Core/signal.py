"""Dựng trục thời gian.
Hàm hỗ trợ cho LAB6_ECG_da_chinh.ipynb · cell 10, 13
Số mẫu và fs → giây.
"""
import numpy as np

from backend.loaders.validation import count, positive


def build_time_axis(n_samples, fs):
    return np.arange(count(n_samples, "Số mẫu")) / positive(fs, "fs")
