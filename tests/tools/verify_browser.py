"""Chạy bằng môi trường có Playwright và Chromium, khi app đang ở cổng 8501."""
import csv
import math
from playwright.sync_api import sync_playwright


def download(page,name):
    with page.expect_download() as dl:
        page.get_by_text("Xuất CSV",exact=True).first.click()
    assert dl.value.suggested_filename==name
    with dl.value.path().open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(name,len(rows),"rows",flush=True)
    return rows


def check(t):
    t.set_default_timeout(40000)
    import os
    t.goto("http://127.0.0.1:"+str(int(os.getenv("DSP_PORT","8501")))+"/")
    t.locator(".js-plotly-plot").nth(1).wait_for()
    print("PASS home",flush=True)
    def go(i,label):
        t.locator('[data-testid=stSidebar] a').nth(i).click()
        t.get_by_text(label,exact=False).first.wait_for()
        assert not t.locator('[data-testid=stException]').count()
    go(1,"BPM trung bình")
    rows = download(t,"ECG.csv")
    assert len(rows)==167 and abs(60*166/(float(rows[-1]["time_s"])-float(rows[0]["time_s"]))-83.6)<.05
    assert all(abs(float(v["R_sample"])/360-float(v["time_s"]))<1e-9 for v in rows)
    print("PASS ECG samples and BPM")
    go(2,"Dải tần")
    rbp = download(t,"EEG-RBP.csv")
    assert len(rbp)==3 and float(next(v for v in rbp if v["channel"]=="O1")["Alpha"])>70
    t.get_by_text("FOOOF",exact=True).first.click()
    t.get_by_text("Đỉnh Alpha",exact=True).wait_for()
    fits = download(t,"EEG-FOOOF.csv")
    assert abs(float(next(v for v in fits if v["channel"]=="O1")["alpha_cf_hz"])-10)<.5
    print("PASS EEG demo RBP and FOOOF")
    go(3,"24 cấu hình")
    result = download(t,"benchmark-ECG.csv")
    assert len({(v["record"],v["state"],v["detector"]) for v in result})==24
    t.get_by_text("EEG · Welch",exact=True).first.click()
    t.get_by_text("Cấu hình cửa sổ",exact=False).wait_for()
    assert {v["backend"] for v in download(t,"benchmark-EEG.csv")}=={"scipy","mne","neurodsp"}
    print("PASS benchmarks")
    go(4,"Đánh giá bộ lọc")
    for kind in ["ECG","EEG"]:
        if kind=="EEG":
            t.locator('[data-testid=stSelectbox]').first.click()
            t.get_by_role("option",name="EEG",exact=True).click()
            t.get_by_text("Độ lệch RBP theo",exact=False).wait_for()
        rows = download(t,"noise-"+kind+".csv")
        assert len(rows)==8
        stop = next(v for v in rows if v["method"]=="bandstop")
        assert math.isclose(float(stop["snr_in_db"]),10) and float(stop["improvement_db"])>0
        print("PASS",kind,"noise",stop["improvement_db"])


if __name__=="__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            check(browser.new_page(viewport=dict(width=1500,height=980)))
        finally:
            browser.close()
