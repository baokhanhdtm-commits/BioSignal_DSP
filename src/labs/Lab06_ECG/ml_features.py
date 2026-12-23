"""GD14 V1. Keep detector and feature definitions aligned with Colab."""
import numpy as np
from scipy import signal as sp


def check(condition, message):
    if not condition:
        raise ValueError(message)


def band(x,fs,edges,order=4):
    sos = sp.butter(order,edges,btype='bandpass',fs=fs,output='sos')
    y = sp.sosfiltfilt(sos,x,axis=-1)
    check(np.isfinite(y).all(),'Lọc trả NaN/Inf')
    return y


def r_detectors(y,fs):
    v = y-np.median(y)
    sign = -1 if abs(np.percentile(v,0.5))>np.percentile(v,99.5) else 1
    v = sign*v
    b = band(v,fs,[5,15],2)
    w,d,r = int(.15*fs),int(.25*fs),int(.08*fs)
    mwi = np.convolve(np.diff(b,prepend=b[0])**2,np.ones(w)/w,'same')
    c = np.minimum(mwi,np.percentile(mwi,98))
    peaks = []
    for p in sp.find_peaks(mwi,height=c.mean()+.2*c.std(),distance=d)[0]:
        lo = max(0,p-r)
        j = lo+np.argmax(b[lo:p+r])
        if not peaks or j-peaks[-1]>=d:
            peaks.append(j)
    alt = sp.find_peaks(v,height=.45*np.percentile(v,99.5),distance=int(.4*fs))[0]
    return np.array(peaks,dtype=int),alt,sign


def agreement(a,b,tol):
    i=j=m=0
    while i<len(a) and j<len(b):
        if abs(a[i]-b[j])<=tol:
            m+=1
            i+=1
            j+=1
        elif a[i]<b[j]:
            i+=1
        else:
            j+=1
    return 2*m/(len(a)+len(b)) if len(a)+len(b) else 0.


def rr14(peaks,fs):
    p = np.asarray(peaks,dtype=np.int64)
    check(fs>0 and p.ndim==1 and np.all(np.diff(p)>0),'Đỉnh phải tăng nghiêm ngặt')
    rr = np.diff(p)*1000./fs
    bpm = 60000./rr
    d = np.diff(rr)
    nan = float('nan')
    enough = len(rr)>=5
    sd = rr.std(ddof=1) if enough else nan
    return dict(rr_mean_ms=rr.mean() if rr.size else nan,
        rr_median_ms=np.median(rr) if rr.size else nan,
        bpm_mean=60000/rr.mean() if rr.size else nan,
        bpm_min=bpm.min() if rr.size else nan,bpm_max=bpm.max() if rr.size else nan,
        bpm_std=bpm.std(ddof=0) if enough else nan,
        sdrr_ms=sd,rmssd_ms=np.sqrt(np.mean(d**2)) if enough else nan,
        cvrr_pct=100*sd/rr.mean() if enough else nan,
        prr50_pct=100*np.mean(np.abs(d)>50) if enough else nan)


def shape14(y,p,sign,fs):
    # SD1, SD2 là độ lệch chuẩn trên hai trục xoay 45 độ của cặp RR liên tiếp.
    rr = np.diff(p)*1000./fs
    sd1 = sd2 = ratio = np.nan
    if len(rr)>=5:
        sd1 = np.std(np.diff(rr)/np.sqrt(2),ddof=1)
        sd2 = np.std((rr[1:]+rr[:-1])/np.sqrt(2),ddof=1)
        if sd2>1e-9:
            ratio = sd1/sd2
    # Nhịp đủ cửa sổ [-100, +150) ms. Trừ trung vị từng đoạn, căn theo R.
    left,right = round(fs*.1),round(fs*.15)
    valid = p[(p>=left)&(p+right<=len(y))]
    amp = spread = ptp = corr = np.nan
    if valid.size>=3:
        beats = sign*y[valid[:,None]+np.arange(-left,right)]
        beats = beats-np.median(beats,axis=1,keepdims=True)
        a = beats[:,left]
        amp = np.median(a)
        spread = np.median(abs(a-amp))
        ptp = np.median(np.ptp(beats,axis=1))
        template = np.median(beats,axis=0)
        template -= template.mean()
        beats -= beats.mean(axis=1,keepdims=True)
        denom = np.linalg.norm(beats,axis=1)*np.linalg.norm(template)
        ok = denom>1e-12
        if ok.sum()>=3:
            corr = np.median(np.clip((beats[ok]@template)/denom[ok],-1,1))
    return dict(sd1_ms=sd1,sd2_ms=sd2,sd1_sd2=ratio,r_median_mv=amp,
                r_mad_mv=spread,beat_ptp_mv=ptp,template_corr=corr),int(valid.size)


def spectrum14(y,fs):
    # Welch của dạng sóng ECG, không phải PSD của chuỗi RR.
    w = round(4*fs)
    check(len(y)>=w,'Cần ít nhất 4 giây')
    f,ps = sp.welch(y,fs=fs,window='hann',nperseg=w,noverlap=w//2,scaling='density')
    mask = (f>=.5)&(f<=40)
    f,ps = f[mask],ps[mask]
    total = ps.sum()
    weights = ps/total if total>0 else np.full_like(ps,np.nan)
    pos = weights[weights>0]
    entropy = -np.sum(pos*np.log2(pos))/np.log2(len(ps)) if pos.size else np.nan
    return dict(power_mv2=total*fs/w,rel_05_5=weights[f<5].sum(),
                rel_5_15=weights[(f>=5)&(f<15)].sum(),rel_15_40=weights[f>=15].sum(),
                centroid_hz=np.sum(f*weights),spectral_entropy=entropy)


def extract14(y,p,sign,fs):
    morph,n = shape14(y,p,sign,fs)
    return {**rr14(p,fs),**morph,**spectrum14(y,fs)},n


def ecg_features(samples_mv, fs):
    x = np.asarray(samples_mv, dtype=float)
    check(fs == 300 and x.ndim == 1 and x.size >= 4*fs, "Cần ECG 1 kênh 300 Hz, ít nhất 4 giây.")
    check(np.isfinite(x).all() and np.ptp(x) > 0, "Tín hiệu ECG phẳng hoặc không hữu hạn.")
    y = band(x, fs, [0.5, 40])
    peaks, alt, sign = r_detectors(y, fs)
    check(len(peaks) >= 2, "Không đủ đỉnh để tính RR.")
    features, beats = extract14(y, peaks, sign, fs)
    sqi = agreement(peaks, alt, round(fs * .08))
    return features, dict(n_primary=len(peaks), n_secondary=len(alt), sqi=sqi, n_rr=len(peaks)-1, beats=beats,
                          review=sqi < .8 or len(peaks) < 6 or beats < 3)
