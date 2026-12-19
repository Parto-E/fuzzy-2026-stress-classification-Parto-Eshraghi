import numpy as np
from scipy.signal import welch, find_peaks
from scipy.interpolate import interp1d
import neurokit2 as nk


def extract_ecg_features(ecg_win: np.ndarray, fs: int = 700) -> dict:
    """Extract 14 time-domain, frequency-domain HRV, and signal features from a 60s ECG window."""
    feats = {}
    feats["ECG_rms"] = float(np.sqrt(np.mean(ecg_win ** 2)))
    feats["ECG_std"] = float(np.std(ecg_win))

    try:
        _, info = nk.ecg_peaks(ecg_win, sampling_rate=fs)
        rpeaks = info["ECG_R_Peaks"]
    except Exception:
        rpeaks = np.array([])

    # Need at least 10 beats in 60s for valid HRV
    if len(rpeaks) < 10:
        for k in ["HR_mean", "HR_std", "HR_min", "HR_max", "RR_mean",
                  "SDNN", "RMSSD", "pNN50", "pNN20", "LF_power", "HF_power", "LF_HF_ratio"]:
            feats[k] = np.nan
        return feats

    # RR intervals in milliseconds; filter physiological outliers (300ms to 2000ms)
    rr_ms = np.diff(rpeaks) / fs * 1000.0
    valid = (rr_ms >= 300.0) & (rr_ms <= 2000.0)
    rr_ms = rr_ms[valid]

    if len(rr_ms) < 5:
        for k in ["HR_mean", "HR_std", "HR_min", "HR_max", "RR_mean",
                  "SDNN", "RMSSD", "pNN50", "pNN20", "LF_power", "HF_power", "LF_HF_ratio"]:
            feats[k] = np.nan
        return feats

    hr = 60000.0 / rr_ms
    diff_rr = np.diff(rr_ms)

    feats["HR_mean"] = float(np.mean(hr))
    feats["HR_std"] = float(np.std(hr))
    feats["HR_min"] = float(np.min(hr))
    feats["HR_max"] = float(np.max(hr))
    feats["RR_mean"] = float(np.mean(rr_ms))
    feats["SDNN"] = float(np.std(rr_ms, ddof=1))
    feats["RMSSD"] = float(np.sqrt(np.mean(diff_rr ** 2)))
    feats["pNN50"] = float(np.mean(np.abs(diff_rr) > 50.0) * 100.0)
    feats["pNN20"] = float(np.mean(np.abs(diff_rr) > 20.0) * 100.0)

    # Frequency-domain HRV via 4 Hz interpolated RR tachogram + Welch PSD
    t_rr = np.cumsum(rr_ms) / 1000.0
    t_rr -= t_rr[0]
    fs_interp = 4.0
    t_uniform = np.arange(0, t_rr[-1], 1.0 / fs_interp)

    if len(t_uniform) >= 32:
        f_interp = interp1d(t_rr, rr_ms, kind="cubic", fill_value="extrapolate")
        rr_uniform = f_interp(t_uniform) - np.mean(rr_ms)
        freqs, psd = welch(rr_uniform, fs=fs_interp, nperseg=min(256, len(rr_uniform)))

        lf_mask = (freqs >= 0.04) & (freqs < 0.15)
        hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
        lf_power = float(np.trapezoid(psd[lf_mask], freqs[lf_mask]))
        hf_power = float(np.trapezoid(psd[hf_mask], freqs[hf_mask]))

        feats["LF_power"] = lf_power
        feats["HF_power"] = hf_power
        feats["LF_HF_ratio"] = float(lf_power / (hf_power + 1e-8))
    else:
        feats["LF_power"] = np.nan
        feats["HF_power"] = np.nan
        feats["LF_HF_ratio"] = np.nan

    return feats


def extract_eda_features(eda_clean: np.ndarray, eda_tonic: np.ndarray, eda_phasic: np.ndarray, fs: int = 700) -> dict:
    """Extract 12 statistical, tonic (SCL), and phasic (SCR) features from a 60s EDA window."""
    feats = {}
    feats["EDA_mean"] = float(np.mean(eda_clean))
    feats["EDA_std"] = float(np.std(eda_clean))
    feats["EDA_min"] = float(np.min(eda_clean))
    feats["EDA_max"] = float(np.max(eda_clean))
    feats["EDA_range"] = float(np.max(eda_clean) - np.min(eda_clean))

    feats["SCL_mean"] = float(np.mean(eda_tonic))
    feats["SCL_std"] = float(np.std(eda_tonic))
    # Linear slope of tonic component (uS per second)
    t_sec = np.arange(len(eda_tonic)) / fs
    feats["SCL_slope"] = float(np.polyfit(t_sec, eda_tonic, 1)[0])

    feats["SCR_std"] = float(np.std(eda_phasic))
    feats["SCR_max"] = float(np.max(eda_phasic))

    # Detect SCR peaks: height >= 0.01 uS, minimum 1.0 s apart
    peaks, props = find_peaks(eda_phasic, height=0.01, distance=int(1.0 * fs))
    feats["SCR_peak_count"] = int(len(peaks))
    feats["SCR_peak_mean_amp"] = float(np.mean(props["peak_heights"])) if len(peaks) > 0 else 0.0

    return feats