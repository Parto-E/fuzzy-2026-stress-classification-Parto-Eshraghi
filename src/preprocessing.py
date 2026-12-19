import numpy as np
from scipy.signal import butter, sosfiltfilt


def butter_bandpass_filter(signal: np.ndarray, lowcut: float, highcut: float, fs: int, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter using second-order sections."""
    nyq = 0.5 * fs
    sos = butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, signal)


def butter_lowpass_filter(signal: np.ndarray, cutoff: float, fs: int, order: int = 4) -> np.ndarray:
    """Apply a zero-phase Butterworth low-pass filter using second-order sections."""
    nyq = 0.5 * fs
    sos = butter(order, cutoff / nyq, btype="low", output="sos")
    return sosfiltfilt(sos, signal)


def preprocess_ecg(ecg_raw: np.ndarray, fs: int = 700) -> np.ndarray:
    """Bandpass filter chest ECG (0.5 - 40 Hz) to remove drift and high-frequency noise."""
    return butter_bandpass_filter(ecg_raw.astype(np.float64), lowcut=0.5, highcut=40.0, fs=fs, order=4)


def preprocess_eda(eda_raw: np.ndarray, fs: int = 700) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Low-pass filter chest EDA (5 Hz) and decompose into Tonic (SCL) and Phasic (SCR)
    components using a zero-phase 0.05 Hz Butterworth filter.
    Returns: (eda_clean, eda_tonic, eda_phasic)
    """
    eda_clean = butter_lowpass_filter(eda_raw.astype(np.float64), cutoff=5.0, fs=fs, order=4)
    eda_tonic = butter_lowpass_filter(eda_clean, cutoff=0.05, fs=fs, order=2)
    eda_phasic = eda_clean - eda_tonic
    return eda_clean, eda_tonic, eda_phasic