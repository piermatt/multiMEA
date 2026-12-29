"""Raw-signal filters (ports of rawdataTools: zero-phase Butterworth via filtfilt)."""
import numpy as np
from scipy import signal


def _sos(kind, fs, freqs, order):
    nyq = fs / 2.0
    w = np.asarray(freqs, float) / nyq
    if np.any(w >= 1):
        raise ValueError("cutoff %s Hz must be below Nyquist (%.0f Hz)" % (freqs, nyq))
    return signal.butter(order, w, btype=kind, output="sos")


def bandpass(x, fs, low, high, order=3):
    return signal.sosfiltfilt(_sos("bandpass", fs, [low, high], order), x, axis=-1)


def highpass(x, fs, cutoff, order=3):
    return signal.sosfiltfilt(_sos("highpass", fs, cutoff, order), x, axis=-1)


def lowpass(x, fs, cutoff, order=3):
    return signal.sosfiltfilt(_sos("lowpass", fs, cutoff, order), x, axis=-1)


def apply_filter(x, fs, mode, low, high, order=3):
    """mode: 'none' | 'bandpass' | 'highpass' | 'lowpass'."""
    if mode == "none":
        return x
    if mode == "bandpass":
        high = min(high, fs / 2 * 0.95)
        return bandpass(x, fs, low, high, order)
    if mode == "highpass":
        return highpass(x, fs, low, order)
    return lowpass(x, fs, high, order)


def psd(x, fs, nperseg=4096):
    """Welch power spectral density (toolbox plotPDS)."""
    return signal.welch(x, fs, nperseg=min(nperseg, len(x)))
