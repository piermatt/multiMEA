"""Spike detection and cutouts (threshold = k * robust noise estimate, as in MC_Rack)."""
import numpy as np
from scipy import signal


def noise_sd(x):
    """Robust noise SD: median(|x|)/0.6745 - insensitive to spikes themselves."""
    return float(np.median(np.abs(x - np.median(x))) / 0.6745)


def detect(x, fs, k=5.0, polarity="neg", dead_time=1e-3, max_amp=None):
    """Return spike sample indices for one filtered channel.

    polarity: 'neg' | 'pos' | 'both'.  max_amp (µV) rejects artefacts (e.g. stimulation).
    Peaks closer than dead_time (s) are merged, keeping the largest.
    """
    thr = k * noise_sd(x)
    sig = {"neg": -x, "pos": x, "both": np.abs(x)}[polarity]
    idx, _ = signal.find_peaks(sig, height=thr, distance=max(1, int(dead_time * fs)))
    if max_amp is not None and len(idx):
        idx = idx[np.abs(x[idx]) <= max_amp]
    return idx


def cutouts(x, idx, fs, pre=1e-3, post=2e-3):
    """(n_spikes, n_samples) waveform snippets around each spike (µV)."""
    a, b = int(pre * fs), int(post * fs)
    idx = idx[(idx >= a) & (idx + b <= len(x))]
    if not len(idx):
        return np.empty((0, a + b)), idx
    return np.stack([x[i - a:i + b] for i in idx]), idx


def pca(data, n_components=3):
    """PCA via SVD on centered data (rows = observations). Returns scores, loadings, explained %."""
    d = data - data.mean(0)
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    n = min(n_components, len(s))
    var = s ** 2 / max(len(d) - 1, 1)
    return u[:, :n] * s[:n], vt[:n].T, 100 * var / var.sum()
