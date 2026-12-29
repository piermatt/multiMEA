"""Spike-train analysis: firing rates, connectivity, bursts, network bursts."""
import numpy as np
from scipy import signal


def mean_firing_rate(trains, duration):
    """Spikes/s per channel (toolbox plotMFR). trains: list of spike-time arrays (s)."""
    return np.array([len(t) / duration for t in trains])


def spikecount_connectivity(trains, delta, duration):
    """M[i, j] = spikes of j falling in (t_i, t_i + delta] over all spikes of i, per second
    (toolbox spikecountConnectivity; delta=0 -> exactly coincident spikes)."""
    n = len(trains)
    m = np.zeros((n, n))
    for i, ti in enumerate(trains):
        if not len(ti):
            continue
        for j, tj in enumerate(trains):
            if i == j or not len(tj):
                continue
            if delta == 0:
                m[i, j] = np.isin(ti, tj).sum()
            else:
                lo = np.searchsorted(tj, ti, side="right")
                hi = np.searchsorted(tj, ti + delta, side="right")
                m[i, j] = (hi - lo).sum()
    return m / duration


def crosscorr_matrix(binned, max_lag=10):
    """Max normalised cross-correlation over lags -max_lag..0 (toolbox crosscor).
    binned: (n_channels, n_samples)."""
    x = binned - binned.mean(1, keepdims=True)
    norm = np.sqrt((x ** 2).sum(1))
    n = len(x)
    cc = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j or norm[i] == 0 or norm[j] == 0:
                continue
            c = signal.correlate(x[i], x[j], mode="full", method="fft")
            mid = len(x[i]) - 1
            cc[i, j] = c[mid - max_lag:mid + 1].max() / (norm[i] * norm[j])
    return cc


def bin_trains(trains, duration, bin_s):
    nb = int(np.ceil(duration / bin_s))
    return np.stack([np.histogram(t, bins=nb, range=(0, nb * bin_s))[0] for t in trains]).astype(float)


def detect_bursts(t, max_isi=0.1, min_spikes=5, min_dur=0.0):
    """Max-interval burst detection on one train. Returns list of (start, end, n_spikes)."""
    if len(t) < min_spikes:
        return []
    brk = np.where(np.diff(t) > max_isi)[0]
    starts = np.r_[0, brk + 1]
    ends = np.r_[brk, len(t) - 1]
    out = []
    for s, e in zip(starts, ends):
        n = e - s + 1
        if n >= min_spikes and t[e] - t[s] >= min_dur:
            out.append((t[s], t[e], n))
    return out


def detect_network_bursts(trains, duration, bin_s=0.01, smooth_bins=5, min_channels=3, rel_thr=0.15,
                          min_gap=0.1):
    """Network bursts from the pooled spike histogram.

    A network burst is a period where the smoothed population rate exceeds rel_thr * its max and
    at least min_channels electrodes fire. Returns list of (start, end, n_spikes, n_channels).
    """
    binned = bin_trains(trains, duration, bin_s)
    pop = binned.sum(0)
    if pop.max() == 0:
        return []
    sm = np.convolve(pop, np.ones(smooth_bins) / smooth_bins, mode="same")
    on = sm > rel_thr * sm.max()
    edges = np.diff(np.r_[0, on.astype(int), 0])
    s, e = np.where(edges == 1)[0], np.where(edges == -1)[0]
    events = []
    for a, b in zip(s, e):
        if events and (a - events[-1][1]) * bin_s < min_gap:   # merge close events
            events[-1][1] = b
        else:
            events.append([a, b])
    out = []
    for a, b in events:
        ch = int((binned[:, a:b].sum(1) > 0).sum())
        if ch >= min_channels:
            out.append((a * bin_s, b * bin_s, int(pop[a:b].sum()), ch))
    return out
