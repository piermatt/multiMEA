"""Robust event (peak) detection for MEA channels.

Three methods share one interface so they can be benchmarked against each other:

  threshold  MAD-based threshold crossing + peak alignment (the classic spike detector)
  wavelet    multi-scale bior1.5 CWT, each scale normalised by its own robust noise level, so
             a deflection of the expected *shape and width* scores high while broadband noise
             and slow drifts do not (idea from the WATERS / MEA-NAP detector)
  hybrid     wavelet + rhythm prior: confident events are accepted outright, weaker ones are
             accepted only where the channel's own beat rhythm says an event should be, and
             missed beats are filled in. Meant for periodic signals (cardiac field potentials).

Every event carries the time of the negative extremum (``t``), the time of the steepest
down-stroke (``t_slope``, the usual "activation time" of extracellular recordings), an
amplitude and a confidence score.
"""
from dataclasses import dataclass, field

import numpy as np
import pywt
from scipy import signal

from . import dsp

_INT_PSI = {}


def _intwave(name="bior1.5", precision=10):
    if name not in _INT_PSI:
        w = pywt.Wavelet(name)
        out = pywt.integrate_wavelet(w, precision=precision)
        # biorthogonal wavelets return (int_psi_d, int_psi_r, x); use the decomposition wavelet
        _INT_PSI[name] = (np.asarray(out[0]), np.asarray(out[-1]))
    return _INT_PSI[name]


def cwt(x, scales, name="bior1.5"):
    """Continuous wavelet transform with a discrete (bior) wavelet: convolve with the integrated
    wavelet and differentiate. Returns (n_scales, n_samples); a *negative* deflection of matching
    width gives a *positive* coefficient."""
    int_psi, xv = _intwave(name)
    step = xv[1] - xv[0]
    span = xv[-1] - xv[0]
    n = len(x)
    out = np.empty((len(scales), n))
    for i, a in enumerate(scales):
        k = np.arange(0, np.floor(a * span) + 1)
        j = np.floor(k / (a * step)).astype(int)
        f = int_psi[j][::-1]
        conv = signal.oaconvolve(x, f, mode="full")
        d = np.diff(conv)
        s = (len(d) - n) // 2
        out[i] = -np.sqrt(a) * d[s:s + n]
    return out


_SCALE_CACHE = {}


def scales_for_widths(fs, wid_ms, ns, name="bior1.5"):
    """Integer CWT scales whose central lobe spans the requested widths (ms).

    Measured, not assumed: a unit impulse is transformed at every candidate scale and the
    distance between the lobe's zero crossings gives that scale's width."""
    key = (round(fs), tuple(wid_ms), ns, name)
    if key in _SCALE_CACHE:
        return _SCALE_CACHE[key]
    cand = np.arange(2, int(fs / 1000 * 40) + 1, dtype=float)
    imp = np.zeros(2001)
    imp[1000] = 1.0
    c = cwt(imp, cand, name)
    widths = np.full(len(cand), np.nan)
    for i in range(len(cand)):
        pos = c[i] > 0
        l = 1000
        while l > 0 and pos[l - 1]:
            l -= 1
        r = 1000
        while r < 2000 and pos[r + 1]:
            r += 1
        widths[i] = (r - l + 1) / fs * 1e3
    ok = ~np.isnan(widths)
    order = np.argsort(widths[ok])
    target = np.linspace(wid_ms[0], wid_ms[1], ns)
    target = np.clip(target, widths[ok].min(), widths[ok].max())
    sc = np.unique(np.round(np.interp(target, widths[ok][order], cand[ok][order])).astype(int))
    _SCALE_CACHE[key] = sc
    return sc


def robust_sd(x):
    return float(np.median(np.abs(x - np.mean(x))) / 0.6745)


def wavelet_score(x, fs, wid_ms=(1.0, 6.0), ns=5, polarity="neg"):
    """Noise-normalised, multi-scale CWT evidence for an event at every sample (z units)."""
    sig = x - np.mean(x)
    if polarity == "pos":
        sig = -sig
    sc = scales_for_widths(fs, wid_ms, ns)
    c = cwt(sig, sc.astype(float))
    z = np.empty_like(c)
    for i, a in enumerate(sc):
        sd = np.median(np.abs(c[i][::max(1, int(a))] - c[i].mean())) / 0.6745  # ~independent samples
        z[i] = c[i] / sd if sd > 0 else 0
    z = z.max(axis=0)
    if polarity == "both":
        z = np.maximum(z, wavelet_score(x, fs, wid_ms, ns, "pos"))
    return z


@dataclass
class DetectParams:
    method: str = "hybrid"           # threshold | wavelet | hybrid
    polarity: str = "neg"            # neg | pos | both
    k_hi: float = 5.0                # confident detection (x noise SD / wavelet z)
    k_lo: float = 3.0                # candidate level, only accepted with rhythm support
    wid_ms: tuple = (1.0, 6.0)       # expected deflection width
    n_scales: int = 5
    dead_time: float = 0.2           # s, minimum interval between events
    align_back: float = 0.002        # s, extremum search before the detection point
    align_fwd: float = 0.025         # s, ... and after it (a wide FP down-stroke peaks mid-way)
    rhythm: bool = True              # hybrid: use the channel's own beat period
    rhythm_tol: float = 0.25         # fraction of the period
    min_amp: float = 0.0             # uV, reject smaller (0 = off)
    max_amp: float = 0.0             # uV, reject larger e.g. stimulation artefacts (0 = off)
    slope_win: float = 0.012         # s, down-stroke search window before the extremum
    slope_lp: float = 1000.0         # Hz, smoothing before differentiating (halves timing jitter)


@dataclass
class Events:
    idx: np.ndarray                  # sample of the negative extremum
    t: np.ndarray                    # s
    t_slope: np.ndarray              # s, steepest down-stroke (NaN if not found)
    amp: np.ndarray                  # uV, signed value at the extremum
    z: np.ndarray                    # confidence (wavelet z, or amplitude/sigma for threshold)
    strong: np.ndarray               # bool: passed k_hi on its own (not rhythm-rescued)
    sigma: float = 0.0

    def __len__(self):
        return len(self.idx)


def _empty(sigma=0.0):
    z = np.array([], float)
    return Events(np.array([], int), z, z, z, z, np.array([], bool), sigma)


def _align(sig, cand, back, fwd):
    """Move each candidate to the maximum of `sig` (the polarity-corrected trace) in
    [c - back, c + fwd] samples."""
    out = np.empty(len(cand), int)
    n = len(sig)
    for i, c in enumerate(cand):
        a, b = max(0, c - back), min(n, c + fwd + 1)
        out[i] = a + int(np.argmax(sig[a:b]))
    return out


def _dedupe(idx, strength, dead):
    """Keep the strongest event inside every `dead`-sample neighbourhood."""
    if len(idx) < 2:
        return idx, strength
    order = np.argsort(-strength)
    taken = np.zeros(len(idx), bool)
    keep = []
    srt = np.argsort(idx)
    pos = np.empty(len(idx), int)
    pos[srt] = np.arange(len(idx))
    sidx = idx[srt]
    for o in order:
        if taken[o]:
            continue
        keep.append(o)
        lo = np.searchsorted(sidx, idx[o] - dead, side="left")
        hi = np.searchsorted(sidx, idx[o] + dead, side="right")
        taken[srt[lo:hi]] = True
    keep = np.array(sorted(keep, key=lambda o: idx[o]))
    return idx[keep], strength[keep]


def _slope_times(x, idx, fs, win_s, sgn, lp=None):
    """Time of the steepest down-stroke (toward the extremum) before each event."""
    if lp and lp < fs / 2 * 0.9:
        x = dsp.lowpass(x, fs, lp, 2)
    d = np.gradient(sgn * x) * fs                      # sgn*x has a *maximum* at the event
    w = max(2, int(win_s * fs))
    out = np.full(len(idx), np.nan)
    for i, c in enumerate(idx):
        a = max(0, c - w)
        seg = d[a:c + 1]
        if len(seg):
            j = int(np.argmax(seg))                    # steepest rise of sgn*x
            if 0 < j < len(seg) - 1:                   # parabolic sub-sample refinement
                y0, y1, y2 = seg[j - 1], seg[j], seg[j + 1]
                den = y0 - 2 * y1 + y2
                off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            else:
                off = 0.0
            out[i] = (a + j + off) / fs
    return out


def _rhythm_filter(idx, z, strong, fs, p, cand_idx, cand_z):
    """Hybrid stage: keep strong events, rescue weak candidates that fit the beat rhythm and
    fill beats missing between strong events."""
    if strong.sum() < 4:
        return idx, z, strong
    ts = idx[strong]
    ibi = np.median(np.diff(ts))
    if ibi <= 0:
        return idx, z, strong
    tol = p.rhythm_tol * ibi
    keep_idx, keep_z, keep_strong = list(idx[strong]), list(z[strong]), [True] * int(strong.sum())
    have = np.sort(np.array(keep_idx))
    # candidates not already taken
    for c, zc in zip(cand_idx, cand_z):
        if np.min(np.abs(have - c)) < p.dead_time * fs:
            continue
        j = np.searchsorted(have, c)
        ok = False
        for nb in (j - 1, j):                           # neighbouring strong events
            if 0 <= nb < len(have):
                gap = abs(c - have[nb])
                m = max(1, round(gap / ibi))
                if abs(gap - m * ibi) <= tol:
                    ok = True
        if ok:
            keep_idx.append(int(c))
            keep_z.append(float(zc))
            keep_strong.append(False)
            have = np.sort(np.array(keep_idx))
    order = np.argsort(keep_idx)
    return (np.array(keep_idx)[order], np.array(keep_z)[order], np.array(keep_strong)[order])


def detect_events(x, fs, p=None, timing=None):
    """Detect events on one (already band-passed) trace `x`. See module docstring.

    `timing` (optional, same length) is a lightly filtered trace that keeps the true waveform
    shape; extremum alignment, amplitude and down-stroke times are taken from it. Heavy
    high-pass filtering of `x` (good for detection) moves the extremum by several ms.
    """
    p = p or DetectParams()
    x = np.asarray(x, float)
    tr = x if timing is None else np.asarray(timing, float)
    sigma = robust_sd(x)
    if sigma == 0:
        return _empty()
    pols = {"neg": [-1], "pos": [1], "both": [-1, 1]}[p.polarity]
    dead = max(1, int(p.dead_time * fs))
    back, fwd = max(1, int(p.align_back * fs)), max(1, int(p.align_fwd * fs))

    best = None
    for sgn in pols:
        s = sgn * x                                    # event = maximum of s (neg: sgn=-1 -> s=-x)
        if p.method == "threshold":
            score = s / sigma
        else:
            score = wavelet_score(x, fs, p.wid_ms, p.n_scales, "neg" if sgn < 0 else "pos")
        lo = p.k_lo if p.method == "hybrid" else p.k_hi
        pk, _ = signal.find_peaks(score, height=lo, distance=max(1, int(0.002 * fs)))
        if not len(pk):
            continue
        idx = _align(sgn * tr, pk, back, fwd)
        zc = score[pk]
        idx, zc = _dedupe(idx, zc, dead)
        strong = zc >= p.k_hi
        if p.method == "hybrid":
            if p.rhythm:
                idx, zc, strong = _rhythm_filter(idx, zc, strong, fs, p, idx[~strong], zc[~strong])
            else:
                idx, zc, strong = idx[strong], zc[strong], strong[strong]
        else:
            strong = np.ones(len(idx), bool)
        amp = tr[idx]
        ev = (idx, zc, strong, amp, sgn)
        if best is None or len(idx) > len(best[0]):
            best = ev
    if best is None:
        return _empty(sigma)
    idx, zc, strong, amp, sgn = best
    keep = np.ones(len(idx), bool)
    if p.min_amp:
        keep &= np.abs(amp) >= p.min_amp
    if p.max_amp:
        keep &= np.abs(amp) <= p.max_amp
    idx, zc, strong, amp = idx[keep], zc[keep], strong[keep], amp[keep]
    t_slope = _slope_times(tr, idx, fs, p.slope_win, sgn, p.slope_lp)
    return Events(idx, idx / fs, t_slope, amp, zc, strong, sigma)


def prefilter(x, fs, low=10.0, high=2000.0):
    return dsp.bandpass(x, fs, low, min(high, fs / 2 * 0.95))


def timing_trace(x, fs):
    """Light 1 Hz - 3 kHz band: removes drift but leaves the deflection's shape and timing alone."""
    return dsp.bandpass(x, fs, 1.0, min(3000.0, fs / 2 * 0.95))
