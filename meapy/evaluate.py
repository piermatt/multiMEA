"""Benchmark detectors against the peaks Cardio2D stored in the .c2r file.

    python -m meapy.evaluate "<file>_MEA 1.c2d" "<file>_MEA 1.c2r" [tol_ms]

Cardio2D's detector is a reference, not ground truth: where we and it disagree, look at the trace.
"""
import sys
import time

import numpy as np

from . import detect
from .c2d import C2DFile
from .c2r import read_peaks


def match(ref, det, tol):
    """Greedy one-to-one matching of sorted time arrays. Returns (tp, offsets)."""
    j = 0
    used = np.zeros(len(det), bool)
    tp, off = 0, []
    for r in ref:
        k = np.searchsorted(det, r)
        best = None
        for c in (k - 1, k):
            if 0 <= c < len(det) and not used[c] and abs(det[c] - r) <= tol:
                if best is None or abs(det[c] - r) < abs(det[best] - r):
                    best = c
        if best is not None:
            used[best] = True
            tp += 1
            off.append(det[best] - r)
    return tp, off


def run(c2d, c2r, tol=0.01, configs=None, labels=None):
    c = C2DFile(c2d)
    ref = read_peaks(c2r, c.labels)
    labels = labels or c.labels
    configs = configs or {
        "threshold": detect.DetectParams(method="threshold", k_hi=5.0),
        "wavelet": detect.DetectParams(method="wavelet", k_hi=5.0),
        "hybrid": detect.DetectParams(method="hybrid"),
    }
    raw = {l: c.channel(l) for l in labels}
    traces = {l: detect.prefilter(raw[l], c.fs) for l in labels}
    timing = {l: detect.timing_trace(raw[l], c.fs) for l in labels}
    res = {}
    for name, p in configs.items():
        t0 = time.time()
        tp = fp = fn = 0
        offs = []
        for l in labels:
            ev = detect.detect_events(traces[l], c.fs, p, timing[l])
            r = np.sort(ref[l].min_t)
            a, o = match(r, np.sort(ev.t), tol)
            tp += a
            fn += len(r) - a
            fp += len(ev) - a
            offs += o
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        res[name] = dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec,
                         f1=2 * prec * rec / max(prec + rec, 1e-9),
                         offset_ms=1e3 * float(np.median(offs)) if offs else np.nan,
                         jitter_ms=1e3 * float(np.std(offs)) if offs else np.nan,
                         seconds=time.time() - t0)
    return res


if __name__ == "__main__":
    tol = float(sys.argv[3]) * 1e-3 if len(sys.argv) > 3 else 0.01
    for k, v in run(sys.argv[1], sys.argv[2], tol).items():
        print("%-10s" % k, " ".join("%s=%.3g" % kv for kv in v.items()))
