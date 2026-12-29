"""Reader for Cardio2D result files (.c2r): the per-electrode peaks Cardio2D itself detected.

Used as a reference to benchmark our own detectors. Timestamps in the file are microseconds,
amplitudes picovolts.
"""
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


@dataclass
class C2RPeaks:
    min_t: np.ndarray        # s, time of the negative extremum (depolarisation)
    max_t: np.ndarray        # s, time of the preceding positive extremum
    slope_t: np.ndarray      # s, time of the steepest slope
    min_amp: np.ndarray      # uV
    max_amp: np.ndarray      # uV


def read_peaks(path, labels):
    """dict label -> C2RPeaks. `labels` is the electrode order of the matching .c2d
    (Cardio2D's ChID is the index into that order)."""
    out = {}
    for _, el in ET.iterparse(str(path), events=("end",)):
        if el.tag != "Channel":
            continue
        ch = el.find("ChID")
        npk = el.find("NaPeaks")
        if ch is None or npk is None:
            continue
        rows = [(float(p.get("MinTS")), float(p.get("MaxTS")), float(p.get("SlopeAtTS")),
                 float(p.get("MinAmp")), float(p.get("MaxAmp"))) for p in npk.findall("NaPeak")]
        a = np.array(rows).reshape(-1, 5)
        out[labels[int(ch.text)]] = C2RPeaks(a[:, 0] * 1e-6, a[:, 1] * 1e-6, a[:, 2] * 1e-6,
                                             a[:, 3] * 1e-6, a[:, 4] * 1e-6)
        el.clear()
    return out
