"""MEA electrode layout (MCS 12x12, 120 electrodes: letters A-M without I, rows 1-12)."""
import re

import numpy as np

COLS = "ABCDEFGHJKLM"


def label_to_rc(label):
    """'F7' -> (row=6, col=5), zero-based, same convention as the Cardio2D settings file."""
    m = re.fullmatch(r"([A-Z])(\d+)", label)
    return int(m.group(2)) - 1, COLS.index(m.group(1))


def grid(labels, values, fill=np.nan, shape=(12, 12)):
    """Place per-channel values onto the 2-D electrode grid (row 0 at the top)."""
    g = np.full(shape, fill, dtype=float)
    for l, v in zip(labels, values):
        r, c = label_to_rc(l)
        g[r, c] = v
    return g
