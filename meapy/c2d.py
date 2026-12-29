"""Reader for Multi Channel Systems Cardio2D files (.c2d / .c2s / .c2r).

.c2d layout (Cardio2D 2.16, FileVersion 18), reverse-engineered:
  * a 1900-byte "KEY=VALUE\r\n" file header (padded with spaces)
  * one or more recording headers (same text format) listing streams and entities
  * interleaved data chunks: each = 350-byte text header ("Entity=N ... Size=S")
    followed by S bytes of little-endian int32 samples; chunks cycle through all entities
  * trailer with per-entity sizes / indexes
Raw electrode samples are int32 counts; volts = count * ConversionFactor * 10**Exponent.
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

CHUNK_HDR = 350


def _kv(text):
    out = {}
    for line in text.split("\r\n"):
        line = line.rstrip()
        if not line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


class C2DFile:
    """Lazy access to a .c2d recording. Nothing large is loaded until you ask."""

    def __init__(self, path):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self._parse()

    # -- parsing ---------------------------------------------------------
    def _parse(self):
        f = self._f
        self.header = _kv(f.read(1900).decode("latin1"))
        first = int(self.header["FPosFirstRecordingHdr"])
        f.seek(first)
        # recording header text runs until FPosNext (start of data)
        peek = _kv(f.read(600).decode("latin1"))
        data_start = int(peek["FPosNext"])
        f.seek(first)
        txt = f.read(data_start - first).decode("latin1")
        self.recording = {}
        self.streams = []
        self.entities = {}          # entity number -> dict
        stream = entity = None
        for line in txt.split("\r\n"):
            line = line.rstrip()
            if not line:
                continue
            k, _, v = line.partition("=")
            if k == "Stream":
                stream = {"guid": v}
                self.streams.append(stream)
                entity = None
            elif k == "Entity":
                entity = {"n": int(v), "stream": stream}
                self.entities[int(v)] = entity
            elif entity is not None:
                entity[k] = v
            elif stream is not None:
                stream[k] = v
            else:
                self.recording[k] = v
        self.data_start = data_start
        self.duration_s = int(self.recording["Duration"]) * 1e-6
        self._build_index()

    def _build_index(self):
        """Walk the entity chains once (headers only) -> chunk offsets per entity."""
        f = self._f
        self.chunks = {n: [] for n in self.entities}
        pos = self.data_start
        end = int(self.recording["FPosEntitySizes"])
        while pos < end:
            f.seek(pos)
            h = _kv(f.read(CHUNK_HDR).decode("latin1"))
            n, size = int(h["Entity"]), int(h["Size"])
            self.chunks[n].append((pos + CHUNK_HDR, size))
            pos = int(h["FPosNext"]) if int(h["FPosNext"]) > pos else pos + CHUNK_HDR + size
            if pos == int(h["FPosNext"]) and int(h["FPosNext"]) <= 0:
                break

    # -- public API ------------------------------------------------------
    @property
    def electrode_entities(self):
        return [n for n, e in self.entities.items()
                if e["stream"].get("SubDataType") == "Electrode"]

    @property
    def labels(self):
        """Electrode labels (e.g. 'F7') in acquisition order."""
        return [self.entities[n]["Label"] for n in self.electrode_entities]

    @property
    def fs(self):
        tick_us = int(self.entities[self.electrode_entities[0]]["Tick"])
        return 1e6 / tick_us

    @property
    def n_samples(self):
        return sum(s for _, s in self.chunks[self.electrode_entities[0]]) // 4

    def _entity_raw(self, n, start=0, stop=None):
        chunks = self.chunks[n]
        per = chunks[0][1] // 4
        total = sum(s for _, s in chunks) // 4
        stop = total if stop is None else min(stop, total)
        i0, i1 = start // per, (stop - 1) // per + 1
        parts = []
        for off, size in chunks[i0:i1]:
            self._f.seek(off)
            parts.append(np.frombuffer(self._f.read(size), dtype="<i4"))
        a = np.concatenate(parts)
        return a[start - i0 * per: stop - i0 * per]

    def channel(self, label, start=0, stop=None, volts=True):
        """One electrode trace. start/stop in samples. Returns µV if volts=True."""
        n = next(n for n in self.electrode_entities if self.entities[n]["Label"] == label)
        a = self._entity_raw(n, start, stop)
        if not volts:
            return a
        return a.astype(np.float64) * self.scale_uV(n)

    def scale_uV(self, n):
        e = self.entities[n]
        return float(e["ConversionFactor"]) * 10.0 ** int(e["Exponent"]) * 1e6

    def read_all(self, start=0, stop=None, labels=None, dtype=np.float32):
        """(n_channels, n_samples) array in µV. Mind RAM: full file ≈ 480 MB as float32 ×2."""
        labels = labels or self.labels
        rows = [self.channel(l, start, stop).astype(dtype) for l in labels]
        return np.vstack(rows), list(labels)

    def digital(self, start=0, stop=None):
        n = next(n for n, e in self.entities.items() if e["stream"].get("SubDataType") == "Digital")
        return self._entity_raw(n, start, stop)

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def read_settings(path):
    """Parse the .c2s (or the settings block of .c2r) into an ElementTree root."""
    return ET.parse(str(path)).getroot()
