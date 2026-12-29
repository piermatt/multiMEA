"""Analysis session: one recording + filter/detection settings + cached results."""
from dataclasses import dataclass, field

import numpy as np

from . import dsp, spikes, trains
from .c2d import C2DFile


@dataclass
class Params:
    filt: str = "bandpass"      # none | bandpass | highpass | lowpass
    low: float = 200.0
    high: float = 3000.0
    order: int = 3
    k: float = 5.0              # threshold = k * noise SD
    polarity: str = "neg"
    dead_time: float = 1e-3
    max_amp: float = 0.0        # µV; 0 = off (use to reject stimulation artefacts)
    t0: float = 0.0             # analysis window (s)
    t1: float = 0.0             # 0 = end


PRESETS = {
    "Neuronal spikes": dict(filt="bandpass", low=200.0, high=3000.0, k=5.0, polarity="neg",
                            dead_time=1e-3),
    "Cardiac FP (beats)": dict(filt="bandpass", low=10.0, high=2000.0, k=5.0, polarity="neg",
                               dead_time=0.2),
}


class Session:
    def __init__(self, path):
        self.file = C2DFile(path)
        self.fs = self.file.fs
        self.labels = self.file.labels
        self.duration = self.file.duration_s
        self.params = Params()
        self.spike_times = None   # list of arrays (s, relative to recording start)
        self.thresholds = None
        self.cardiac = None
        self.events = None        # list of detect.Events (activation-map detector)
        self.waves = None
        self.pitch_um = self._pitch()

    def _pitch(self):
        """Electrode pitch (um) from the MEA name, e.g. MEA_12x12_200_30 -> 200."""
        try:
            return float(self.file.header.get("MeaName", "").split("_")[2])
        except (IndexError, ValueError):
            return 200.0

    def trace(self, label, t0=0.0, t1=None, filtered=True):
        s0 = int(t0 * self.fs)
        s1 = None if not t1 else int(t1 * self.fs)
        x = self.file.channel(label, s0, s1)
        p = self.params
        if filtered:
            x = dsp.apply_filter(x, self.fs, p.filt, p.low, p.high, p.order)
        return x

    def detect_all(self, progress=None):
        p = self.params
        t1 = p.t1 or self.duration
        self.spike_times, self.thresholds = [], []
        for i, l in enumerate(self.labels):
            x = self.trace(l, p.t0, t1)
            idx = spikes.detect(x, self.fs, p.k, p.polarity, p.dead_time, p.max_amp or None)
            self.spike_times.append(p.t0 + idx / self.fs)
            self.thresholds.append(p.k * spikes.noise_sd(x))
            if progress:
                progress(i + 1, len(self.labels))
        return self.spike_times

    @property
    def window(self):
        return self.params.t0, (self.params.t1 or self.duration)

    @property
    def win_dur(self):
        a, b = self.window
        return b - a

    def mfr(self):
        return trains.mean_firing_rate(self.spike_times, self.win_dur)

    def analyse_cardiac(self, params=None, progress=None):
        from . import cardiac
        a, b = self.window
        s0, s1 = int(a * self.fs), int(b * self.fs)
        self.cardiac = cardiac.analyse(lambda l: self.file.channel(l, s0, s1), self.labels, self.fs,
                                       b - a, params, progress)
        self.cardiac.beat_times = self.cardiac.beat_times + a
        self.cardiac.act = self.cardiac.act + a
        if self.cardiac.start_t is not None:
            self.cardiac.start_t = self.cardiac.start_t + a
        return self.cardiac

    def detect_events(self, dparams=None, progress=None):
        from . import actmap
        self.events = actmap.detect_all(self.file.channel, self.labels, self.fs, dparams, progress)
        return self.events

    def build_waves(self, mparams=None):
        from . import actmap
        mparams = mparams or actmap.MapParams(pitch_um=self.pitch_um)
        self.waves = actmap.build_waves(self.events, self.labels, mparams)
        return self.waves
