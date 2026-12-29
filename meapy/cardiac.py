"""Cardiac field-potential analysis: beats, activation/propagation, FPD.

Definitions (same idea as Cardio2D / MC_Rack cardio tools):
  * depolarisation time  = time of the fast-deflection extremum of each beat on each electrode
  * activation latency   = depolarisation time minus the earliest electrode of that beat
  * FPD                  = depolarisation time (the sharp peak) -> T-wave (repolarisation), found on a
                           1-100 Hz filtered trace. Two end points are reported:
                             peak  : extremum of the T-wave deflection
                             end   : return to baseline - first time the T-wave has decayed to
                                     `end_frac` of its peak height above the diastolic baseline
                           FPDc = FPD / IBI**(1/3) (Fridericia, s)
  * conduction velocity  = plane-wave fit t = t0 + sx*x + sy*y over all activated electrodes
"""
from dataclasses import dataclass

import numpy as np

from . import detect, dsp, layout


@dataclass
class CardiacParams:
    k: float = 5.0                 # depolarisation threshold (x noise SD)
    polarity: str = "neg"          # polarity of the depolarisation spike
    depol_low: float = 10.0        # Hz, band for depolarisation detection
    depol_high: float = 2000.0
    dead_time: float = 0.2         # s, minimum beat-to-beat interval per electrode
    t_low: float = 1.0             # Hz, band for T-wave search
    t_high: float = 100.0
    min_channels: int = 5          # electrodes needed to call a beat
    fpd_min: float = 0.02          # s, earliest T-wave after depolarisation
    fpd_max: float = 0.6           # s, latest T-wave
    t_min_rel_amp: float = 0.1     # T amplitude must exceed this fraction of depol amplitude
    pitch_um: float = 200.0        # electrode pitch
    min_cv_channels: int = 6
    detector: str = "wavelet"      # event detector: wavelet | hybrid | threshold (see detect.py)
    end_frac: float = 0.10         # T-wave "returned to baseline" at this fraction of its peak height
    start: str = "extremum"        # FPD starts at: "extremum" (main sharp peak), "pre_peak" (the
                                   # opposite-sign peak just before it, e.g. the positive bump before a
                                   # negative spike) or "pre_onset" (where that bump rises from baseline)
    onset_lead: float = 0.005      # s, how far before the pre-peak its rise from baseline is searched
    onset_frac: float = 0.10       # the rise "starts" where it is this fraction of the bump height
    pre_win: float = 0.025         # s, how far before the main peak the pre-peak is searched
    min_r2: float = 0.7            # plane-wave fit quality needed to report a beat's CV


@dataclass
class CardiacResult:
    labels: list
    beat_times: np.ndarray         # (n_beats,) s, earliest depolarisation of each beat
    act: np.ndarray                # (n_ch, n_beats) absolute depolarisation time (NaN = none)
    fpd: np.ndarray               # (n_ch, n_beats) s
    amp: np.ndarray               # (n_ch, n_beats) depol amplitude (uV, signed)
    ibi: np.ndarray               # (n_beats-1,) s between successive beat onsets
    cv: np.ndarray                # (n_beats,) mm/s (NaN if fit failed)
    cv_angle: np.ndarray          # (n_beats,) deg of propagation direction
    cv_r2: np.ndarray
    params: CardiacParams
    fpd_end: np.ndarray = None    # (n_ch, n_beats) s, depolarisation -> return to baseline
    t_amp: np.ndarray = None      # (n_ch, n_beats) uV, T-wave height above baseline (signed)
    base: np.ndarray = None       # (n_ch, n_beats) uV, diastolic baseline used for the end point
    start_t: np.ndarray = None    # (n_ch, n_beats) s, time the FPD is measured from

    # -- summaries ------------------------------------------------------
    @property
    def rate_bpm(self):
        return 60.0 / np.median(self.ibi) if len(self.ibi) else np.nan

    @property
    def ibi_cv_pct(self):
        return 100 * np.std(self.ibi) / np.mean(self.ibi) if len(self.ibi) > 1 else np.nan

    @property
    def period(self):
        return float(np.median(self.ibi))

    def latency(self):
        """(n_ch, n_beats) depolarisation time relative to the reference channel's beat, wrapped
        to +-period/2 (s). Waves that take a sizeable part of the beat period (re-entry,
        spirals) are therefore shown as a phase, not as a spuriously large latency."""
        T = self.period
        return (self.act - self.beat_times[None, :] + T / 2) % T - T / 2

    def phase_stats(self):
        """Circular mean of the latency (ms) and phase-locking strength R (0..1) per channel.
        R near 1: the electrode fires at a fixed delay after the reference beat; near 0: it is not
        locked to it (different rhythm / region)."""
        T = self.period
        with np.errstate(all="ignore"):
            z = np.nanmean(np.exp(2j * np.pi * self.latency() / T), axis=1)
        return np.angle(z) * T / (2 * np.pi) * 1e3, np.abs(z)

    def phase_map_ms(self, min_lock=0.5):
        """Activation/phase map (ms); electrodes with locking R < min_lock are NaN."""
        mu, R = self.phase_stats()
        return np.where(R >= min_lock, mu, np.nan)

    def fpd_of(self, kind="peak"):
        """FPD matrix for 'peak' (T-wave extremum) or 'end' (return to baseline)."""
        return self.fpd_end if kind == "end" else self.fpd

    def fpdc(self, kind="peak"):
        """Fridericia-corrected FPD using the preceding interval (first beat: following)."""
        ibi = np.r_[self.ibi[:1], self.ibi] if len(self.ibi) else np.full(len(self.beat_times), np.nan)
        return self.fpd_of(kind) / np.cbrt(ibi)[None, :]

    def channel_table(self):
        """Per-channel medians -> dict of arrays (aligned with labels)."""
        with np.errstate(all="ignore"):
            return {
                "n_beats": np.sum(~np.isnan(self.act), axis=1),
                "phase_ms": self.phase_stats()[0],
                "lock_R": self.phase_stats()[1],
                "fpd_ms": 1e3 * np.nanmedian(self.fpd, axis=1),
                "fpdc_ms": 1e3 * np.nanmedian(self.fpdc(), axis=1),
                "fpd_end_ms": 1e3 * np.nanmedian(self.fpd_end, axis=1),
                "fpdc_end_ms": 1e3 * np.nanmedian(self.fpdc("end"), axis=1),
                "t_amp_uV": np.nanmedian(self.t_amp, axis=1),
                "amp_uV": np.nanmedian(self.amp, axis=1),
            }

    def summary(self):
        ok = ~np.isnan(self.cv)
        with np.errstate(all="ignore"):
            return {
                "n_beats": len(self.beat_times),
                "rate_bpm": self.rate_bpm,
                "ibi_ms": 1e3 * float(np.median(self.ibi)) if len(self.ibi) else np.nan,
                "ibi_cv_pct": self.ibi_cv_pct,
                "fpd_ms": 1e3 * float(np.nanmedian(self.fpd)),
                "fpdc_ms": 1e3 * float(np.nanmedian(self.fpdc())),
                "fpd_end_ms": 1e3 * float(np.nanmedian(self.fpd_end)),
                "fpdc_end_ms": 1e3 * float(np.nanmedian(self.fpdc("end"))),
                "cv_mm_s": float(np.nanmedian(self.cv)) if ok.any() else np.nan,
                "cv_angle_deg": float(np.nanmedian(self.cv_angle)) if ok.any() else np.nan,
                "planar_beats_pct": 100.0 * float(np.mean(ok)),
            }


def _pre_peaks(tr, idx, w, polarity):
    """Sample of the opposite-sign peak just before each main peak: for a negative main peak the
    highest point in the `w` samples before it (lowest for a positive one)."""
    out = np.asarray(idx).copy()
    sgn = -1.0 if polarity == "pos" else 1.0
    for i, c in enumerate(idx):
        a = max(0, int(c) - w)
        out[i] = a + int(np.argmax(sgn * tr[a:int(c) + 1]))
    return out


def _pre_onsets(tr, pp, lead, frac, polarity):
    """Sample where the pre-peak bump leaves the baseline: going back from the pre-peak `pp`, the
    last sample (within `lead` samples) that is still at or below `frac` of the bump height."""
    sgn = -1.0 if polarity == "pos" else 1.0
    out = np.asarray(pp).copy()
    for i, c in enumerate(pp):
        c = int(c)
        a = max(0, c - lead)
        seg = sgn * tr[a:c + 1]
        thr = seg.min() + frac * (seg[-1] - seg.min())
        below = np.flatnonzero(seg <= thr)
        out[i] = a + (int(below[-1]) if len(below) else 0)
    return out


def plane_wave(xy_um, t_s):
    """Fit t = t0 + g.xy. Returns (speed mm/s, direction deg, R^2). NaNs if degenerate."""
    A = np.c_[np.ones(len(t_s)), xy_um]
    coef, *_ = np.linalg.lstsq(A, t_s, rcond=None)
    g = coef[1:] * 1e3                          # s/um -> ms/um
    n = np.hypot(*g)
    if n == 0:
        return np.nan, np.nan, np.nan
    res = t_s - A @ coef
    ss = ((t_s - t_s.mean()) ** 2).sum()
    r2 = 1 - (res ** 2).sum() / ss if ss > 0 else np.nan
    # velocity vector = g / |g|^2 (um/ms = mm/s); direction of travel in grid coords (y down)
    v = g / n ** 2
    return 1.0 / n, float(np.degrees(np.arctan2(v[1], v[0]))), r2


def analyse(read_channel, labels, fs, duration, p=None, progress=None):
    """Run the full cardiac analysis.

    read_channel(label) -> raw trace (uV). Kept as a callback so nothing needs to sit in RAM.
    """
    p = p or CardiacParams()
    n = len(labels)
    per_ch = []                                 # (times, amps, xt, sample index, pre-peak sample)
    dp = detect.DetectParams(method=p.detector, polarity=p.polarity, k_hi=p.k, dead_time=p.dead_time)
    for i, l in enumerate(labels):
        x = read_channel(l)
        xd = dsp.bandpass(x, fs, p.depol_low, min(p.depol_high, fs / 2 * 0.95))
        xt = dsp.bandpass(x, fs, p.t_low, p.t_high)
        tm = detect.timing_trace(x, fs)
        ev = detect.detect_events(xd, fs, dp, tm)   # extremum on the true shape
        start = ev.idx
        if p.start in ("pre_peak", "pre_onset"):
            start = _pre_peaks(tm, ev.idx, max(1, int(p.pre_win * fs)), p.polarity)
            if p.start == "pre_onset":
                tms = dsp.lowpass(tm, fs, 800.0, 2) if fs / 2 > 1200 else tm    # tame noise for the foot
                start = _pre_onsets(tms, start, max(1, int(p.onset_lead * fs)), p.onset_frac, p.polarity)
        per_ch.append((ev.idx / fs, ev.amp, xt, ev.idx, start))
        if progress:
            progress(i + 1, n)

    # Reference channel = most detections (ties: largest median amplitude). Its detections define
    # the beats; every other channel contributes the detection nearest to each reference beat.
    score = [(len(c[0]), np.median(np.abs(c[1])) if len(c[0]) else 0) for c in per_ch]
    ref = max(range(n), key=lambda i: score[i])
    ref_t = per_ch[ref][0]
    if len(ref_t) < 3:
        raise ValueError("No beats detected - check polarity / threshold")
    med_ibi = float(np.median(np.diff(ref_t)))
    win = 0.5 * med_ibi                          # each detection belongs to its nearest beat
    nb = len(ref_t)
    act = np.full((n, nb), np.nan)
    amp = np.full((n, nb), np.nan)
    fpd = np.full((n, nb), np.nan)
    fpd_end = np.full((n, nb), np.nan)
    t_amp = np.full((n, nb), np.nan)
    base = np.full((n, nb), np.nan)
    sample_of = np.full((n, nb), -1, dtype=int)
    start_of = np.full((n, nb), -1, dtype=int)
    for ch, (t, a_, _, smp, pre) in enumerate(per_ch):
        if not len(t):
            continue
        j = np.clip(np.searchsorted(t, ref_t), 1, len(t) - 1) if len(t) > 1 else np.zeros(nb, int)
        cand = np.stack([np.maximum(j - 1, 0), j])
        best = cand[np.argmin(np.abs(t[cand] - ref_t), axis=0), np.arange(nb)]
        ok = np.abs(t[best] - ref_t) <= win
        # one detection may only serve one beat
        ok &= np.r_[True, best[1:] != best[:-1]]
        act[ch, ok], amp[ch, ok], sample_of[ch, ok] = t[best[ok]], a_[best[ok]], smp[best[ok]]
        start_of[ch, ok] = pre[best[ok]]
    keep = np.sum(~np.isnan(act), axis=0) >= p.min_channels
    act, amp, fpd, sample_of = act[:, keep], amp[:, keep], fpd[:, keep], sample_of[:, keep]
    start_of = start_of[:, keep]
    start_t = np.full(act.shape, np.nan)
    fpd_end, t_amp, base = fpd_end[:, keep], t_amp[:, keep], base[:, keep]
    nb = act.shape[1]
    if nb < 2:
        raise ValueError("Fewer than 2 beats seen on >= %d electrodes" % p.min_channels)
    onset = ref_t[keep]
    ibi = np.diff(onset)

    sgn = -1 if p.polarity == "neg" else 1       # expected T-wave is opposite to the spike
    for ch in range(n):
        t_ch, xt = per_ch[ch][0], per_ch[ch][2]
        for b in range(nb):
            s = sample_of[ch, b]
            if s < 0:
                continue
            st = start_of[ch, b] if start_of[ch, b] >= 0 else s     # where the FPD is measured from
            start_t[ch, b] = st / fs
            # search window ends before this electrode's own next depolarisation
            k = np.searchsorted(t_ch, act[ch, b]) + 1
            nxt = t_ch[k] - act[ch, b] if k < len(t_ch) else p.fpd_max
            hi = min(p.fpd_max, 0.7 * nxt)
            a, z = s + int(p.fpd_min * fs), s + int(hi * fs)
            if z <= a + 2 or z > len(xt):
                continue
            seg = -sgn * xt[a:z] if p.polarity != "both" else np.abs(xt[a:z])
            j = int(np.argmax(seg))
            if seg[j] >= p.t_min_rel_amp * abs(amp[ch, b]) and 0 < j < len(seg) - 1:
                fpd[ch, b] = (a + j - st) / fs
                # end of the T-wave: back to baseline. Baseline = late diastole just before this
                # electrode's next depolarisation (skipping its last 5 percent, the pre-upstroke bump)
                if k < len(t_ch):
                    g0, g1 = s + int(0.70 * nxt * fs), s + int(0.95 * nxt * fs)
                    if g1 > g0 + 2 and g1 <= len(xt):
                        bl = float(np.median(xt[g0:g1]))
                        pk = a + j
                        dev = -sgn * (xt[pk] - bl)           # positive when the T-wave rises above baseline
                        if p.polarity == "both":
                            dev = abs(xt[pk] - bl)
                        if dev > 0:
                            tail = (-sgn * (xt[pk:g1] - bl)) if p.polarity != "both" else np.abs(xt[pk:g1] - bl)
                            below = np.flatnonzero(tail <= p.end_frac * dev)
                            if len(below):
                                fpd_end[ch, b] = (pk + below[0] - st) / fs
                            t_amp[ch, b], base[ch, b] = xt[pk] - bl, bl

    T = float(np.median(ibi))
    pos = np.array([layout.label_to_rc(l) for l in labels], float)[:, ::-1] * p.pitch_um  # (x, y)
    cv, ang, r2 = np.full(nb, np.nan), np.full(nb, np.nan), np.full(nb, np.nan)
    for b in range(nb):
        ok = ~np.isnan(act[:, b])
        if ok.sum() >= p.min_cv_channels:
            lat = (act[ok, b] - onset[b] + T / 2) % T - T / 2
            cv[b], ang[b], r2[b] = plane_wave(pos[ok], lat)
            if not r2[b] >= p.min_r2:            # curved / re-entrant wave: no single velocity
                cv[b], ang[b] = np.nan, np.nan
    return CardiacResult(list(labels), onset, act, fpd, amp, ibi, cv, ang, r2, p, fpd_end, t_amp, base,
                         start_t)


def local_velocity(res, pitch_um=None):
    """Velocity field from the median activation map: a plane fit on each electrode's 3x3
    neighbourhood (latency differences wrapped to +-period/2 so spirals/curved waves work).

    Returns list of (label, x_um, y_um, speed_mm_s, angle_deg) for electrodes with >= 5 neighbours.
    """
    pitch = pitch_um or res.params.pitch_um
    T = res.period
    lat = res.phase_map_ms() / 1e3
    rc = {l: layout.label_to_rc(l) for l in res.labels}
    at = {rc[l]: lat[i] for i, l in enumerate(res.labels) if not np.isnan(lat[i])}
    out = []
    for l in res.labels:
        r, c = rc[l]
        if (r, c) not in at:
            continue
        pts = [(rr, cc) for rr in (r - 1, r, r + 1) for cc in (c - 1, c, c + 1) if (rr, cc) in at]
        if len(pts) < 5:
            continue
        xy = np.array([[cc - c, rr - r] for rr, cc in pts], float) * pitch
        dt = np.array([(at[q] - at[(r, c)] + T / 2) % T - T / 2 for q in pts])
        sp, ang, r2 = plane_wave(xy, dt)
        if r2 >= 0.5:
            out.append((l, c * pitch, r * pitch, sp, ang))
    return out
