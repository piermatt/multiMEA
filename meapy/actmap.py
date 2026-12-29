"""Activation maps: link per-electrode events into propagating waves and draw isochrone maps.

A *wave* is a set of events that are connected in space and time: two events on adjacent
electrodes (8-neighbourhood) closer than `link_ms` belong to the same wave. This copes with
regions that beat at different phases (a single global reference channel does not) and with slow
or curved conduction, as long as neighbouring electrodes activate within `link_ms` of each other.

Latency of an electrode = its activation time minus the earliest activation of the wave.
Activation time is the steepest down-stroke (`t_slope`, the intrinsic deflection) by default,
or the extremum (`t`) as Cardio2D reports it.
"""
from dataclasses import dataclass

import numpy as np
from scipy import interpolate

from . import detect, layout
from .cardiac import plane_wave


@dataclass
class MapParams:
    link_ms: float = 50.0            # max activation-time difference between adjacent electrodes
    min_electrodes: int = 9          # smallest wave that is kept (Cardio2D default: 9)
    time_key: str = "slope"          # slope | min
    max_span_ms: float = -1.0        # longest wave: <0 auto (0.95 x beat period), 0 unlimited, else ms
    pitch_um: float = 200.0


@dataclass
class Wave:
    t0: float                        # s, earliest activation
    lat_ms: np.ndarray               # (n_ch,) latency, NaN = electrode not in this wave
    amp: np.ndarray                  # (n_ch,) uV
    n: int
    span_ms: float
    cv_mm_s: float = np.nan
    cv_angle: float = np.nan
    cv_r2: float = np.nan


def detect_all(read_channel, labels, fs, dparams=None, progress=None):
    """Run the event detector on every electrode. Returns list of detect.Events (label order)."""
    dparams = dparams or detect.DetectParams()
    out = []
    for i, l in enumerate(labels):
        raw = read_channel(l)
        out.append(detect.detect_events(detect.prefilter(raw, fs), fs, dparams,
                                        detect.timing_trace(raw, fs)))
        if progress:
            progress(i + 1, len(labels))
    return out


def _times(ev, key):
    if key == "slope":
        return np.where(np.isnan(ev.t_slope), ev.t, ev.t_slope)
    return ev.t


def build_waves(events, labels, p=None):
    """Group events into waves and compute latencies. Returns list[Wave] sorted by time."""
    p = p or MapParams()
    n = len(labels)
    times = [_times(e, p.time_key) for e in events]
    N = sum(len(t) for t in times)
    if N == 0:
        return []
    rc = {l: layout.label_to_rc(l) for l in labels}
    pos = {rc[l]: i for i, l in enumerate(labels)}
    link = p.link_ms * 1e-3
    pitch = p.pitch_um
    xy = np.array([rc[l] for l in labels], float)[:, ::-1] * pitch
    nbrs = []
    for l in labels:
        r, c = rc[l]
        nbrs.append([pos[(r + dr, c + dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                     if (dr or dc) and (r + dr, c + dc) in pos])

    # A wave may not outlast one beat: otherwise a slow wave and the next beat's wave chain together.
    span = p.max_span_ms * 1e-3
    if p.max_span_ms < 0:
        ibis = np.concatenate([np.diff(t) for t in times if len(t) > 3] or [np.array([1.0])])
        span = 0.95 * float(np.median(ibis))
    elif p.max_span_ms == 0:
        span = np.inf

    ch_of = np.concatenate([np.full(len(t), i) for i, t in enumerate(times)])
    t_all = np.concatenate(times)
    a_all = np.concatenate([e.amp for e in events])
    order = np.argsort(t_all, kind="stable")
    wave_of = np.full(N, -1)
    wave_start, members = [], []                  # per wave: first time, {channel: event index}
    last = [(-np.inf, -1)] * n                    # per channel: (time, wave) of its latest event
    for k in order:
        ch, t = ch_of[k], t_all[k]
        best, best_dt = -1, link
        for nb in nbrs[ch]:
            tn, wn = last[nb]
            if wn >= 0 and t - tn <= best_dt and t - wave_start[wn] <= span and ch not in members[wn]:
                best, best_dt = wn, t - tn
        if best < 0:
            best = len(wave_start)
            wave_start.append(t)
            members.append({})
        members[best][ch] = k
        wave_of[k] = best
        last[ch] = (t, best)

    waves = []
    for w, mem in enumerate(members):
        if len(mem) < p.min_electrodes:
            continue
        lat = np.full(n, np.nan)
        amp = np.full(n, np.nan)
        for ch, k in mem.items():
            lat[ch], amp[ch] = t_all[k], a_all[k]
        t0 = np.nanmin(lat)
        lat = (lat - t0) * 1e3
        ok = ~np.isnan(lat)
        cv, ang, r2 = plane_wave(xy[ok], lat[ok] * 1e-3) if ok.sum() >= 6 else (np.nan,) * 3
        waves.append(Wave(float(t0), lat, amp, int(ok.sum()), float(np.nanmax(lat)), cv, ang, r2))
    waves.sort(key=lambda w: w.t0)
    return waves


def median_map(waves):
    """Typical propagation pattern: per-electrode median latency across waves, and the fraction
    of waves each electrode took part in."""
    if not waves:
        return None, None
    L = np.stack([w.lat_ms for w in waves])
    with np.errstate(all="ignore"):
        med = np.nanmedian(L, axis=0)
    return med, np.mean(~np.isnan(L), axis=0)


def local_velocity(lat_ms, labels, pitch_um=200.0, min_r2=0.5):
    """3x3 plane fit around every electrode. Returns list of (label, x_um, y_um, mm/s, angle_deg)
    where the angle is the direction of travel in grid coordinates (x right, y down)."""
    rc = {l: layout.label_to_rc(l) for l in labels}
    at = {rc[l]: lat_ms[i] * 1e-3 for i, l in enumerate(labels) if not np.isnan(lat_ms[i])}
    out = []
    for l in labels:
        r, c = rc[l]
        if (r, c) not in at:
            continue
        pts = [(rr, cc) for rr in (r - 1, r, r + 1) for cc in (c - 1, c, c + 1) if (rr, cc) in at]
        if len(pts) < 5:
            continue
        xy = np.array([[cc - c, rr - r] for rr, cc in pts], float) * pitch_um
        dt = np.array([at[q] - at[(r, c)] for q in pts])
        sp, ang, r2 = plane_wave(xy, dt)
        if r2 >= min_r2 and np.isfinite(sp):
            out.append((l, c * pitch_um, r * pitch_um, sp, ang))
    return out


def interpolate_grid(labels, values, upsample=8, shape=(12, 12)):
    """Smooth the 12x12 electrode values to a fine grid (NaN outside the electrodes' hull and
    where fewer than 3 data points support the estimate)."""
    pts, vals = [], []
    for l, v in zip(labels, values):
        if not np.isnan(v):
            r, c = layout.label_to_rc(l)
            pts.append((c, r))
            vals.append(v)
    if len(vals) < 4:
        return None
    pts, vals = np.array(pts, float), np.array(vals)
    gx = np.linspace(0, shape[1] - 1, (shape[1] - 1) * upsample + 1)
    gy = np.linspace(0, shape[0] - 1, (shape[0] - 1) * upsample + 1)
    X, Y = np.meshgrid(gx, gy)
    try:
        Z = interpolate.griddata(pts, vals, (X, Y), method="cubic")
    except Exception:                                   # collinear points etc.
        Z = interpolate.griddata(pts, vals, (X, Y), method="linear")
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    return X, Y, np.clip(Z, lo, hi)


def draw_map(ax, labels, lat_ms, pitch_um=200.0, interpolate_map=True, iso_ms=0.0, arrows=True,
             vmax=None, cmap="turbo_r", title=None, show_labels=False):
    """Draw one activation map on `ax`. Returns the image/contour mappable for a colorbar."""
    lat = np.asarray(lat_ms, float)
    vmax = vmax or max(1.0, float(np.nanmax(lat)) if np.isfinite(lat).any() else 1.0)
    ax.set_facecolor("0.93")
    mappable = None
    if interpolate_map:
        g = interpolate_grid(labels, lat)
        if g is not None:
            X, Y, Z = g
            mappable = ax.imshow(Z, extent=(-0.5, 11.5, 11.5, -0.5), origin="upper", cmap=cmap,
                                 vmin=0, vmax=vmax, interpolation="bilinear", aspect="equal")
            if iso_ms and np.isfinite(Z).any():
                levels = np.arange(0, vmax + iso_ms, iso_ms)
                cs = ax.contour(X, Y, Z, levels=levels, colors="k", linewidths=0.7)
                ax.clabel(cs, fmt="%g", fontsize=6)
    if mappable is None:
        mappable = ax.imshow(layout.grid(labels, lat), cmap=cmap, vmin=0, vmax=vmax, aspect="equal")
    rc = np.array([layout.label_to_rc(l) for l in labels])
    has = ~np.isnan(lat)
    ax.scatter(rc[has, 1], rc[has, 0], s=7, c="k", alpha=.5, linewidths=0)
    ax.scatter(rc[~has, 1], rc[~has, 0], s=7, facecolors="none", edgecolors="0.6", linewidths=.5)
    if has.any():
        e = np.nanargmin(lat)
        ax.plot(rc[e, 1], rc[e, 0], "w*", ms=11, mec="k", mew=.8)
    if arrows:
        lv = local_velocity(lat, labels, pitch_um)
        if lv:
            ax.quiver([v[1] / pitch_um for v in lv], [v[2] / pitch_um for v in lv],
                      [np.cos(np.radians(v[4])) for v in lv], [np.sin(np.radians(v[4])) for v in lv],
                      angles="xy", pivot="mid", scale=22, width=.0035, color="k", alpha=.8)
    if show_labels:
        for l, (r, c) in zip(labels, rc):
            ax.text(c, r, l, fontsize=4, ha="center", va="center", color="0.2")
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(11.5, -0.5)
    ax.set_xticks(range(12))
    ax.set_xticklabels(layout.COLS, fontsize=6)
    ax.set_yticks(range(12))
    ax.set_yticklabels(range(1, 13), fontsize=6)
    if title:
        ax.set_title(title, fontsize=9)
    return mappable


def window_map(events, labels, t0, width_s, key="slope"):
    """Composite map: for each electrode the first activation in [t0, t0 + width), as latency (ms)
    from the earliest of them. Shows all fronts that are active in the window at once."""
    lat = np.full(len(labels), np.nan)
    for i, e in enumerate(events):
        t = _times(e, key)
        k = np.searchsorted(t, t0)
        if k < len(t) and t[k] < t0 + width_s:
            lat[i] = t[k]
    if np.isnan(lat).all():
        return lat
    return (lat - np.nanmin(lat)) * 1e3


def estimate_period(events):
    """Typical beat period (s): median interval between successive events on an electrode."""
    ibis = np.concatenate([np.diff(e.t) for e in events if len(e) > 3] or [np.array([1.0])])
    return float(np.median(ibis))


def beat_starts(waves, period, pre=0.01):
    """Start time of each beat, taken from the waves: a new beat starts at the first wave that
    begins at least 0.9 periods after the previous beat's start. `pre` (s) is how far before
    that wave the window opens."""
    starts = []
    for w in sorted(waves, key=lambda w: w.t0):
        if not starts or w.t0 - pre >= starts[-1] + 0.9 * period:
            starts.append(w.t0 - pre)
    return starts


def velocity_arrays(lat_ms, labels, pitch_um=200.0, min_r2=0.5):
    """Local conduction speed (mm/s) and direction (deg) per electrode from a latency map
    (3x3 plane fit; NaN where there is no reliable fit). `pitch_um` is the centre-to-centre
    electrode spacing."""
    lv = local_velocity(lat_ms, labels, pitch_um, min_r2)
    idx = {l: i for i, l in enumerate(labels)}
    sp = np.full(len(labels), np.nan)
    an = np.full(len(labels), np.nan)
    for l, _, _, s, a in lv:
        sp[idx[l]], an[idx[l]] = s, a
    return sp, an


def median_velocity(events, labels, beats, width_s, key="slope", pitch_um=200.0, min_r2=0.5):
    """Velocity map over all beats: per-electrode median speed, circular-mean direction, the
    fraction of beats that gave a reliable value, and the number of beats used."""
    S, A = [], []
    for t0 in beats:
        lat = window_map(events, labels, t0, width_s, key)
        if np.sum(~np.isnan(lat)) < 9:
            continue
        sp, an = velocity_arrays(lat, labels, pitch_um, min_r2)
        S.append(sp)
        A.append(an)
    if not S:
        return None
    S, A = np.array(S), np.array(A)
    with np.errstate(all="ignore"):
        speed = np.nanmedian(S, axis=0)
        ang = np.degrees(np.angle(np.nanmean(np.exp(1j * np.radians(A)), axis=0)))
    return speed, ang, np.mean(~np.isnan(S), axis=0), len(S)


def draw_velocity(ax, labels, speed, angle, pitch_um=200.0, interpolate_map=True, vmax=None,
                  cmap="plasma", title=None, arrows=True):
    """Conduction-velocity map: colour = speed (mm/s), arrows = direction of travel."""
    speed = np.asarray(speed, float)
    ok = np.isfinite(speed)
    vmax = vmax or (float(np.nanpercentile(speed[ok], 95)) if ok.any() else 1.0)
    vmax = max(vmax, 1e-6)
    ax.set_facecolor("0.93")
    mappable = None
    if interpolate_map:
        g = interpolate_grid(labels, speed)
        if g is not None:
            X, Y, Z = g
            mappable = ax.imshow(Z, extent=(-0.5, 11.5, 11.5, -0.5), origin="upper", cmap=cmap,
                                 vmin=0, vmax=vmax, interpolation="bilinear", aspect="equal")
    if mappable is None:
        mappable = ax.imshow(layout.grid(labels, speed), cmap=cmap, vmin=0, vmax=vmax, aspect="equal")
    rc = np.array([layout.label_to_rc(l) for l in labels])
    ax.scatter(rc[ok, 1], rc[ok, 0], s=6, c="k", alpha=.4, linewidths=0)
    ax.scatter(rc[~ok, 1], rc[~ok, 0], s=7, facecolors="none", edgecolors="0.6", linewidths=.5)
    if arrows and ok.any():
        a = np.radians(np.asarray(angle, float)[ok])
        ax.quiver(rc[ok, 1], rc[ok, 0], np.cos(a), np.sin(a), angles="xy", pivot="mid", scale=22,
                  width=.0035, color="w", edgecolor="k", linewidth=.3)
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(11.5, -0.5)
    ax.set_xticks(range(12))
    ax.set_xticklabels(layout.COLS, fontsize=6)
    ax.set_yticks(range(12))
    ax.set_yticklabels(range(1, 13), fontsize=6)
    if title:
        ax.set_title(title, fontsize=9)
    return mappable
