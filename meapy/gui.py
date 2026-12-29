"""PyQt5 desktop app: load a Cardio2D .c2d, filter, detect, and analyse spike trains."""
import csv
import sys

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as Canvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as Toolbar
from matplotlib.figure import Figure
from PyQt5 import QtCore, QtWidgets as W

from . import AUTHOR, CONTACT, APP_NAME, __version__, actmap, cardiac, detect, dsp, layout, spikes, trains

INFO_HTML = """
<h2>%(name)s v%(ver)s</h2>
<p>Analysis of Multi Channel Systems Cardio2D (.c2d) microelectrode-array recordings:
filtering, spike / event detection, rasters and firing rates, connectivity, bursts,
cardiac field-potential analysis (beat rate, FPD) and activation maps.</p>

<h3>Author and contact</h3>
<p><b>%(author)s</b><br>
<a href="mailto:%(mail)s">%(mail)s</a></p>
<p>Developed with the assistance of Claude (Anthropic).</p>

<h3>Credits</h3>
<ul>
<li><b>MEA_toolbox</b> by <i>helgeanl</i>, with contributor <i>A-make</i> (MATLAB, github.com/helgeanl/MEA_toolbox): the starting
point for the structure and the analyses ported here (filters, spike cutouts / PCA,
firing rates, spike-count connectivity, cross-correlation).</li>
<li><b>MEA-NAP</b> (SAND Lab, github.com/SAND-Lab/MEA-NAP, GPL-3.0): inspiration for the wavelet
event detector and peak-alignment checks. Re-implemented here, no code copied.<br>
Sit TPH, Feord RC, Dunn AWE, Chabros J, Oluigbo D, Smith HH, Burn L, Chang E, Boschi A, Yuan Y,
Gibbons GM, Khayat-Khoei M, De Angelis F, Hemberg E, Hemberg M, Lancaster MA, Lakatos A,
Eglen SJ, Paulsen O, Mierau SB. <i>MEA-NAP: A flexible network analysis pipeline for neuronal 2D
and 3D organoid multielectrode recordings.</i> Cell Reports Methods 4, 100901 (2024).
doi:10.1016/j.crmeth.2024.100901</li>
<li><b>Wavelet spike detection</b> (bior1.5 continuous wavelet transform; the paper's Bayesian
thresholding step is not used): Nenadic Z, Burdick JW. <i>Spike detection using the continuous wavelet transform.</i>
IEEE Trans Biomed Eng 52, 74-87 (2005). doi:10.1109/TBME.2004.839800</li>
<li><b>Multi Channel Systems</b> (MEA2100-Mini, Cardio2D): the recording hardware and software.
The .c2d reader is based on reverse-engineering the file layout; Cardio2D's own .c2r results
were used as a reference to benchmark the detectors.</li>
</ul>

<h3>Software packages</h3>
<p><b>Used directly by the program</b></p>
<ul>
<li>Python 3.12 and its standard library (PSF License)</li>
<li>NumPy: arrays and numerics (BSD)</li>
<li>SciPy: filters, signal processing, interpolation (BSD)</li>
<li>Matplotlib: all plots and maps (PSF-based Matplotlib License)</li>
<li>PyWavelets: wavelets for event detection (MIT and BSD-3-Clause)</li>
<li>PyQt5, by Riverbank Computing: desktop interface (GPL v3)</li>
</ul>
<p><b>Installed with the packages above</b></p>
<ul>
<li>Qt 5, through PyQt5-Qt5 (LGPL v3)</li>
<li>PyQt5-sip (BSD-2-Clause)</li>
<li>Pillow (MIT-CMU)</li>
<li>ContourPy (BSD-3-Clause)</li>
<li>cycler (BSD)</li>
<li>fontTools (MIT)</li>
<li>kiwisolver (BSD)</li>
<li>pyparsing (MIT)</li>
<li>python-dateutil (BSD / Apache 2.0)</li>
<li>six (MIT)</li>
<li>packaging (Apache 2.0 / BSD-2-Clause)</li>
</ul>
<p><b>Used to build the Windows exe</b></p>
<ul>
<li>PyInstaller (GPL v2 or later, with an exception for the programs it builds)</li>
<li>pyinstaller-hooks-contrib (Apache 2.0 / GPL v2)</li>
<li>altgraph (MIT), pefile (MIT), pywin32-ctypes (BSD-3-Clause)</li>
</ul>

<h3>Quick start</h3>
<ol>
<li>Open a .c2d file (button, top left).</li>
<li><b>Traces / Raster / Connectivity / Bursts / Spike PCA</b>: set filter and detection in the
sidebar, press <i>Detect spikes</i>.</li>
<li><b>Cardiac</b>: beat rate, FPD and activation phase for field-potential recordings.</li>
<li><b>Activation maps</b>: <i>1. Detect events</i>, then browse beats, waves or time windows.</li>
</ol>

<h3>Full activation map of every beat</h3>
<ol>
<li>Open <b>Activation maps</b> and press <b>1. Detect events</b> (about 15 s).</li>
<li>Leave <b>View = Full beat (all electrodes)</b> (the default). Each beat gets one map that shows
the first activation of every electrode within one beat period, so all fronts of that beat appear
together. <b>Beat / wave #</b> selects the beat; <b>Play</b> steps through all of them.</li>
<li>The window length is set automatically to the beat period. Change <b>Window (ms)</b> to make it
longer or shorter. A window longer than the period mixes two beats.</li>
<li>Use <b>Isochrone step</b> 10-20 ms, switch <b>Interpolate</b> off to see the raw electrode values,
<b>Export CSV</b> to save the latency table, or the PNG option to save the picture.</li>
<li>Use <b>View = Single wave</b> to see only the electrodes physically linked in one propagating
front (smaller, cleaner), or <b>Time window</b> to choose the start time yourself.</li>
</ol>

<h3>Parameter reference</h3>

<h4>Sidebar: filter + detection (spike tabs)</h4>
<table cellpadding="3">
<tr><td><b>Preset</b></td><td>Neuronal spikes (200-3000 Hz, 1 ms dead time) or Cardiac FP (10-2000 Hz, 200 ms dead time). Fills the fields below.</td></tr>
<tr><td><b>Filter</b></td><td>Zero-phase Butterworth: bandpass, highpass, lowpass or none.</td></tr>
<tr><td><b>Low / High cut (Hz)</b></td><td>Filter corner frequencies. High cut must stay below half the sampling rate.</td></tr>
<tr><td><b>Order</b></td><td>Filter steepness (3 is a good default).</td></tr>
<tr><td><b>Threshold (x noise SD)</b></td><td>Detection level in units of the robust noise estimate (median absolute deviation / 0.6745). Higher = fewer, more certain spikes.</td></tr>
<tr><td><b>Polarity</b></td><td>neg: negative-going spikes, pos: positive-going, both.</td></tr>
<tr><td><b>Dead time (ms)</b></td><td>Minimum gap between two detections on one electrode. Keep it near the real refractory period (about 1 ms for neurons, 200 ms for a beating culture).</td></tr>
<tr><td><b>Reject |amp| > uV</b></td><td>Discards events larger than this, e.g. stimulation artefacts. 0 = off.</td></tr>
<tr><td><b>Start / End (s)</b></td><td>Analysis window for the spike tabs. End 0 = end of recording.</td></tr>
</table>

<h4>Traces</h4>
<p><b>Channel</b> (or click an electrode in the small map), <b>From / Length (s)</b> shows that stretch of
raw and filtered signal with the threshold and detected spikes; <b>PSD</b> adds the power spectrum.</p>

<h4>Raster / MFR, Connectivity, Bursts, Spike PCA</h4>
<table cellpadding="3">
<tr><td><b>MFR</b></td><td>Mean firing rate = spikes / duration, drawn on the electrode grid.</td></tr>
<tr><td><b>Window / bin (ms)</b></td><td>Connectivity: spike count mode counts spikes of channel B within this time after each spike of A; cross-correlation mode bins the spike trains with this width.</td></tr>
<tr><td><b>Max ISI (ms)</b></td><td>Bursts: spikes closer than this belong to the same burst.</td></tr>
<tr><td><b>Min spikes</b></td><td>Bursts: smallest number of spikes that counts as a burst.</td></tr>
<tr><td><b>NB bin (ms), NB thr, NB min ch</b></td><td>Network bursts: bin size of the pooled spike histogram, level (fraction of its maximum) that starts a network burst, and how many electrodes must take part.</td></tr>
<tr><td><b>Spike PCA</b></td><td>Principal components of the spike waveforms of the selected channel.</td></tr>
</table>

<h4>Cardiac tab</h4>
<table cellpadding="3">
<tr><td><b>Sharp-peak polarity, Threshold</b></td><td>Polarity (neg / pos) and detection level of the initial sharp peak, which is the start of the FPD.</td></tr>
<tr><td><b>Min beat gap (ms)</b></td><td>Shortest allowed interval between beats on one electrode.</td></tr>
<tr><td><b>Max FPD (ms)</b></td><td>Latest time after depolarisation where the T-wave is searched.</td></tr>
<tr><td><b>Pitch (um)</b></td><td>Electrode spacing (200 um for MEA_12x12_200_30), used for conduction velocity.</td></tr>
<tr><td><b>FPD / FPDc</b></td><td>Field potential duration: from the initial sharp peak to the T-wave-like repolarisation deflection. FPDc is the Fridericia correction (FPD / cube root of the beat interval in seconds).</td></tr>
<tr><td><b>Plot</b></td><td>FPD detail: one example beat of the selected channel with the sharp peak, T-wave peak, return to baseline and FPD arrows, plus the FPD map, FPD of that channel over all beats, and the distribution over all electrodes. Overview: phase map, FPD map, amplitude, beat interval and a T-wave check.</td></tr>
<tr><td><b>FPD ends at</b></td><td>T-wave peak: time to the extremum of the repolarisation deflection. Return to baseline: time until the T-wave has decayed back to the baseline level.</td></tr>
<tr><td><b>Baseline level (percent of T peak)</b></td><td>The T-wave counts as back to baseline when it has decayed to this percentage of its peak height above the diastolic baseline (default 10). Applies on the next analysis. The baseline is the level just before the electrode's next sharp peak.</td></tr>
<tr><td><b>FPD starts at</b></td><td>Main sharp peak: the extremum of the fast deflection. Opposite-sign peak just before it: the peak of opposite sign immediately preceding the main deflection (for example the positive bump before a negative spike); it is searched within the Pre-peak window. Only the start of the FPD moves; the T-wave search stays anchored on the main peak. Applies on the next analysis.</td></tr>
<tr><td><b>Rise: max lead (ms)</b></td><td>Used by "Start of that rise (leaves baseline)": the opposite-sign bump is followed back from its peak to the point where it leaves the baseline (where it is 10 percent of its height), looking at most this many ms before the peak (1-5 ms is typical). If the bump rises more slowly than that, the start is placed at this limit. Applies on the next analysis.</td></tr>
<tr><td><b>Pre-peak window (ms)</b></td><td>How far before the main peak the opposite-sign peak is searched (default 25 ms). Make it shorter if it picks up the end of the previous T-wave.</td></tr>
<tr><td><b>Fridericia-corrected</b></td><td>Plots FPDc instead of FPD.</td></tr>
<tr><td><b>Beat # / Map shows / Play beats</b></td><td>Beat # selects the beat. Map shows: Selected beat draws the FPD map of that beat (same colour scale for all beats, so differences are visible); Median over all beats draws the typical map. The annotated example trace follows the same beat (the nearest beat with a valid FPD on the selected channel). Play beats steps through the beats automatically.</td></tr>
<tr><td><b>Phase-locked</b></td><td>Electrodes that fire at a fixed delay after the reference channel. The others beat out of phase and are masked in the phase map.</td></tr>
</table>

<h4>Activation maps: detection row</h4>
<table cellpadding="3">
<tr><td><b>Method</b></td><td>wavelet: multi-scale wavelet detector (recommended; finds weak beats); hybrid: wavelet plus a rhythm check that rescues weaker events and fills missed beats; threshold: simple level crossing.</td></tr>
<tr><td><b>Polarity</b></td><td>Direction of the activation deflection (neg for most field potentials).</td></tr>
<tr><td><b>k high</b></td><td>Confidence needed for an event (in noise units). Raise to remove false events, lower to catch weak ones.</td></tr>
<tr><td><b>k low (hybrid)</b></td><td>Weaker candidates, accepted only if they fit the electrode's own beat rhythm.</td></tr>
<tr><td><b>Width min / max (ms)</b></td><td>Expected duration of the fast deflection; sets the wavelet scales. About 1-6 ms for cardiac field potentials, 0.4-0.8 ms for neuronal spikes.</td></tr>
<tr><td><b>Dead time (ms)</b></td><td>Minimum interval between events on one electrode (about 200 ms for cardiac).</td></tr>
<tr><td><b>Reject |amp| > uV</b></td><td>Drops events larger than this, e.g. stimulation artefacts. 0 = off.</td></tr>
</table>

<h4>Activation maps: wave row</h4>
<table cellpadding="3">
<tr><td><b>Link (ms)</b></td><td>Two events on neighbouring electrodes belong to the same wave if they are closer than this. Larger = bigger waves; too large merges separate fronts.</td></tr>
<tr><td><b>Min electrodes</b></td><td>Smallest wave that is kept.</td></tr>
<tr><td><b>Max span (ms)</b></td><td>Longest allowed wave. -1 = automatic (0.95 x beat period), 0 = unlimited, otherwise a value in ms.</td></tr>
<tr><td><b>Electrode pitch (um)</b></td><td>Centre-to-centre distance between neighbouring electrodes, used for all velocities. 200 um for MEA_12x12_200_30 (read from the file). The 30 um in that name is the electrode diameter, not the spacing; conduction velocity scales directly with this value, so only change it if your array really has a different pitch.</td></tr>
<tr><td><b>Activation time</b></td><td>slope: steepest down-stroke (intrinsic deflection, less jitter); min: the signal minimum, as Cardio2D reports it (a few ms later).</td></tr>
</table>

<h4>Activation maps: view row</h4>
<table cellpadding="3">
<tr><td><b>Map</b></td><td>Activation latency (ms from the earliest electrode) or Conduction velocity (local speed in mm/s as colour, direction of travel as arrows; from a plane fit over each 3x3 electrode neighbourhood). With View = Median of waves, the velocity map is the median over all beats.</td></tr>
<tr><td><b>View</b></td><td>Full beat: one map per beat with all electrodes. Single wave: one linked front. Time window: first activation in a window you choose. Median of waves: typical pattern over all waves.</td></tr>
<tr><td><b>Beat / wave #</b></td><td>Which beat (or wave) to show.</td></tr>
<tr><td><b>Window start (s) / Window (ms)</b></td><td>Time window view: start and length. Full beat view: the length (set automatically to the beat period).</td></tr>
<tr><td><b>Isochrone step (ms)</b></td><td>Spacing of the contour lines of equal activation time. 0 = off.</td></tr>
<tr><td><b>Interpolate</b></td><td>Smooth map between electrodes. Off shows the electrode values only.</td></tr>
<tr><td><b>Velocity arrows</b></td><td>Local direction and speed of propagation (plane fit over each 3x3 electrode neighbourhood).</td></tr>
<tr><td><b>Play</b></td><td>Steps through beats, waves or windows automatically.</td></tr>
</table>
<p>In the maps: colour = latency from the earliest electrode (white star) in ms; grey circles = electrodes
without activation in that map; the panel on the right shows all events in time with the current beat or wave marked.</p>
<p><i>Research use only. Check detections against the raw traces before drawing conclusions.</i></p>
"""
from .session import PRESETS, Session


class Plot(W.QWidget):
    def __init__(self):
        super().__init__()
        self.fig = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = Canvas(self.fig)
        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(Toolbar(self.canvas, self))
        lay.addWidget(self.canvas)

    def clear(self):
        self.fig.clear()
        return self.fig

    def draw(self):
        self.canvas.draw_idle()


class Worker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, int)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.fn(lambda i, n: self.progress.emit(i, n))
        except Exception as e:          # report in the UI instead of dying in a thread
            self.failed.emit(repr(e))


def spin(lo, hi, val, step=1.0, dec=1):
    s = W.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setValue(val)
    s.setSingleStep(step)
    s.setDecimals(dec)
    return s


class MainWindow(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("%s v%s" % (APP_NAME, __version__))
        self.resize(1400, 850)
        self.s = None
        self.channel = None
        self._build()

    # ---- UI construction ------------------------------------------------
    def _build(self):
        side = W.QVBoxLayout()
        b = W.QPushButton("Open .c2d ...")
        b.clicked.connect(self.open_file)
        side.addWidget(b)
        self.info = W.QLabel("No file loaded")
        self.info.setWordWrap(True)
        side.addWidget(self.info)

        g = W.QGroupBox("Filter + detection")
        f = W.QFormLayout(g)
        self.preset = W.QComboBox()
        self.preset.addItems(list(PRESETS))
        self.preset.currentTextChanged.connect(self.apply_preset)
        self.filt = W.QComboBox()
        self.filt.addItems(["bandpass", "highpass", "lowpass", "none"])
        self.low, self.high = spin(0.1, 20000, 200), spin(1, 20000, 3000)
        self.order = spin(1, 8, 3, 1, 0)
        self.k = spin(1, 30, 5, 0.5)
        self.pol = W.QComboBox()
        self.pol.addItems(["neg", "pos", "both"])
        self.dead = spin(0.1, 2000, 1.0, 0.5)
        self.maxamp = spin(0, 100000, 0, 100, 0)
        self.t0, self.t1 = spin(0, 1e5, 0), spin(0, 1e5, 0)
        for label, w in [("Preset", self.preset), ("Filter", self.filt), ("Low cut (Hz)", self.low),
                         ("High cut (Hz)", self.high), ("Order", self.order),
                         ("Threshold (x noise SD)", self.k), ("Polarity", self.pol),
                         ("Dead time (ms)", self.dead), ("Reject |amp| > uV (0=off)", self.maxamp),
                         ("Start (s)", self.t0), ("End (s, 0=end)", self.t1)]:
            f.addRow(label, w)
        side.addWidget(g)
        self.run_btn = W.QPushButton("Detect spikes (all channels)")
        self.run_btn.clicked.connect(self.run_detection)
        side.addWidget(self.run_btn)
        self.bar = W.QProgressBar()
        side.addWidget(self.bar)
        eb = W.QPushButton("Export CSV ...")
        eb.clicked.connect(self.export)
        side.addWidget(eb)
        side.addStretch()
        sw = W.QWidget()
        sw.setLayout(side)
        sw.setFixedWidth(270)

        self.tabs = W.QTabWidget()
        self.p_trace, self.p_raster, self.p_conn = Plot(), Plot(), Plot()
        self.p_burst, self.p_pca, self.p_card, self.p_act = Plot(), Plot(), Plot(), Plot()
        self.tabs.addTab(self._trace_tab(), "Traces")
        self.tabs.addTab(self.p_raster, "Raster / MFR")
        self.tabs.addTab(self._conn_tab(), "Connectivity")
        self.tabs.addTab(self._burst_tab(), "Bursts")
        self.tabs.addTab(self._pca_tab(), "Spike PCA")
        self.tabs.addTab(self._cardiac_tab(), "Cardiac")
        self.tabs.addTab(self._act_tab(), "Activation maps")
        info = W.QTextBrowser()
        info.setOpenExternalLinks(True)
        info.setHtml(INFO_HTML % dict(name=APP_NAME, ver=__version__, author=AUTHOR, mail=CONTACT))
        self.tabs.addTab(info, "Info")
        self.tabs.currentChanged.connect(self.refresh)

        c = W.QWidget()
        h = W.QHBoxLayout(c)
        h.addWidget(sw)
        h.addWidget(self.tabs, 1)
        self.setCentralWidget(c)
        self.status = self.statusBar()

    def _trace_tab(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        row = W.QHBoxLayout()
        self.ch_box = W.QComboBox()
        self.ch_box.currentTextChanged.connect(self.set_channel)
        self.view_t0, self.view_len = spin(0, 1e5, 0, 0.5, 2), spin(0.01, 600, 2, 0.5, 2)
        self.show_psd = W.QCheckBox("PSD")
        for t, x in [("Channel", self.ch_box), ("From (s)", self.view_t0),
                     ("Length (s)", self.view_len), ("", self.show_psd)]:
            row.addWidget(W.QLabel(t))
            row.addWidget(x)
        row.addStretch()
        b = W.QPushButton("Update")
        b.clicked.connect(self.draw_trace)
        row.addWidget(b)
        v.addLayout(row)
        v.addWidget(self.p_trace, 1)
        self.p_trace.canvas.mpl_connect("button_press_event", self._grid_click)
        return w

    def _conn_tab(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        row = W.QHBoxLayout()
        self.delta = spin(0, 1000, 5, 1, 1)
        self.conn_mode = W.QComboBox()
        self.conn_mode.addItems(["Spike count (window)", "Cross-correlation (binned)"])
        row.addWidget(self.conn_mode)
        row.addWidget(W.QLabel("Window / bin (ms)"))
        row.addWidget(self.delta)
        b = W.QPushButton("Compute")
        b.clicked.connect(self.draw_conn)
        row.addWidget(b)
        row.addStretch()
        v.addLayout(row)
        v.addWidget(self.p_conn, 1)
        return w

    def _burst_tab(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        row = W.QHBoxLayout()
        self.b_isi, self.b_n = spin(1, 5000, 100, 10, 0), spin(2, 100, 5, 1, 0)
        self.nb_bin, self.nb_thr = spin(1, 500, 10, 5, 0), spin(0.01, 1, 0.15, 0.05, 2)
        self.nb_ch = spin(1, 120, 3, 1, 0)
        for t, x in [("Max ISI (ms)", self.b_isi), ("Min spikes", self.b_n), ("NB bin (ms)", self.nb_bin),
                     ("NB thr (x max)", self.nb_thr), ("NB min ch", self.nb_ch)]:
            row.addWidget(W.QLabel(t))
            row.addWidget(x)
        b = W.QPushButton("Detect bursts")
        b.clicked.connect(self.draw_bursts)
        row.addWidget(b)
        row.addStretch()
        v.addLayout(row)
        v.addWidget(self.p_burst, 1)
        return w

    def _pca_tab(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        row = W.QHBoxLayout()
        b = W.QPushButton("PCA of spike cutouts (selected channel)")
        b.clicked.connect(self.draw_pca)
        row.addWidget(b)
        row.addStretch()
        v.addLayout(row)
        v.addWidget(self.p_pca, 1)
        return w

    def _cardiac_tab(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        row = W.QHBoxLayout()
        self.c_k, self.c_dead = spin(1, 30, 5, 0.5), spin(20, 2000, 200, 10, 0)
        self.c_fmax, self.c_pitch = spin(50, 2000, 600, 50, 0), spin(10, 2000, 200, 10, 0)
        self.c_pitch.setToolTip("Centre-to-centre electrode spacing (200 um for MEA_12x12_200_30; "
                                "30 um is the electrode diameter)")
        self.c_pol = W.QComboBox()
        self.c_pol.addItems(["neg", "pos"])
        self.c_pol.setToolTip("Polarity of the initial sharp peak (the start of the FPD)")
        self.c_btn = W.QPushButton("Analyse cardiac (FPD + propagation)")
        self.c_btn.clicked.connect(self.run_cardiac)
        for t, x in [("Sharp-peak polarity", self.c_pol), ("Threshold (x SD)", self.c_k),
                     ("Min beat gap (ms)", self.c_dead), ("Max FPD (ms)", self.c_fmax),
                     ("Pitch (um)", self.c_pitch)]:
            row.addWidget(W.QLabel(t))
            row.addWidget(x)
        row.addWidget(self.c_btn)
        row.addStretch()
        v.addLayout(row)

        row2 = W.QHBoxLayout()
        self.c_plot = W.QComboBox()
        self.c_plot.addItems(["FPD detail", "Overview"])
        self.c_end = W.QComboBox()
        self.c_end.addItems(["T-wave peak", "Return to baseline"])
        self.c_fc = W.QCheckBox("Fridericia-corrected (FPDc)")
        self.c_endfrac = spin(1, 50, 10, 1, 0)
        self.c_endfrac.setToolTip("The T-wave counts as back to baseline when it has decayed to this "
                                  "percentage of its peak height (applies on the next analysis)")
        self.c_beat = spin(1, 100000, 1, 1, 0)
        self.c_mapmode = W.QComboBox()
        self.c_mapmode.addItems(["Selected beat", "Median over all beats"])
        self.c_mapmode.setToolTip("What the FPD map shows: the beat chosen with 'Example beat #', or the "
                                  "median over all beats")
        self.c_play = W.QPushButton("Play beats")
        self.c_play.setCheckable(True)
        self.c_timer = QtCore.QTimer(self)
        self.c_timer.setInterval(250)
        self.c_timer.timeout.connect(self._cardiac_step)
        self.c_play.toggled.connect(lambda on: self.c_timer.start() if on else self.c_timer.stop())
        self.c_start = W.QComboBox()
        self.c_start.addItems(["Main sharp peak", "Opposite-sign peak just before it",
                               "Start of that rise (leaves baseline)"])
        self.c_start.setToolTip("Where the FPD is measured from. 2: the peak of opposite sign immediately "
                                "before the main deflection (e.g. the positive bump before a negative "
                                "spike). 3: the point a few ms earlier where that bump rises from the "
                                "baseline. Applies on the next analysis.")
        self.c_lead = spin(0.5, 50, 5, 0.5, 1)
        self.c_lead.setToolTip("Option 3: the rise from baseline is searched up to this many ms before the "
                               "opposite-sign peak (1-5 ms is typical). If the bump rises more slowly, the "
                               "start is placed at this limit. Applies on the next analysis.")
        self.c_pre = spin(2, 200, 25, 5, 0)
        self.c_pre.setToolTip("How far before the main peak the opposite-sign peak is searched (applies "
                              "on the next analysis)")
        for t, x in [("Plot", self.c_plot), ("FPD ends at", self.c_end)]:
            row2.addWidget(W.QLabel(t))
            row2.addWidget(x)
        row2.addWidget(self.c_fc)
        for t, x in [("FPD starts at", self.c_start), ("Pre-peak window (ms)", self.c_pre),
                     ("Rise: max lead (ms)", self.c_lead),
                     ("Baseline level (% of T peak)", self.c_endfrac), ("Map shows", self.c_mapmode),
                     ("Beat #", self.c_beat)]:
            row2.addWidget(W.QLabel(t))
            row2.addWidget(x)
        row2.addWidget(self.c_play)
        row2.addStretch()
        v.addLayout(row2)
        for x in (self.c_plot, self.c_end, self.c_mapmode):
            x.currentIndexChanged.connect(self.draw_cardiac)
        self.c_fc.toggled.connect(self.draw_cardiac)
        self.c_beat.valueChanged.connect(self.draw_cardiac)

        self.c_summary = W.QLabel("")
        self.c_summary.setWordWrap(True)
        v.addWidget(self.c_summary)
        v.addWidget(self.p_card, 1)
        return w

    def _act_tab(self):
        w = W.QWidget()
        v = W.QVBoxLayout(w)
        self.a_play = QtCore.QTimer(self)
        self.a_play.setInterval(200)
        self.a_play.timeout.connect(self._act_step)

        r1 = W.QHBoxLayout()
        self.a_method = W.QComboBox()
        self.a_method.addItems(["wavelet", "hybrid", "threshold"])
        self.a_pol = W.QComboBox()
        self.a_pol.addItems(["neg", "pos", "both"])
        self.a_khi, self.a_klo = spin(2, 30, 5, 0.5), spin(1, 30, 3, 0.5)
        self.a_w0, self.a_w1 = spin(0.2, 20, 1.0, 0.5), spin(0.5, 40, 6.0, 0.5)
        self.a_dead = spin(1, 2000, 200, 10, 0)
        self.a_maxamp = spin(0, 100000, 0, 100, 0)
        self.a_det_btn = W.QPushButton("1. Detect events")
        self.a_det_btn.clicked.connect(self.run_act_detection)
        for t, x in [("Method", self.a_method), ("Polarity", self.a_pol), ("k high", self.a_khi),
                     ("k low (hybrid)", self.a_klo), ("Width min (ms)", self.a_w0), ("max", self.a_w1),
                     ("Dead time (ms)", self.a_dead), ("Reject |amp| > uV", self.a_maxamp)]:
            r1.addWidget(W.QLabel(t))
            r1.addWidget(x)
        r1.addWidget(self.a_det_btn)
        r1.addStretch()
        v.addLayout(r1)

        r2 = W.QHBoxLayout()
        self.a_link, self.a_minel = spin(1, 500, 40, 5, 0), spin(2, 120, 9, 1, 0)
        self.a_span = spin(-1, 5000, -1, 50, 0)
        self.a_key = W.QComboBox()
        self.a_key.addItems(["slope", "min"])
        self.a_pitch = spin(5, 2000, 200, 10, 0)
        self.a_pitch.setToolTip("Centre-to-centre electrode spacing in um (200 for MEA_12x12_200_30). "
                                "The 30 um in the MEA name is the electrode diameter, not the spacing. "
                                "Conduction velocity scales directly with this number.")
        self.a_pitch.valueChanged.connect(self._act_pitch_changed)
        self.a_build_btn = W.QPushButton("2. Build waves")
        self.a_build_btn.clicked.connect(self.build_act_waves)
        for t, x in [("Link (ms)", self.a_link), ("Min electrodes", self.a_minel),
                     ("Max span ms (-1 auto, 0 off)", self.a_span), ("Activation time", self.a_key),
                     ("Electrode pitch (um)", self.a_pitch)]:
            r2.addWidget(W.QLabel(t))
            r2.addWidget(x)
        r2.addWidget(self.a_build_btn)
        r2.addStretch()
        v.addLayout(r2)

        r3 = W.QHBoxLayout()
        self.a_map = W.QComboBox()
        self.a_map.addItems(["Activation latency", "Conduction velocity"])
        self.a_mode = W.QComboBox()
        self.a_mode.addItems(["Full beat (all electrodes)", "Single wave", "Time window", "Median of waves"])
        self.a_idx = spin(1, 1, 1, 1, 0)
        self.a_t0, self.a_win = spin(0, 1e5, 0, 0.05, 3), spin(5, 5000, 260, 20, 0)
        self.a_iso = spin(0, 500, 10, 5, 0)
        self.a_interp = W.QCheckBox("Interpolate")
        self.a_interp.setChecked(True)
        self.a_arrows = W.QCheckBox("Velocity arrows")
        self.a_arrows.setChecked(True)
        self.a_play_btn = W.QPushButton("Play")
        self.a_play_btn.setCheckable(True)
        self.a_play_btn.toggled.connect(lambda on: self.a_play.start() if on else self.a_play.stop())
        for t, x in [("Map", self.a_map), ("View", self.a_mode), ("Beat / wave #", self.a_idx), ("Window start (s)", self.a_t0),
                     ("Window (ms)", self.a_win), ("Isochrone step (ms, 0 off)", self.a_iso)]:
            r3.addWidget(W.QLabel(t))
            r3.addWidget(x)
        r3.addWidget(self.a_interp)
        r3.addWidget(self.a_arrows)
        r3.addWidget(self.a_play_btn)
        r3.addStretch()
        v.addLayout(r3)
        self.a_mode.currentIndexChanged.connect(self._act_mode_changed)
        self.a_interp.toggled.connect(self.draw_act)
        self.a_map.currentIndexChanged.connect(self.draw_act)
        self.a_arrows.toggled.connect(self.draw_act)
        for x in (self.a_idx, self.a_t0, self.a_win, self.a_iso):
            x.valueChanged.connect(self.draw_act)

        self.a_info = W.QLabel("")
        self.a_info.setWordWrap(True)
        v.addWidget(self.a_info)
        v.addWidget(self.p_act, 1)
        return w

    # ---- actions --------------------------------------------------------
    def open_file(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Open Cardio2D recording", "", "Cardio2D (*.c2d)")
        if path:
            self.load(path)

    def load(self, path):
        self.s = Session(path)
        self.info.setText("%s\n%d channels, %.0f kHz, %.1f s" % (
            path.replace("\\", "/").split("/")[-1], len(self.s.labels), self.s.fs / 1e3, self.s.duration))
        self.ch_box.blockSignals(True)
        self.ch_box.clear()
        self.ch_box.addItems(sorted(self.s.labels, key=layout.label_to_rc))
        self.ch_box.blockSignals(False)
        self.channel = self.ch_box.currentText()
        self.a_pitch.blockSignals(True)
        self.a_pitch.setValue(self.s.pitch_um)
        self.a_pitch.blockSignals(False)
        self.c_pitch.setValue(self.s.pitch_um)
        self.apply_preset(self.preset.currentText())
        self.draw_trace()

    def apply_preset(self, name):
        p = PRESETS[name]
        self.filt.setCurrentText(p["filt"])
        self.low.setValue(p["low"])
        self.high.setValue(p["high"])
        self.k.setValue(p["k"])
        self.pol.setCurrentText(p["polarity"])
        self.dead.setValue(p["dead_time"] * 1e3)

    def _read_params(self):
        p = self.s.params
        p.filt, p.low, p.high = self.filt.currentText(), self.low.value(), self.high.value()
        p.order, p.k, p.polarity = int(self.order.value()), self.k.value(), self.pol.currentText()
        p.dead_time, p.max_amp = self.dead.value() / 1e3, self.maxamp.value()
        p.t0, p.t1 = self.t0.value(), self.t1.value()
        if p.t1 and p.t1 <= p.t0:
            raise ValueError("End must be after Start")

    def run_detection(self):
        if not self.s:
            return
        try:
            self._read_params()
        except ValueError as e:
            self.status.showMessage(str(e))
            return
        self.run_btn.setEnabled(False)
        self.worker = Worker(self.s.detect_all)
        self.worker.progress.connect(lambda i, n: (self.bar.setMaximum(n), self.bar.setValue(i)))
        self.worker.failed.connect(lambda m: self.status.showMessage("Detection failed: " + m))
        self.worker.finished.connect(self._detected)
        self.worker.start()

    def _detected(self):
        self.run_btn.setEnabled(True)
        if self.s.spike_times is None or len(self.s.spike_times) != len(self.s.labels):
            return
        n = sum(len(t) for t in self.s.spike_times)
        self.status.showMessage("Detected %d spikes on %d channels" % (n, len(self.s.labels)))
        self.tabs.setCurrentIndex(1)
        self.refresh()

    def run_act_detection(self):
        if not self.s:
            return
        dp = detect.DetectParams(
            method=self.a_method.currentText(), polarity=self.a_pol.currentText(),
            k_hi=self.a_khi.value(), k_lo=self.a_klo.value(),
            wid_ms=(self.a_w0.value(), self.a_w1.value()), dead_time=self.a_dead.value() / 1e3,
            max_amp=self.a_maxamp.value())
        self.a_det_btn.setEnabled(False)
        self.status.showMessage("Detecting events ...")
        self.worker = Worker(lambda prog: self.s.detect_events(dp, prog))
        self.worker.progress.connect(lambda i, n: (self.bar.setMaximum(n), self.bar.setValue(i)))
        self.worker.failed.connect(lambda m: self.status.showMessage("Detection failed: " + m))
        self.worker.finished.connect(self._act_detected)
        self.worker.start()

    def _act_detected(self):
        self.a_det_btn.setEnabled(True)
        if self.s.events is None:
            return
        last = max((e.t[-1] for e in self.s.events if len(e)), default=1.0)
        self.a_t0.setRange(0, last)
        self.build_act_waves()

    def build_act_waves(self):
        if not self.s or self.s.events is None:
            self.status.showMessage("Run '1. Detect events' first")
            return
        mp = actmap.MapParams(link_ms=self.a_link.value(), min_electrodes=int(self.a_minel.value()),
                              time_key=self.a_key.currentText(), max_span_ms=self.a_span.value(),
                              pitch_um=self.s.pitch_um)
        self.s._vel_cache = {}
        self.s.build_waves(mp)
        n = len(self.s.waves)
        period = actmap.estimate_period(self.s.events)
        self.s.beats = actmap.beat_starts(self.s.waves, period)
        self.a_win.blockSignals(True)
        self.a_win.setValue(round(1e3 * period))        # a window of one beat period = one map per beat
        self.a_win.blockSignals(False)
        self._act_set_range()
        ne = sum(len(e) for e in self.s.events)
        if n:
            cv = np.array([w.cv_mm_s for w in self.s.waves])
            good = np.array([w.cv_r2 >= 0.7 for w in self.s.waves])
            self.a_info.setText(
                "%d events | %d waves | median %d electrodes, span %.0f ms | planar fits (R2>=0.7): %.0f%%, "
                "median CV %s" % (ne, n, np.median([w.n for w in self.s.waves]),
                                  np.median([w.span_ms for w in self.s.waves]), 100 * good.mean(),
                                  "%.1f mm/s" % np.nanmedian(cv[good]) if good.any() else "n/a"))
        else:
            self.a_info.setText("%d events, no waves with >= %d electrodes - raise Link or lower Min electrodes"
                                % (ne, self.a_minel.value()))
        self.status.showMessage("Built %d waves in %d beats" % (n, len(self.s.beats)))
        self.draw_act()

    def _act_pitch_changed(self, *_):
        if not self.s:
            return
        self.s.pitch_um = self.a_pitch.value()
        self.s._vel_cache = {}
        if self.s.events is not None:
            self.build_act_waves()

    def _median_velocity(self):
        """Velocity map over all beats, cached until the beats / pitch / window change."""
        s = self.s
        key = (round(s.pitch_um, 2), round(self.a_win.value()), self.a_key.currentText(), len(s.beats or []))
        cache = getattr(s, "_vel_cache", None)
        if cache is None:
            cache = s._vel_cache = {}
        if key not in cache:
            cache[key] = actmap.median_velocity(s.events, s.labels, s.beats or [], self.a_win.value() / 1e3,
                                                self.a_key.currentText(), s.pitch_um)
        return cache[key]

    def _act_set_range(self):
        beats = getattr(self.s, "beats", None) or []
        n = len(beats) if self.a_mode.currentText().startswith("Full") else len(self.s.waves or [])
        self.a_idx.blockSignals(True)
        self.a_idx.setRange(1, max(1, n))
        self.a_idx.blockSignals(False)

    def _act_mode_changed(self, *_):
        if self.s and self.s.events is not None:
            self._act_set_range()
        self.draw_act()

    def _act_step(self):
        if self.a_mode.currentText() in ("Single wave", "Full beat (all electrodes)"):
            i = int(self.a_idx.value()) + 1
            self.a_idx.setValue(1 if i > self.a_idx.maximum() else i)
        else:
            self.a_t0.setValue(self.a_t0.value() + self.a_win.value() / 2e3)

    def _act_current(self):
        """(latency vector ms, title, wave or None, (t_start, t_end) or None) for the selected view."""
        s, mode = self.s, self.a_mode.currentText()
        key, w = self.a_key.currentText(), self.a_win.value() / 1e3
        if mode == "Time window":
            t0 = self.a_t0.value()
            lat = actmap.window_map(s.events, s.labels, t0, w, key)
            n = int(np.sum(~np.isnan(lat)))
            return lat, "first activation in %.3f - %.3f s (%d electrodes)" % (t0, t0 + w, n), None, (t0, t0 + w)
        if mode.startswith("Full"):
            beats = getattr(s, "beats", None)
            if not beats:
                return None, "No beats - adjust Link / Min electrodes", None, None
            i = min(int(self.a_idx.value()), len(beats)) - 1
            t0 = beats[i]
            lat = actmap.window_map(s.events, s.labels, t0, w, key)
            n = int(np.sum(~np.isnan(lat)))
            return lat, "beat %d/%d  t=%.3f s  %d/%d electrodes  span %.0f ms" % (
                i + 1, len(beats), t0, n, len(s.labels), np.nanmax(lat) if n else 0), None, (t0, t0 + w)
        if not s.waves:
            return None, "No waves - adjust Link / Min electrodes", None, None
        if mode == "Median of waves":
            med, part = actmap.median_map(s.waves)
            return med, "median latency over %d waves" % len(s.waves), None, None
        i = min(int(self.a_idx.value()), len(s.waves)) - 1
        wv = s.waves[i]
        return wv.lat_ms, "wave %d/%d  t=%.3f s  %d electrodes  span %.0f ms%s" % (
            i + 1, len(s.waves), wv.t0, wv.n, wv.span_ms,
            "  CV %.1f mm/s" % wv.cv_mm_s if wv.cv_r2 >= 0.7 else ""), wv, None

    def draw_act(self, *_):
        if not self.s or self.s.events is None:
            return
        vel = self.a_map.currentText() == "Conduction velocity"
        fig = self.p_act.clear()
        if vel and self.a_mode.currentText() == "Median of waves":
            res = self._median_velocity() if getattr(self.s, "beats", None) else None
            if res is None:
                fig.text(0.5, 0.5, "No beats - adjust Link / Min electrodes", ha="center")
                self.p_act.draw()
                return
            speed, ang, frac, nb = res
            wave = span = None
            title = "median conduction velocity over %d beats" % nb
            lat = speed
        else:
            lat, title, wave, span = self._act_current()
            if lat is None or np.isnan(lat).all():
                fig.text(0.5, 0.5, title if lat is None else "no activations in this window", ha="center")
                self.p_act.draw()
                return
            if vel:
                speed, ang = actmap.velocity_arrays(lat, self.s.labels, self.s.pitch_um)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.4])
        ax = fig.add_subplot(gs[0, 0])
        if vel:
            good = np.isfinite(speed)
            if good.any():
                title += "\nmedian %.1f mm/s (IQR %.1f-%.1f), %d electrodes" % (
                    np.median(speed[good]), *np.percentile(speed[good], [25, 75]), good.sum())
            m = actmap.draw_velocity(ax, self.s.labels, speed, ang, self.s.pitch_um,
                                     self.a_interp.isChecked(), title=title, arrows=self.a_arrows.isChecked())
            fig.colorbar(m, ax=ax, label="conduction velocity (mm/s)", fraction=0.046)
        else:
            m = actmap.draw_map(ax, self.s.labels, lat, self.s.pitch_um, self.a_interp.isChecked(),
                                self.a_iso.value(), self.a_arrows.isChecked(), title=title)
            fig.colorbar(m, ax=ax, label="activation latency (ms)", fraction=0.046)
        # context: every event in time, electrodes ordered by position; current wave in red
        ax2 = fig.add_subplot(gs[0, 1])
        order = sorted(range(len(self.s.labels)), key=lambda i: layout.label_to_rc(self.s.labels[i]))
        key = self.a_key.currentText()
        for row, i in enumerate(order):
            e = self.s.events[i]
            if len(e):
                t = np.where(np.isnan(e.t_slope), e.t, e.t_slope) if key == "slope" else e.t
                ax2.plot(t, np.full(len(t), row), ",", color="0.5")
        if wave is not None:
            for row, i in enumerate(order):
                if not np.isnan(wave.lat_ms[i]):
                    ax2.plot(wave.t0 + wave.lat_ms[i] * 1e-3, row, ".", color="r", ms=3)
            ax2.set_xlim(wave.t0 - 0.3, wave.t0 + 0.6)
        elif span is not None:
            ax2.axvspan(span[0], span[1], color="orange", alpha=.35)
            ax2.set_xlim(span[0] - 0.3, span[1] + 0.3)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("electrode (sorted by position)")
        ax2.set_title("events in time", fontsize=9)
        self.p_act.draw()

    def export_act(self):
        s = self.s
        if not s or s.events is None:
            self.status.showMessage("Nothing to export: detect events first")
            return
        path, _ = W.QFileDialog.getSaveFileName(self, "Export activation maps", "activation.csv",
                                                "CSV (*.csv);;PNG image (*.png)")
        if not path:
            return
        if path.lower().endswith(".png"):
            self.p_act.fig.savefig(path, dpi=200)
            self.status.showMessage("Saved " + path)
            return
        base = path[:-4] if path.lower().endswith(".csv") else path
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["wave", "t0_s", "n_electrodes", "span_ms", "cv_mm_s", "cv_angle_deg", "plane_r2"]
                       + ["lat_ms_" + l for l in s.labels])
            for k, wv in enumerate(s.waves or []):
                w.writerow([k + 1, "%.4f" % wv.t0, wv.n, "%.1f" % wv.span_ms, wv.cv_mm_s, wv.cv_angle,
                            wv.cv_r2] + ["" if np.isnan(x) else "%.2f" % x for x in wv.lat_ms])
        with open(base + "_events.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["channel", "t_min_s", "t_slope_s", "amp_uV", "score", "strong"])
            for l, e in zip(s.labels, s.events):
                for i in range(len(e)):
                    w.writerow([l, "%.5f" % e.t[i], "%.5f" % e.t_slope[i], "%.1f" % e.amp[i],
                                "%.2f" % e.z[i], int(e.strong[i])])
        res = self._median_velocity() if getattr(s, "beats", None) else None
        if res is not None:
            speed, ang, frac, nb = res
            with open(base + "_velocity.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["channel", "row", "col", "median_speed_mm_s", "direction_deg", "fraction_of_beats",
                            "pitch_um", "n_beats"])
                for i, l in enumerate(s.labels):
                    rr, cc = layout.label_to_rc(l)
                    w.writerow([l, rr, cc, speed[i], ang[i], frac[i], s.pitch_um, nb])
        self.status.showMessage("Saved %s, %s_events.csv and velocity table" % (path, base))

    def run_cardiac(self):
        if not self.s:
            return
        try:
            self._read_params()
        except ValueError as e:
            self.status.showMessage(str(e))
            return
        cp = cardiac.CardiacParams(k=self.c_k.value(), polarity=self.c_pol.currentText(),
                                   dead_time=self.c_dead.value() / 1e3, fpd_max=self.c_fmax.value() / 1e3,
                                   pitch_um=self.c_pitch.value(), end_frac=self.c_endfrac.value() / 100,
                                   start=("extremum", "pre_peak", "pre_onset")[self.c_start.currentIndex()],
                                   onset_lead=self.c_lead.value() / 1e3,
                                   pre_win=self.c_pre.value() / 1e3)
        self.c_btn.setEnabled(False)
        self.worker = Worker(lambda prog: self.s.analyse_cardiac(cp, prog))
        self.worker.progress.connect(lambda i, n: (self.bar.setMaximum(n), self.bar.setValue(i)))
        self.worker.failed.connect(lambda m: self.status.showMessage("Cardiac analysis failed: " + m))
        self.worker.finished.connect(self._cardiac_done)
        self.worker.start()

    def _cardiac_done(self):
        self.c_btn.setEnabled(True)
        if self.s.cardiac is not None:
            self.c_beat.blockSignals(True)
            self.c_beat.setRange(1, self.s.cardiac.act.shape[1])
            self.c_beat.blockSignals(False)
            self.draw_cardiac()

    def set_channel(self, label):
        if label:
            self.channel = label
            self.draw_trace()

    def _grid_click(self, ev):
        """Click an electrode in the small layout map to select it."""
        if self.s and ev.inaxes is not None and getattr(ev.inaxes, "_is_grid", False):
            c, r = int(round(ev.xdata)), int(round(ev.ydata))
            for l in self.s.labels:
                if layout.label_to_rc(l) == (r, c):
                    self.ch_box.setCurrentText(l)
                    return

    def refresh(self, *_):
        if not self.s:
            return
        i = self.tabs.currentIndex()
        if i == 1:
            self.draw_raster()
        elif i == 3 and self.s.spike_times:
            self.draw_bursts()

    def _need_spikes(self, plot):
        if self.s and self.s.spike_times is not None:
            return True
        fig = plot.clear()
        fig.text(0.5, 0.5, "Run 'Detect spikes' first", ha="center")
        plot.draw()
        return False

    # ---- plots ----------------------------------------------------------
    def draw_trace(self):
        if not self.s or not self.channel:
            return
        try:
            self._read_params()
        except ValueError:
            pass
        s, p = self.s, self.s.params
        a = self.view_t0.value()
        b = min(a + self.view_len.value(), s.duration)
        raw = s.file.channel(self.channel, int(a * s.fs), int(b * s.fs))
        x = s.trace(self.channel, a, b)
        t = a + np.arange(len(x)) / s.fs
        fig = self.p_trace.clear()
        gs = fig.add_gridspec(2, 3, width_ratios=[3, 3, 1.3])
        a1 = fig.add_subplot(gs[0, :2])
        a1.plot(t, raw, lw=.5, color="0.4")
        a1.set_ylabel("raw (uV)")
        a1.set_title(self.channel)
        a2 = fig.add_subplot(gs[1, :2], sharex=a1)
        a2.plot(t, x, lw=.5)
        thr = p.k * spikes.noise_sd(x)
        sgn = {"neg": [-1], "pos": [1], "both": [-1, 1]}[p.polarity]
        for sg in sgn:
            a2.axhline(sg * thr, color="r", lw=.8, ls="--")
        idx = spikes.detect(x, s.fs, p.k, p.polarity, p.dead_time, p.max_amp or None)
        a2.plot(t[idx], x[idx], "rv", ms=4)
        a2.set_ylabel("filtered (uV)")
        a2.set_xlabel("time (s)")
        if self.show_psd.isChecked():
            ax = fig.add_subplot(gs[0, 2])
            f_, pxx = dsp.psd(raw, s.fs)
            ax.loglog(f_[1:], pxx[1:])
            ax.set_xlabel("Hz")
            ax.set_title("PSD")
        ax = fig.add_subplot(gs[1, 2])
        ax._is_grid = True
        rc = [layout.label_to_rc(l) for l in s.labels]
        ax.scatter([c for _, c in rc], [r for r, _ in rc], s=8, color="0.75")
        r0, c0 = layout.label_to_rc(self.channel)
        ax.scatter([c0], [r0], s=30, color="r")
        ax.set_xlim(-.7, 11.7)
        ax.set_ylim(11.7, -.7)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("click to pick", fontsize=8)
        self.p_trace.draw()

    def draw_raster(self):
        if not self._need_spikes(self.p_raster):
            return
        s = self.s
        order = sorted(range(len(s.labels)), key=lambda i: layout.label_to_rc(s.labels[i]))
        fig = self.p_raster.clear()
        gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1])
        ax = fig.add_subplot(gs[0, 0])
        ax.eventplot([s.spike_times[i] for i in order], linelengths=.8, linewidths=.5, color="k")
        ax.set_yticks(range(0, len(order), 10))
        ax.set_yticklabels([s.labels[order[i]] for i in range(0, len(order), 10)], fontsize=7)
        ax.set_xlabel("time (s)")
        ax.set_xlim(*s.window)
        ax.set_title("Raster")
        m = s.mfr()
        ax2 = fig.add_subplot(gs[0, 1])
        im = ax2.imshow(layout.grid(s.labels, m), cmap="viridis", vmin=0)
        fig.colorbar(im, ax=ax2, label="MFR (spikes/s)")
        ax2.set_xticks(range(12))
        ax2.set_xticklabels(layout.COLS, fontsize=7)
        ax2.set_yticks(range(12))
        ax2.set_yticklabels(range(1, 13), fontsize=7)
        ax2.set_title("Mean firing rate")
        self.p_raster.draw()

    def draw_conn(self):
        if not self._need_spikes(self.p_conn):
            return
        s = self.s
        order = sorted(range(len(s.labels)), key=lambda i: s.labels[i])
        tr = [s.spike_times[i] for i in order]
        labs = [s.labels[i] for i in order]
        d = self.delta.value() / 1e3
        self.status.showMessage("Computing connectivity ...")
        QtCore.QCoreApplication.processEvents()
        if self.conn_mode.currentIndex() == 0:
            m, title = trains.spikecount_connectivity(tr, d, s.win_dur), "spike count / s in (t, t+window]"
        else:
            bs = trains.bin_trains([t - s.window[0] for t in tr], s.win_dur, max(d, 1e-3))
            m, title = trains.crosscorr_matrix(bs), "max cross-correlation (lags <= 0, 10 bins)"
        fig = self.p_conn.clear()
        ax = fig.add_subplot(111)
        im = ax.imshow(m, cmap="magma")
        fig.colorbar(im, ax=ax, label=title)
        ax.set_xlabel("target channel")
        ax.set_ylabel("source channel")
        k = max(1, len(labs) // 30)
        ax.set_xticks(range(0, len(labs), k))
        ax.set_xticklabels(labs[::k], rotation=90, fontsize=6)
        ax.set_yticks(range(0, len(labs), k))
        ax.set_yticklabels(labs[::k], fontsize=6)
        self.p_conn.draw()
        self.status.showMessage("Done")

    def draw_bursts(self):
        if not self._need_spikes(self.p_burst):
            return
        s = self.s
        self.bursts = [trains.detect_bursts(t, self.b_isi.value() / 1e3, int(self.b_n.value()))
                       for t in s.spike_times]
        self.nbursts = trains.detect_network_bursts(
            [t - s.window[0] for t in s.spike_times], s.win_dur, self.nb_bin.value() / 1e3,
            min_channels=int(self.nb_ch.value()), rel_thr=self.nb_thr.value())
        fig = self.p_burst.clear()
        ax = fig.add_subplot(211)
        order = sorted(range(len(s.labels)), key=lambda i: layout.label_to_rc(s.labels[i]))
        for row, i in enumerate(order):
            for a, b, _ in self.bursts[i]:
                ax.plot([a, b], [row, row], "r-", lw=2)
        ax.set_xlim(*s.window)
        ax.set_ylabel("channel")
        nbur = sum(len(b) for b in self.bursts)
        ax.set_title("Bursts: %d total on %d channels" % (nbur, sum(1 for b in self.bursts if b)))
        ax2 = fig.add_subplot(212, sharex=ax)
        bs = self.nb_bin.value() / 1e3
        pooled = np.concatenate(s.spike_times) if s.spike_times else np.array([])
        edges = np.arange(s.window[0], s.window[1] + bs, bs)
        ax2.hist(pooled, bins=edges, color="0.3")
        for a, b, *_ in self.nbursts:
            ax2.axvspan(s.window[0] + a, s.window[0] + b, color="orange", alpha=.4)
        ax2.set_xlabel("time (s)")
        ax2.set_ylabel("spikes / bin")
        ax2.set_title("Network bursts: %d" % len(self.nbursts))
        self.p_burst.draw()

    def draw_pca(self):
        if not self._need_spikes(self.p_pca) or not self.channel:
            return
        s = self.s
        x = s.trace(self.channel, *s.window)
        t = s.spike_times[s.labels.index(self.channel)] - s.window[0]
        cut, _ = spikes.cutouts(x, (t * s.fs).astype(int), s.fs)
        fig = self.p_pca.clear()
        if len(cut) < 5:
            fig.text(0.5, 0.5, "Fewer than 5 spikes on %s" % self.channel, ha="center")
            self.p_pca.draw()
            return
        sc, _, expl = spikes.pca(cut, 3)
        tt = (np.arange(cut.shape[1]) - 1e-3 * s.fs) / s.fs * 1e3
        a1 = fig.add_subplot(121)
        a1.plot(tt, cut.T, color="0.6", lw=.4)
        a1.plot(tt, cut.mean(0), "r", lw=1.5)
        a1.set_xlabel("ms")
        a1.set_ylabel("uV")
        a1.set_title("%s: %d cutouts" % (self.channel, len(cut)))
        a2 = fig.add_subplot(122)
        a2.scatter(sc[:, 0], sc[:, 1], s=6)
        a2.set_xlabel("PC1 (%.0f%%)" % expl[0])
        a2.set_ylabel("PC2 (%.0f%%)" % expl[1])
        self.p_pca.draw()

    def _cardiac_step(self):
        n = int(self.c_beat.maximum())
        i = int(self.c_beat.value()) + 1
        self.c_beat.setValue(1 if i > n else i)

    def _fpd_matrix(self, r):
        kind = "end" if self.c_end.currentIndex() == 1 else "peak"
        mat = r.fpdc(kind) if self.c_fc.isChecked() else r.fpd_of(kind)
        name = ("FPDc" if self.c_fc.isChecked() else "FPD") + (
            " (to baseline)" if kind == "end" else " (to T-wave peak)")
        return kind, mat, name

    def _grid_heat(self, fig, ax, r, vals, title, cmap, label, **kw):
        im = ax.imshow(layout.grid(r.labels, vals), cmap=cmap, **kw)
        fig.colorbar(im, ax=ax, label=label, fraction=0.046)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(range(12))
        ax.set_xticklabels(layout.COLS, fontsize=6)
        ax.set_yticks(range(12))
        ax.set_yticklabels(range(1, 13), fontsize=6)

    def draw_cardiac(self, *_):
        r = self.s.cardiac if self.s else None
        fig = self.p_card.clear()
        if r is None:
            fig.text(0.5, 0.5, "Run 'Analyse cardiac' first", ha="center")
            self.p_card.draw()
            return
        kind, mat, name = self._fpd_matrix(r)
        sm, ct = r.summary(), r.channel_table()
        nb = mat.shape[1]
        b_sel = min(int(self.c_beat.value()), nb) - 1
        per_beat = self.c_mapmode.currentIndex() == 0
        with np.errstate(all="ignore"):
            fpd_ch = 1e3 * (mat[:, b_sel] if per_beat else np.nanmedian(mat, axis=1))
            finite = mat[np.isfinite(mat)] * 1e3
        self._fpd_tag = ("beat %d (t=%.2f s)" % (b_sel + 1, r.beat_times[b_sel])) if per_beat else "median"
        # same colour scale for every beat, so changes between beats are visible
        self._fpd_lim = tuple(np.percentile(finite, [2, 98])) if finite.size else (None, None)
        planar = sm["planar_beats_pct"] > 0
        self.c_summary.setText(
            "%d beats | %.0f bpm (IBI %.0f ms, CV %.1f%%) | FPD to T peak %.0f ms (FPDc %.0f) | "
            "FPD to baseline %.0f ms (FPDc %.0f) | plane-wave CV: %s | %d/%d electrodes phase-locked" % (
                sm["n_beats"], sm["rate_bpm"], sm["ibi_ms"], sm["ibi_cv_pct"], sm["fpd_ms"], sm["fpdc_ms"],
                sm["fpd_end_ms"], sm["fpdc_end_ms"],
                "%.1f mm/s @ %.0f deg" % (sm["cv_mm_s"], sm["cv_angle_deg"]) if planar
                else "n/a (curved / re-entrant wave)", int((ct["lock_R"] >= 0.5).sum()), len(r.labels)))
        if self.c_plot.currentText() == "FPD detail":
            self._draw_fpd_detail(fig, r, kind, mat, fpd_ch, name)
        else:
            self._draw_cardiac_overview(fig, r, kind, mat, fpd_ch, name, ct)
        self.p_card.draw()

    def _beat_trace(self, r, i, b):
        """Raw and 1-100 Hz trace of electrode i around beat b, plus its marker times."""
        s = self.s
        ta = r.act[i, b]
        a, z = max(0.0, ta - 0.3), min(s.duration, ta + 0.8)
        raw = s.file.channel(r.labels[i], int(a * s.fs), int(z * s.fs))
        xt = dsp.bandpass(raw, s.fs, r.params.t_low, r.params.t_high)
        t = a + np.arange(len(raw)) / s.fs
        return t, raw, xt

    def _draw_fpd_detail(self, fig, r, kind, mat, fpd_ch, name):
        ch = self.channel
        gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])
        ax = fig.add_subplot(gs[0, 0])
        if ch in r.labels:
            i = r.labels.index(ch)
            ok = np.flatnonzero(~np.isnan(r.fpd[i]))
            if len(ok):
                want = min(int(self.c_beat.value()), r.act.shape[1]) - 1     # same beat as the map
                b = int(ok[np.argmin(np.abs(ok - want))])
                t, raw, xt = self._beat_trace(r, i, b)
                tmain, ta = r.act[i, b], r.start_t[i, b]          # main peak / where the FPD starts
                tp = ta + r.fpd[i, b]
                te = ta + r.fpd_end[i, b] if not np.isnan(r.fpd_end[i, b]) else np.nan
                ax.plot(t, raw, color="0.75", lw=.6, label="raw")
                ax.plot(t, xt, lw=1.1, label="%.0f-%.0f Hz" % (r.params.t_low, r.params.t_high))
                ax.plot(tmain, raw[int(np.argmin(np.abs(t - tmain)))], "rv", ms=8, label="main sharp peak")
                if abs(ta - tmain) > 1e-9:
                    lab = "FPD start (rise from baseline)" if r.params.start == "pre_onset" \
                        else "FPD start (pre-peak)"
                    ax.plot(ta, raw[int(np.argmin(np.abs(t - ta)))], "o", color="m", ms=8, mfc="none",
                            mew=2, label=lab)
                ax.plot(tp, np.interp(tp, t, xt), "g^", ms=8, label="T-wave peak")
                if not np.isnan(te):
                    ax.plot(te, np.interp(te, t, xt), "s", color="orange", ms=7, label="back to baseline")
                bl = r.base[i, b]
                if not np.isnan(bl):
                    ax.axhline(bl, color="k", lw=.6, ls=":")
                y0 = min(np.nanmin(raw), np.nanmin(xt)) * 1.08
                for end, col, lw, lab in ((tp, "g", 2.0 if kind == "peak" else 0.8, "peak"),
                                          (te, "orange", 2.0 if kind == "end" else 0.8, "end")):
                    if not np.isnan(end):
                        y = y0 * (1.0 if lab == "peak" else 0.9)
                        ax.annotate("", xy=(end, y), xytext=(ta, y),
                                    arrowprops=dict(arrowstyle="<->", color=col, lw=lw))
                        ax.text((ta + end) / 2, y, "%.0f ms" % (1e3 * (end - ta)), ha="center",
                                va="bottom", fontsize=8, color=col)
                ax.set_xlim(ta - 0.05, ta + max(0.35, 2.2 * (np.nan_to_num(te - ta) or r.fpd[i, b])))
                ax.legend(fontsize=7, loc="upper right", ncol=2)
                ax.set_title("%s, beat %d: FPD to peak %.0f ms, to baseline %s" % (
                    ch, b + 1, 1e3 * r.fpd[i, b],
                    "%.0f ms" % (1e3 * r.fpd_end[i, b]) if not np.isnan(r.fpd_end[i, b]) else "n/a"),
                    fontsize=9)
                ax.set_xlabel("time (s)")
                ax.set_ylabel("uV")
            else:
                ax.text(0.5, 0.5, "no FPD measured on %s" % ch, ha="center", transform=ax.transAxes)
        self._grid_heat(fig, fig.add_subplot(gs[0, 1]), r, fpd_ch, name + ", " + self._fpd_tag, "viridis", "ms",
                        vmin=self._fpd_lim[0], vmax=self._fpd_lim[1])
        ax = fig.add_subplot(gs[1, 0])
        if ch in r.labels:
            i = r.labels.index(ch)
            corr = self.c_fc.isChecked()
            for kd, col, lab in (("peak", "g", "to T-wave peak"), ("end", "orange", "to baseline")):
                m = r.fpdc(kd) if corr else r.fpd_of(kd)
                ax.plot(r.beat_times, 1e3 * m[i], ".", ms=3, color=col, label=lab)
            ax.set_xlabel("time (s)")
            ax.set_ylabel("FPDc (ms)" if corr else "FPD (ms)")
            ax.set_title("%s over beats" % ch, fontsize=9)
            ax.legend(fontsize=7)
        ax = fig.add_subplot(gs[1, 1])
        corr = self.c_fc.isChecked()
        for kd, col, lab in (("peak", "g", "to T peak"), ("end", "orange", "to baseline")):
            m = (r.fpdc(kd) if corr else r.fpd_of(kd))
            m = m[~np.isnan(m)] * 1e3
            if len(m):
                ax.hist(m, bins=50, alpha=.6, color=col, label="%s (median %.0f)" % (lab, np.median(m)))
        ax.set_xlabel("ms")
        ax.set_title("all electrodes and beats", fontsize=9)
        ax.legend(fontsize=7)

    def _draw_cardiac_overview(self, fig, r, kind, mat, fpd_ch, name, ct):
        gs = fig.add_gridspec(2, 3)
        T = 1e3 * r.period
        ax = fig.add_subplot(gs[0, 0])
        self._grid_heat(fig, ax, r, r.phase_map_ms(), "Activation phase (locked electrodes) + local velocity",
                        "twilight", "ms", vmin=-T / 2, vmax=T / 2)
        lv = cardiac.local_velocity(r)
        if lv:
            pitch = r.params.pitch_um
            ax.quiver([v[1] / pitch for v in lv], [v[2] / pitch for v in lv],
                      [np.cos(np.radians(v[4])) for v in lv], [np.sin(np.radians(v[4])) for v in lv],
                      angles="xy", scale=25, width=.004, color="k")
        self._grid_heat(fig, fig.add_subplot(gs[0, 1]), r, fpd_ch, name + ", " + self._fpd_tag, "viridis", "ms",
                        vmin=self._fpd_lim[0], vmax=self._fpd_lim[1])
        self._grid_heat(fig, fig.add_subplot(gs[0, 2]), r, np.abs(ct["amp_uV"]), "Sharp-peak amplitude",
                        "magma", "uV")
        ax = fig.add_subplot(gs[1, 0])
        ax.plot(r.beat_times[1:], 1e3 * r.ibi, lw=.8)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("IBI (ms)")
        ax.set_title("Beat interval", fontsize=9)
        ax = fig.add_subplot(gs[1, 1])
        m = mat[~np.isnan(mat)] * 1e3
        ax.hist(m, bins=40, color="0.4")
        ax.set_xlabel("ms")
        ax.set_title(name + ", all electrodes and beats", fontsize=9)
        ax = fig.add_subplot(gs[1, 2])
        if self.channel in r.labels:
            i = r.labels.index(self.channel)
            t_a = r.beat_times[min(len(r.beat_times) // 2, len(r.beat_times) - 3)]
            a, b = t_a - .05, t_a + 0.8
            s = self.s
            xt = dsp.bandpass(s.file.channel(self.channel, int(a * s.fs), int(b * s.fs)), s.fs,
                              r.params.t_low, r.params.t_high)
            tt = a + np.arange(len(xt)) / s.fs
            ax.plot(tt, xt, lw=.7)
            msk = (r.act[i] >= a) & (r.act[i] <= b)
            ax.plot(r.act[i][msk], np.interp(r.act[i][msk], tt, xt), "rv", label="sharp peak")
            for arr, mk, col, lab in ((r.fpd, "^", "g", "T peak"), (r.fpd_end, "s", "orange", "baseline")):
                tw = r.start_t[i][msk] + arr[i][msk]
                tw = tw[~np.isnan(tw)]
                ax.plot(tw, np.interp(tw, tt, xt), mk, color=col, label=lab)
            ax.legend(fontsize=7)
            ax.set_title("%s (1-100 Hz)" % self.channel, fontsize=9)
            ax.set_xlabel("time (s)")

    def export_cardiac(self):
        r = self.s.cardiac if self.s else None
        if r is None:
            return False
        path, _ = W.QFileDialog.getSaveFileName(self, "Export cardiac analysis", "cardiac.csv", "CSV (*.csv)")
        if not path:
            return True
        ct = r.channel_table()
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["channel", "row", "col", "n_beats", "phase_ms", "lock_R", "fpd_peak_ms",
                        "fpdc_peak_ms", "fpd_baseline_ms", "fpdc_baseline_ms", "t_amp_uV", "amp_uV"])
            for i, l in enumerate(r.labels):
                rr, cc = layout.label_to_rc(l)
                w.writerow([l, rr, cc, ct["n_beats"][i], ct["phase_ms"][i], ct["lock_R"][i], ct["fpd_ms"][i],
                            ct["fpdc_ms"][i], ct["fpd_end_ms"][i], ct["fpdc_end_ms"][i], ct["t_amp_uV"][i],
                            ct["amp_uV"][i]])
        base = path[:-4] if path.lower().endswith(".csv") else path
        with open(base + "_fpd_per_beat.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["channel", "beat", "t_sharp_peak_s", "t_fpd_start_s", "ibi_s", "fpd_peak_ms", "fpd_baseline_ms",
                        "fpdc_peak_ms", "fpdc_baseline_ms", "t_amp_uV", "amp_uV"])
            fc_p, fc_e = r.fpdc("peak"), r.fpdc("end")
            for i, l in enumerate(r.labels):
                for b in range(r.act.shape[1]):
                    if np.isnan(r.act[i, b]):
                        continue
                    w.writerow([l, b + 1, "%.5f" % r.act[i, b], "%.5f" % r.start_t[i, b],
                                "%.4f" % r.ibi[b - 1] if b else "",
                                "%.1f" % (1e3 * r.fpd[i, b]), "%.1f" % (1e3 * r.fpd_end[i, b]),
                                "%.1f" % (1e3 * fc_p[i, b]), "%.1f" % (1e3 * fc_e[i, b]),
                                "%.1f" % r.t_amp[i, b], "%.1f" % r.amp[i, b]])
        with open(base + "_beats.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["beat", "time_s", "ibi_s", "cv_mm_s", "cv_angle_deg", "plane_r2"])
            for b, t in enumerate(r.beat_times):
                w.writerow([b, "%.4f" % t, "%.4f" % r.ibi[b - 1] if b else "", r.cv[b], r.cv_angle[b],
                            r.cv_r2[b]])
        with open(base + "_summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            for k, v in r.summary().items():
                w.writerow([k, v])
        self.status.showMessage("Saved %s, %s_fpd_per_beat.csv, %s_beats.csv, %s_summary.csv" % (
            path, base, base, base))
        return True

    def export(self):
        if self.tabs.currentIndex() == 6:
            return self.export_act()
        if self.tabs.currentIndex() == 5 and self.export_cardiac():
            return
        if not self.s or self.s.spike_times is None:
            self.status.showMessage("Nothing to export: run detection first")
            return
        path, _ = W.QFileDialog.getSaveFileName(self, "Export spike summary", "spikes.csv", "CSV (*.csv)")
        if not path:
            return
        m = self.s.mfr()
        base = path[:-4] if path.lower().endswith(".csv") else path
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["channel", "row", "col", "n_spikes", "mfr_hz", "threshold_uV"])
            for i, l in enumerate(self.s.labels):
                r, c = layout.label_to_rc(l)
                w.writerow([l, r, c, len(self.s.spike_times[i]), m[i], self.s.thresholds[i]])
        with open(base + "_spiketimes.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["channel", "time_s"])
            for l, t in zip(self.s.labels, self.s.spike_times):
                for x in t:
                    w.writerow([l, "%.6f" % x])
        self.status.showMessage("Saved %s and %s_spiketimes.csv" % (path, base))


def main():
    app = W.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    if len(sys.argv) > 1:
        win.load(sys.argv[1])
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
