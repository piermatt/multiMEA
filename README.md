# multiMEA

**Version 0.92.** A desktop application for analysing Multi Channel Systems Cardio2D (`.c2d`)
microelectrode-array recordings: spikes and bursts, cardiac field potentials, and activation maps.

Author: **Mattia Pierpaoli**, [mattia.pierpaoli@pg.edu.pl](mailto:mattia.pierpaoli@pg.edu.pl)

![multiMEA, cardiac tab](docs/screenshots/app_window.png)

## What it does

| Tab | Analysis |
|---|---|
| Traces | Raw and filtered signal per electrode, threshold, detected spikes, power spectrum |
| Raster / MFR | Raster plot and mean firing rate on the electrode grid |
| Connectivity | Spike-count connectivity and cross-correlation |
| Bursts | Bursts per electrode and network bursts |
| Spike PCA | Spike cutouts and principal components |
| Cardiac | Beat rate, field potential duration (FPD, Fridericia-corrected FPDc), activation phase |
| Activation maps | One map per beat or propagating wave, isochrones, conduction velocity |
| Info | Credits, quick start and a description of every parameter |

Results can be exported as CSV files, and activation maps as PNG images.

### Activation maps

![Activation latency of one beat](docs/screenshots/activation_map.png)

![Median conduction velocity](docs/screenshots/velocity_map.png)

The images on this page come from a control cardiomyocyte recording.

## Supported data

- Cardio2D `.c2d` recordings. The reader was written by reverse-engineering the file layout and
  has been tried on recordings from an MEA2100-Mini with a 120-electrode `MEA_12x12_200_30` array
  (200 µm electrode pitch, 30 µm electrode diameter), sampled at 10 and 40 kHz.
- HDF5 and other formats are not supported.
- No example recordings are included in this repository.

## Installation

Developed and tested on Windows with Python 3.12. Other systems have not been tried.

```powershell
py -3.12 -m pip install -r requirements.txt
```

```powershell
py -3.12 run_gui.py
```

To build a standalone Windows program, run `build_exe.bat`. The result is in `dist\multiMEA\`;
keep the whole folder together.

## Quick start

1. Open a `.c2d` file.
2. For spikes and bursts, choose a preset in the sidebar and press **Detect spikes**.
3. For field potentials, open **Cardiac** and press **Analyse cardiac**.
4. For maps, open **Activation maps** and press **1. Detect events**.

The **Info** tab explains each parameter.

## Methods

- **Filtering:** zero-phase Butterworth band-pass, high-pass or low-pass.
- **Noise level:** median absolute deviation divided by 0.6745.
- **Event detection:** threshold, multi-scale continuous wavelet transform (bior1.5), or hybrid
  (wavelet plus a check against the electrode's own beat rhythm).
- **FPD:** starts at the main sharp peak, at the opposite-sign peak just before it, or where that
  peak rises from the baseline. Ends at the T-wave peak or at the return to baseline.
  FPDc = FPD / RR^(1/3), with RR in seconds (Fridericia).
- **Activation time:** steepest down-stroke (default) or signal minimum.
- **Conduction velocity:** plane fit to the activation times of each 3 x 3 electrode
  neighbourhood.

## Validation and limitations

- Detectors were compared with Cardio2D's own `.c2r` peaks on one 71 s cardiomyocyte recording,
  with a 5 ms tolerance. All three found about 96% of the Cardio2D peaks, and 62 to 69% of their
  detections matched a Cardio2D peak. The unmatched detections have not been checked by eye.
- FPD values have **not** been validated against Cardio2D's QT values.
- The cardiac and activation-map analyses have been checked on a single recording.
- **Research use only.** Not a medical device. Check detections against the raw traces before
  drawing conclusions.

Benchmark your own recording with:

```powershell
py -3.12 -m meapy.evaluate "recording.c2d" "recording.c2r" 5
```

## Project layout

| File | Contents |
|---|---|
| `run_gui.py` | Starts the application |
| `meapy/gui.py` | PyQt5 interface |
| `meapy/session.py` | Settings, presets, analysis of all channels |
| `meapy/c2d.py`, `meapy/c2r.py` | Readers for recordings and Cardio2D results |
| `meapy/dsp.py` | Filters and power spectrum |
| `meapy/spikes.py`, `meapy/trains.py` | Spike cutouts, PCA, firing rates, connectivity, bursts |
| `meapy/detect.py`, `meapy/evaluate.py` | Event detectors and their benchmark |
| `meapy/cardiac.py` | Beats, FPD, activation phase |
| `meapy/actmap.py` | Wave linking, activation and velocity maps |
| `meapy/layout.py` | Electrode labels and grid positions |

## Credits

### Author

**Mattia Pierpaoli**: project, requirements and scientific direction.
Developed with the assistance of **Claude** (Anthropic).

### Software this project builds on

- **[MEA_toolbox](https://github.com/helgeanl/MEA_toolbox)** by *helgeanl*, with contributor
  *A-make* (MATLAB). The starting point for the structure of multiMEA and for the filtering,
  spike cutout and PCA, firing rate, spike-count connectivity and cross-correlation analyses,
  which are re-implemented here in Python. Burst detection and the cardiac and activation-map
  analyses are not part of MEA_toolbox. That repository had no license file when checked in
  December 2026.
- **[MEA-NAP](https://github.com/SAND-Lab/MEA-NAP)** by the SAND Lab (GPL-3.0). Inspiration for
  the wavelet event detector and the peak alignment checks. Re-implemented here; no code copied.

### Hardware and vendor software

**Multi Channel Systems** MEA2100-Mini and Cardio2D were used to record the data, and Cardio2D's
results served as the detector reference. multiMEA is an independent project, not affiliated with
or endorsed by Multi Channel Systems.

### Scientific references

- Sit TPH, Feord RC, Dunn AWE, Chabros J, Oluigbo D, Smith HH, Burn L, Chang E, Boschi A, Yuan Y,
  Gibbons GM, Khayat-Khoei M, De Angelis F, Hemberg E, Hemberg M, Lancaster MA, Lakatos A,
  Eglen SJ, Paulsen O, Mierau SB. MEA-NAP: A flexible network analysis pipeline for neuronal 2D
  and 3D organoid multielectrode recordings. *Cell Reports Methods* 4(11), 100901 (2024).
  [doi:10.1016/j.crmeth.2024.100901](https://doi.org/10.1016/j.crmeth.2024.100901)
- Nenadic Z, Burdick JW. Spike detection using the continuous wavelet transform.
  *IEEE Trans Biomed Eng* 52(1), 74-87 (2005).
  [doi:10.1109/TBME.2004.839800](https://doi.org/10.1109/TBME.2004.839800).
  Background for the wavelet detector; the paper's Bayesian thresholding step is not used.
- Quiroga RQ, Nadasdy Z, Ben-Shaul Y. Unsupervised spike detection and sorting with wavelets and
  superparamagnetic clustering. *Neural Computation* 16(8), 1661-1687 (2004).
  [doi:10.1162/089976604774201631](https://doi.org/10.1162/089976604774201631).
  Median-based noise estimate for spike thresholds.
- Fridericia LS. Die Systolendauer im Elektrokardiogramm bei normalen Menschen und bei
  Herzkranken. *Acta Medica Scandinavica* 53(1), 469-486 (1920).
  [doi:10.1111/j.0954-6820.1920.tb18266.x](https://doi.org/10.1111/j.0954-6820.1920.tb18266.x).
  Rate correction of FPD.

### Libraries used by the program

| Package | Role | License |
|---|---|---|
| [Python](https://www.python.org) | Language and standard library | PSF License |
| [NumPy](https://numpy.org) | Arrays and numerics | BSD |
| [SciPy](https://scipy.org) | Filters, signal processing, interpolation | BSD |
| [Matplotlib](https://matplotlib.org) | Plots and maps | Matplotlib License (PSF-based) |
| [PyWavelets](https://pywavelets.readthedocs.io) | Wavelets for event detection | MIT and BSD-3-Clause |
| [PyQt5](https://www.riverbankcomputing.com/software/pyqt/) | Desktop interface (Riverbank Computing) | GPL v3 |

### Installed with those libraries

| Package | License |
|---|---|
| Qt 5 (through PyQt5-Qt5) | LGPL v3 |
| PyQt5-sip | BSD-2-Clause |
| Pillow | MIT-CMU |
| ContourPy | BSD-3-Clause |
| cycler | BSD |
| fontTools | MIT |
| kiwisolver | BSD |
| pyparsing | MIT |
| python-dateutil | BSD / Apache 2.0 |
| six | MIT |
| packaging | Apache 2.0 / BSD-2-Clause |

### Tools used to build the Windows program

| Package | License |
|---|---|
| [PyInstaller](https://pyinstaller.org) | GPL v2 or later, with an exception for the programs it builds |
| pyinstaller-hooks-contrib | Apache 2.0 / GPL v2 |
| altgraph | MIT |
| pefile | MIT |
| pywin32-ctypes | BSD-3-Clause |

### Library papers

- Harris CR, Millman KJ, van der Walt SJ, et al. Array programming with NumPy. *Nature* 585,
  357-362 (2020). [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
- Virtanen P, Gommers R, Oliphant TE, et al. SciPy 1.0: fundamental algorithms for scientific
  computing in Python. *Nature Methods* 17, 261-272 (2020).
  [doi:10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
- Hunter JD. Matplotlib: a 2D graphics environment. *Computing in Science & Engineering* 9(3),
  90-95 (2007). [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)
- Lee GR, Gommers R, Waselewski F, et al. PyWavelets: a Python package for wavelet analysis.
  *Journal of Open Source Software* 4(36), 1237 (2019).
  [doi:10.21105/joss.01237](https://doi.org/10.21105/joss.01237)

## Citing

If you use multiMEA in your work, please cite this repository (see `CITATION.cff`) and the
references above for the methods you used.

## License

Copyright (C) 2026 Mattia Pierpaoli.

multiMEA is free software under the **GNU General Public License, version 3**. It comes without
any warranty. See [LICENSE](LICENSE).
