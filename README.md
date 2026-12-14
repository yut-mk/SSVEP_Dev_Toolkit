# SSVEP Toolkit

A lightweight, end-to-end toolkit for Steady-State Visual Evoked Potential (SSVEP) brain-computer interfaces.

**What this is.** SSVEP Toolkit handles the full pipeline: flickering stimulus display, EEG recording, offline FBTRCA model training with leave-one-file-out validation, and live classification with a runtime calibration overlay — all glued together via [Lab Streaming Layer (LSL)](https://github.com/sccn/labstreaminglayer). Unlike `OpenViBE` or `BciPy`, this toolkit is script-first and requires no GUI configuration; unlike `framist/ssvep-next` or `pikipity/SSVEP-Analysis-Toolbox`, it ships a complete live classification loop, not just an analysis library.

## Supported hardware

| Source | How |
|---|---|
| **Unicorn Hybrid Black** | `--device unicorn` (default) — launches the Unicorn LSL bridge subprocess |
| **Any LSL EEG source** | `--device lsl` — assumes an external stream is already running (OpenBCI via BrainFlow, Muse via muse-lsl, Mentalab, g.tec, etc.) |

The EEG stream is selected by name (`--lsl-stream-name`, default: `Unicorn`) or by LSL type `EEG`.

## Quickstart

```bash
pip install -e .

# 1. Train: collect data at 10 Hz
python -m ssvep_toolkit --mode train --subject alice --freq 10.0

# 2. Train at 12 Hz (repeat for each frequency you want to classify)
python -m ssvep_toolkit --mode train --subject alice --freq 12.0

# 3. Evaluate offline (LOFO cross-validation)
python -m ssvep_toolkit --mode test --subject alice

# 4. Live classification
python -m ssvep_toolkit --mode classify --subject alice
```

---

## Mode walkthroughs

### TRAIN mode

```
python -m ssvep_toolkit --mode train [--subject <id>] [--freq <hz>] [--device {unicorn,lsl}]
```

1. A text box prompts for a stimulus frequency (pre-filled by `--freq` if given).
2. Press **SPACE** to start the flickering checkerboard and begin recording.
3. Press **SPACE** again to stop — the session is auto-saved as
   `<data-dir>/<subject>/<subject>_<freq>hz_<timestamp>.xdf`.
4. The prompt reappears; enter the next frequency and repeat.
5. Press **C** at any time (while stimulus is stopped) to run the [calibration overlay](#calibration-overlay).

> TRAIN mode writes XDF files directly — no Lab Recorder needed.

### TEST mode (LOFO offline evaluation)

```
python -m ssvep_toolkit --mode test [--subject <id>] [--frequencies 10,12]
```

Scans `<data-dir>/<subject>/` for XDF files, runs **leave-one-file-out (LOFO)** cross-validation using FBTRCA, and displays:

- Per-frequency pooled accuracy
- Overall mean ± std across folds
- **ITR (Information Transfer Rate)** in bits/min (Wolpaw 2000)

Results are saved as CSV to `<results-dir>/<subject>_<timestamp>_<freqs>.csv`.

### CLASSIFY mode (live)

```
python -m ssvep_toolkit --mode classify [--subject <id>] [--frequencies 10,12,15]
```

1. Auto-selects all frequencies with training data for the subject (or restricted by `--frequencies`).
2. Trains a **fresh FBTRCA model** on all available data and saves it to `<models-dir>/<subject>_<freqs>.pkl`.
3. Launches the live pipeline and the stimulus grid GUI.
4. The **top-predicted stimulus is highlighted** with a bold white box in real time.
5. Predictions stream to `SSVEPPredictions` for downstream apps.
6. Press **C** to trigger the [calibration overlay](#calibration-overlay) at any time.

---

## CLI flag reference

```
--mode {train,test,classify}              Required
--subject <id>                            Default: default_subject
--freq <hz>                               [train] pre-fill frequency prompt
--frequencies <hz1,hz2,...>               [classify/test] restrict frequencies
--test-style {lofo,cued}                  [test] default: lofo
--window-length <seconds>                 Default: 2.0
--stride <seconds>                        Default: 1.0
--clench-gate-sec <seconds>               Default: 2.0 (0 = disable)
--calibration-weight <0.0-1.0>            Default: 0.3
--calibration-sec-per-freq <seconds>      Default: 30
--calibration-break-sec <seconds>         Default: 10
--lsl-stream-name <name>                  Default: Unicorn
--emg-stream-name <name>                  Default: EMGControl
--device {unicorn,lsl}                    Default: unicorn
--emg-device {real,off,synthetic}         Default: real
--data-dir <path>                         Default: ./data
--results-dir <path>                      Default: ./results
--models-dir <path>                       Default: ./models
--channels <indices>                      Default: 0,1,2,3,4,5,6,7
```

---

## LSL stream contracts

This is the most important section for integrators building on top of the toolkit.

| Stream name | Type | Channels | Rate | Format | Description |
|---|---|---|---|---|---|
| `Unicorn` | EEG | 16 | 250 Hz | float32 | Raw EEG from Unicorn headset; channels 0–7 are the 8 EEG electrodes |
| `SSVEPMarkers` | Markers | 1 | irregular | float32 | Event markers (see table below) |
| `SSVEPPredictions` | Predictions | 1 | irregular | float32 | Predicted stimulus frequency in Hz, one value per classification stride |
| `EMGControl` | Markers | 1 | irregular | float32 | EMG state: `-1.0` = left clench, `0.0` = rest, `+1.0` = right clench |

### Marker encoding

| Value | Meaning |
|---|---|
| `<freq>` (e.g. `10.0`) | Per-cycle stimulus phase reversal (onset) |
| `1000 + <freq>` (e.g. `1010.0`) | TEST cue: target frequency for current trial |
| `2000 + <freq>` (e.g. `2010.0`) | Calibration cue: frequency being presented during calibration |
| `252.0` | Experiment start (spacebar) |
| `253.0` | Experiment stop (spacebar) |
| `255.0` | Session complete |
| `280.0` | Calibration overlay started |
| `281.0` | Calibration overlay finished |

**Legacy aliases** (for reading old XDF files only, never written): `100+freq` (test cue), `150+freq` (calib cue).

---

## Calibration overlay

The calibration overlay adapts the base model to your current session without re-training. Press **C** in CLASSIFY (or TRAIN) mode to start it.

**How it works:**
1. The GUI cycles through all active frequencies: 30 s of stimulus per frequency, 10 s break between (configurable via `--calibration-sec-per-freq` and `--calibration-break-sec`).
2. The live pipeline collects EEG windows during each frequency block.
3. On completion, a new FBTRCA model is fitted on the collected windows.
4. Predictions use **softmax-blended scores**: `final = (1−w) · softmax(base) + w · softmax(calib)` where `w = --calibration-weight` (default 0.3).

**When to use it:** After 5–10 minutes in a session, or whenever accuracy drops. Calibration takes `n_freqs × (30 + 10) − 10` seconds total (e.g., ~110 s for 3 frequencies).

**Tuning the weight:** Increase toward 1.0 if session-specific data is plentiful and the base model was trained on a different day or subject.

---

## Data layout on disk

```
data/
└── <subject>/
    ├── alice_10.0hz_20250516_143022.xdf
    ├── alice_10.0hz_20250516_143145.xdf
    └── alice_12.0hz_20250516_143312.xdf

models/
└── alice_10.0_12.0.pkl

results/
└── alice_20250516_144001_10.0_12.0.csv
```

XDF files follow the naming convention `<subject>_<freq>hz_<timestamp>.xdf`.
The LOFO validator picks up any XDF with a parseable frequency in the filename.

---

## EMG integration

The `EMGControl` stream carries three values: `-1.0` (left clench), `0.0` (rest), `+1.0` (right clench). The toolkit uses this in two ways:

1. **L/R indicator widget** — a small two-panel box in the top-right corner of every GUI highlights the active side.
2. **Clench-gating** — in CLASSIFY mode, predictions are suppressed for `--clench-gate-sec` seconds (default: 2.0) after any non-zero EMG event. Set `--clench-gate-sec 0` to disable.

The EMG module (`ssvep_toolkit/emg_live.py`) is a separate subprocess trained on your own EMG recording. See `python -m ssvep_toolkit.emg_live --help`.

---

## How to extend

### Adding a device adapter

Create any process that publishes an LSL `EEG` stream, run it separately, then use `--device lsl --lsl-stream-name <your-stream>`. Or add a new launcher in `ssvep_toolkit/cli.py:_launch_device()`.

### Swapping the classifier

Replace `ssvep_toolkit/core/fbtrca.py` with any classifier implementing `.fit(X, y)`, `.predict(epoch)`, and `.predict_scores(epoch)`. The live pipeline and calibration overlay use only those three methods.

### Building a custom app on SSVEPPredictions

```python
from pylsl import StreamInlet, resolve_byprop

streams = resolve_byprop("name", "SSVEPPredictions", timeout=5)
inlet   = StreamInlet(streams[0])

while True:
    sample, ts = inlet.pull_sample(timeout=0.1)
    if sample:
        predicted_freq = sample[0]   # Hz, e.g. 10.0
        # your application logic here
```

---

## License

`ssvep_toolkit/` (except `devices/unicorn.py`) is released under the **MIT License**.

`ssvep_toolkit/devices/unicorn.py` retains its original **GPL-3.0** license (copyright Robert Oostenveld 2022). Users who do not want GPL obligations can use `--device lsl` with any other LSL EEG source.

See [NOTICES.md](NOTICES.md) for full details.

## Citation

If you use this toolkit in academic work, please cite it using [CITATION.cff](CITATION.cff).
