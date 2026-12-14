"""Single source of truth for all default parameters."""

# ── Signal processing ─────────────────────────────────────────────────────────
WIN_SEC          = 2.0
STRIDE_SEC       = 1.0
DROP_START_SEC   = 1.0
DROP_END_SEC     = 0.5
LINE_FREQ        = 60.0
BANDPASS         = (0.5, 45.0)
RESAMPLE_HZ      = 250
FB_BANDS         = [(5, 45), (12, 45), (18, 45), (24, 45), (30, 45)]
WEIGHT_EXP       = 1.25
EEG_CHANNEL_IDXS = list(range(8))
# Peak-to-peak artifact threshold, in z units (applied after per-channel
# normalisation). A z-scored window of n samples can never exceed ~sqrt(2n)
# peak-to-peak, so this must be well below that bound to ever trigger.
ARTIFACT_PTP_Z   = 10.0

# ── Calibration overlay ───────────────────────────────────────────────────────
CALIB_WEIGHT           = 0.3
CALIB_SEC_PER_FREQ     = 30
CALIB_BREAK_SEC        = 10

# ── EMG clench-gate ───────────────────────────────────────────────────────────
CLENCH_GATE_SEC = 2.0

# ── LSL stream names ──────────────────────────────────────────────────────────
LSL_EEG_STREAM     = "Unicorn"
LSL_MARKER_STREAM  = "SSVEPMarkers"
LSL_PRED_STREAM    = "SSVEPPredictions"
LSL_EMG_STREAM     = "EMGControl"

# ── GUI ───────────────────────────────────────────────────────────────────────
TARGET_FPS  = 240
CHECKER_PX  = 15
STIM_PX     = 210
SCREEN_W    = 1440
SCREEN_H    = 900

# ── Paths ─────────────────────────────────────────────────────────────────────
DEFAULT_DATA_DIR    = "./data"
DEFAULT_RESULTS_DIR = "./results"
DEFAULT_MODELS_DIR  = "./models"
DEFAULT_SUBJECT     = "default_subject"
