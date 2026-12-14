"""Marker encoding/decoding for the SSVEP toolkit LSL protocol.

Marker scheme (float32 values sent on SSVEPMarkers):

  252.0              – experiment start (spacebar)
  253.0              – experiment stop  (spacebar)
  255.0              – session complete
  280.0              – calibration start
  281.0              – calibration done
  <freq>             – per-cycle stimulus onset (raw frequency value, e.g. 10.0)
  1000 + <freq>      – TEST mode: cue for target frequency (e.g. 1010.0 for 10 Hz)
  2000 + <freq>      – calibration cue for current frequency (e.g. 2010.0 for 10 Hz)

The 1000/2000-offset scheme replaces the legacy 100+freq / 150+freq scheme
which had a collision risk for SSVEP frequencies above ~50 Hz.

Deprecated aliases (recognised for reading old XDF files, never written):
  100 + freq  →  TEST cue   (legacy)
  150 + freq  →  calib cue  (legacy)
"""

from __future__ import annotations

# ── Control markers ───────────────────────────────────────────────────────────
EXP_START      = 252.0
EXP_STOP       = 253.0
SESSION_END    = 255.0
CALIB_START    = 280.0
CALIB_DONE     = 281.0

# ── Cue offsets ───────────────────────────────────────────────────────────────
TEST_CUE_BASE  = 1000.0
CALIB_CUE_BASE = 2000.0

# ── Legacy offsets (read-only) ────────────────────────────────────────────────
_LEGACY_TEST_BASE  = 100.0
_LEGACY_CALIB_BASE = 150.0


def encode_test_cue(freq: float) -> float:
    """Return the TEST cue marker value for *freq* Hz."""
    return TEST_CUE_BASE + freq


def encode_calib_cue(freq: float) -> float:
    """Return the calibration cue marker value for *freq* Hz."""
    return CALIB_CUE_BASE + freq


def decode_marker(value: float) -> dict:
    """
    Parse a raw marker float into a structured dict.

    Returns
    -------
    dict with keys:
      ``kind``  : str — one of 'exp_start', 'exp_stop', 'session_end',
                  'calib_start', 'calib_done', 'test_cue', 'calib_cue',
                  'stimulus_onset', 'unknown'
      ``freq``  : float or None — frequency for cue/onset markers
      ``legacy``: bool — True if the marker used the old 100/150 scheme
    """
    v = float(value)
    result: dict = {"kind": "unknown", "freq": None, "legacy": False}

    if v == EXP_START:
        result["kind"] = "exp_start"
    elif v == EXP_STOP:
        result["kind"] = "exp_stop"
    elif v == SESSION_END:
        result["kind"] = "session_end"
    elif v == CALIB_START:
        result["kind"] = "calib_start"
    elif v == CALIB_DONE:
        result["kind"] = "calib_done"
    elif TEST_CUE_BASE < v < TEST_CUE_BASE + 500:
        result["kind"] = "test_cue"
        result["freq"] = v - TEST_CUE_BASE
    elif CALIB_CUE_BASE < v < CALIB_CUE_BASE + 500:
        result["kind"] = "calib_cue"
        result["freq"] = v - CALIB_CUE_BASE
    # Legacy aliases
    elif _LEGACY_CALIB_BASE < v < _LEGACY_CALIB_BASE + 100:
        result["kind"]   = "calib_cue"
        result["freq"]   = v - _LEGACY_CALIB_BASE
        result["legacy"] = True
    elif _LEGACY_TEST_BASE < v < _LEGACY_TEST_BASE + 100:
        result["kind"]   = "test_cue"
        result["freq"]   = v - _LEGACY_TEST_BASE
        result["legacy"] = True
    elif 0 < v < 100:
        # Raw frequency value — stimulus onset
        result["kind"] = "stimulus_onset"
        result["freq"] = v

    return result
