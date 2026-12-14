"""XDF file loading utilities, extracted from train.py."""

from __future__ import annotations

import os
import re

import numpy as np
from numpy.typing import NDArray

try:
    import pyxdf
except ImportError:
    raise ImportError("pyxdf is required: pip install pyxdf")

# Filename convention: <subject>_<freq>hz_<anything>.xdf
FREQ_REGEX = r"(\d+(?:\.\d+)?)\s*hz"
START_MARKERS = {"252.0"}
END_MARKERS   = {"253.0"}


def freq_from_name(path: str) -> float:
    """Parse the stimulus frequency from an XDF filename."""
    m = re.search(FREQ_REGEX, os.path.basename(path).lower())
    if not m:
        raise ValueError(f"Cannot parse frequency from filename: {path}")
    return float(m.group(1))


def _safe_name(s: dict) -> str:
    return s["info"].get("name", ["?"])[0]


def _safe_type(s: dict) -> str:
    return s["info"].get("type", ["?"])[0]


def _ch_count(s: dict) -> int:
    try:
        return int(s["info"]["channel_count"][0])
    except Exception:
        return 0


def pick_eeg_stream(streams: list[dict]) -> dict:
    """Select the stream with the most samples among EEG-like streams."""
    candidates = [
        s for s in streams
        if s.get("time_series") is not None
        and len(s.get("time_stamps", [])) > 0
        and np.asarray(s["time_series"]).ndim == 2
        and np.asarray(s["time_series"]).shape[0] > 0
        and np.asarray(s["time_series"]).shape[1] > 1
    ]
    if not candidates:
        raise ValueError("No EEG-like stream found in XDF file.")
    return max(candidates, key=lambda s: len(s["time_series"]))


def pick_marker_stream(streams: list[dict]) -> dict:
    """Select the marker stream from an XDF file."""
    candidates = [
        s for s in streams
        if (
            "marker" in _safe_name(s).lower()
            or "marker" in _safe_type(s).lower()
            or _ch_count(s) == 1
        )
        and len(s.get("time_series", [])) > 0
    ]
    if not candidates:
        raise ValueError("No marker stream found in XDF file.")
    return max(candidates, key=lambda s: len(s["time_series"]))


def _marker_values_to_strings(marker_stream: dict) -> NDArray:
    out = []
    for v in marker_stream["time_series"]:
        if isinstance(v, (list, tuple, np.ndarray)):
            out.append(str(v[0]) if len(v) else "")
        else:
            out.append(str(v))
    return np.array(out, dtype=object)


def build_trial_intervals(
    marker_labels: NDArray,
    marker_times: NDArray,
    start_markers: set[str] = START_MARKERS,
    end_markers: set[str]   = END_MARKERS,
) -> list[tuple[float, float]]:
    """Return (t_start, t_end) pairs bracketed by start/end markers."""
    intervals, active = [], None
    for label, t in zip(marker_labels, marker_times):
        if label in start_markers and active is None:
            active = t
        elif label in end_markers and active is not None:
            if t > active:
                intervals.append((active, t))
            active = None
    return intervals


def load_file(
    path: str,
    channel_idxs: list[int],
) -> tuple[NDArray, float]:
    """
    Load one XDF file and return a preprocessed-ready EEG matrix.

    Parameters
    ----------
    path         : Path to the .xdf file.
    channel_idxs : Which EEG channel indices to keep.

    Returns
    -------
    X     : (n_ch, n_times) float64 — raw EEG for the stimulus interval(s).
    sfreq : Estimated sample rate in Hz.
    """
    streams, _ = pyxdf.load_xdf(path)
    eeg = pick_eeg_stream(streams)
    mkr = pick_marker_stream(streams)

    X = np.asarray(eeg["time_series"], dtype=np.float64)
    t = np.asarray(eeg["time_stamps"], dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    X = X[:, channel_idxs].T
    sfreq = 1.0 / float(np.median(np.diff(t)))

    labels    = _marker_values_to_strings(mkr)
    mk_times  = np.asarray(mkr["time_stamps"], dtype=np.float64)
    intervals = build_trial_intervals(labels, mk_times)
    if not intervals:
        raise ValueError("No trial intervals found (missing start/stop markers).")

    pieces = []
    for t0, t1 in intervals:
        i0 = int(np.searchsorted(t, t0))
        i1 = int(np.searchsorted(t, t1, side="right"))
        if i1 > i0:
            pieces.append(X[:, i0:i1])
    if not pieces:
        raise ValueError("No data inside trial markers.")
    return np.concatenate(pieces, axis=1), sfreq
