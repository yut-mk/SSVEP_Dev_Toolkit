"""Epoch extraction and artifact rejection."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from ssvep_toolkit.defaults import ARTIFACT_PTP_Z


def windowize(
    X: NDArray,
    sfreq: float,
    win_sec: float,
    stride_sec: float,
    drop_start_sec: float,
    drop_end_sec: float,
    amp_threshold: float = ARTIFACT_PTP_Z,
) -> NDArray:
    """
    Slice a continuous EEG recording into overlapping windows.

    Each window is detrended and per-channel normalised. Windows whose
    peak-to-peak amplitude exceeds ``amp_threshold`` (after normalisation)
    are discarded as artifacts.

    Parameters
    ----------
    X              : (n_ch, n_times)
    sfreq          : Sample rate in Hz.
    win_sec        : Window length in seconds.
    stride_sec     : Stride between windows in seconds.
    drop_start_sec : Seconds to skip at the start of the recording.
    drop_end_sec   : Seconds to skip at the end.
    amp_threshold  : Peak-to-peak rejection threshold, in z units.

    Returns
    -------
    windows : (n_windows, n_ch, n_times_per_window)

    Raises
    ------
    ValueError : If no windows remain after edge drops or artifact rejection.
    """
    start  = int(round(drop_start_sec * sfreq))
    end    = X.shape[1] - int(round(drop_end_sec * sfreq))
    win    = int(round(win_sec * sfreq))
    stride = int(round(stride_sec * sfreq))
    if end - start < win:
        raise ValueError("Not enough data after edge drops.")
    trials = []
    for s in range(start, end - win + 1, stride):
        epoch = X[:, s : s + win].copy()
        epoch = signal.detrend(epoch, axis=-1, type="linear")
        mu    = np.median(epoch, axis=-1, keepdims=True)
        std   = epoch.std(axis=-1, keepdims=True) + 1e-12
        epoch = (epoch - mu) / std
        if np.any(epoch.max(axis=-1) - epoch.min(axis=-1) > amp_threshold):
            continue
        trials.append(epoch)
    if not trials:
        raise ValueError("All epochs rejected — check data quality.")
    return np.stack(trials, axis=0)
