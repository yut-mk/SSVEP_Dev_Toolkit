"""Shared EEG preprocessing pipeline used by both offline training and live classification."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal


def preprocess(
    epoch: NDArray,
    sfreq: float,
    line_freq: float,
    bandpass: tuple[float, float],
    resample_hz: float,
) -> tuple[NDArray, float]:
    """
    Apply CAR, notch filter, bandpass, and optional resampling.

    Parameters
    ----------
    epoch      : (n_ch, n_times) float64 EEG data.
    sfreq      : Input sample rate in Hz.
    line_freq  : Power-line frequency for notch (and harmonics) in Hz.
    bandpass   : (low_hz, high_hz) Butterworth bandpass cutoffs.
    resample_hz: Target sample rate; skipped if equal to sfreq.

    Returns
    -------
    epoch  : Preprocessed (n_ch, n_times_out)
    sfreq  : Output sample rate (= resample_hz if resampled, else unchanged)
    """
    epoch = np.array(epoch, dtype=np.float64)
    # 1. Common average reference
    epoch = epoch - epoch.mean(axis=0, keepdims=True)
    # 2. Notch filter at line_freq and harmonics
    nyq = sfreq / 2
    nf  = line_freq
    while nf < nyq:
        b, a  = signal.iirnotch(w0=nf, Q=30, fs=sfreq)
        epoch = signal.filtfilt(b, a, epoch, axis=-1)
        nf   += line_freq
    # 3. Bandpass
    sos   = signal.butter(4, [bandpass[0], bandpass[1]], btype="bandpass",
                          fs=sfreq, output="sos")
    epoch = signal.sosfiltfilt(sos, epoch, axis=-1)
    # 4. Resample
    if abs(sfreq - resample_hz) > 1e-9:
        n_out = int(round(epoch.shape[1] * (resample_hz / sfreq)))
        epoch = signal.resample(epoch, n_out, axis=-1)
        sfreq = float(resample_hz)
    return epoch, sfreq
