#!/usr/bin/env python3
"""
live_pipeline.py — Real-time FBTRCA SSVEP classifier

Usage:
    python -m ssvep_toolkit.live_pipeline <model.pkl> [options]

Streams predictions to the SSVEPPredictions LSL outlet.
Subscribes to SSVEPMarkers for calibration overlay support.
Subscribes to EMGControl for clench-gating (optional).
"""

from __future__ import annotations

import argparse
import pickle
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
from scipy import signal
from pylsl import StreamInlet, resolve_byprop

from ssvep_toolkit.core.calibration import blend_scores
from ssvep_toolkit.core.fbtrca import FBTRCA, class_to_freq_map
from ssvep_toolkit.core.preprocessing import preprocess
from ssvep_toolkit.defaults import (
    ARTIFACT_PTP_Z,
    CLENCH_GATE_SEC as DEFAULT_CLENCH_GATE,
    LSL_EEG_STREAM,
    LSL_EMG_STREAM,
    LSL_MARKER_STREAM,
)
from ssvep_toolkit.io.lsl_streams import make_prediction_outlet
from ssvep_toolkit.io.markers import (
    CALIB_CUE_BASE, CALIB_DONE, CALIB_START,
    EXP_START, EXP_STOP,
    _LEGACY_CALIB_BASE,
)


@dataclass
class _PipelineState:
    sfreq: float
    n_channels: int
    win_sec: float
    stride_sec: float
    drop_start: float
    line_freq: float
    bandpass: tuple
    resample_hz: float
    fb_bands: list
    weight_exp: float
    calib_weight: float
    clench_gate_sec: float
    freq_to_class: dict
    freqs: list

    # rolling buffer
    batch: np.ndarray = field(init=False)
    buffer_len: int   = field(init=False)
    window_len: int   = field(init=False)
    drop_warmup: int  = field(init=False)
    stride_len: int   = field(init=False)
    samples_seen: int = field(default=0)
    next_predict_sample: int = field(default=0)
    in_stimulus: bool = field(default=False)
    last_clench_t: float = field(default=-999.0)

    # calibration
    in_calibration: bool        = field(default=False)
    calib_windows: list         = field(default_factory=list)
    calib_labels: list          = field(default_factory=list)
    calib_model: FBTRCA | None  = field(default=None)
    calib_current_class: int | None = field(default=None)

    def __post_init__(self) -> None:
        buffer_sec       = max(4.0, self.win_sec + 2.0)
        self.buffer_len  = int(buffer_sec * self.sfreq)
        self.window_len  = int(self.win_sec * self.sfreq)
        self.drop_warmup = int(self.drop_start * self.sfreq)
        self.stride_len  = int(self.stride_sec * self.sfreq)
        self.batch       = np.zeros((self.n_channels, self.buffer_len), dtype=np.float64)


def _run(
    model_file: str,
    lsl_stream_name: str = LSL_EEG_STREAM,
    emg_stream_name: str = LSL_EMG_STREAM,
    clench_gate_sec: float = DEFAULT_CLENCH_GATE,
) -> None:
    # ── Prediction outlet ──────────────────────────────────────────────────────
    pred_outlet = make_prediction_outlet()
    print('[pipeline] Prediction outlet "SSVEPPredictions" ready.')

    # ── Marker stream (optional) ───────────────────────────────────────────────
    markers = None
    ms = resolve_byprop("name", LSL_MARKER_STREAM, timeout=2)
    if not ms:
        ms = resolve_byprop("type", "Markers", timeout=2)
        ms = [s for s in (ms or []) if s.name() != LSL_EMG_STREAM]
    if ms:
        markers = StreamInlet(ms[0])
        print("[pipeline] Connected to marker stream.")
    else:
        print("[pipeline] No marker stream — calibration overlay unavailable.")

    # ── EEG stream ─────────────────────────────────────────────────────────────
    print("[pipeline] Waiting for EEG stream...")
    while True:
        es = resolve_byprop("name", lsl_stream_name, timeout=2)
        if not es:
            es = resolve_byprop("type", "EEG", timeout=2)
        if es:
            eeg = StreamInlet(es[0])
            print("[pipeline] Connected to EEG stream.")
            break
        print("[pipeline] No EEG stream yet, retrying...")
        time.sleep(1)

    # ── Load model ─────────────────────────────────────────────────────────────
    with open(model_file, "rb") as f:
        saved = pickle.load(f)

    model         = saved["model"]
    n_channels    = saved.get("n_channels") or saved["model"].models[0][0][1].shape[0]
    freq_to_class = saved["freq_to_class"]

    st = _PipelineState(
        sfreq        = saved["sfreq"],
        n_channels   = n_channels,
        win_sec      = saved["win_sec"],
        stride_sec   = saved["stride_sec"],
        drop_start   = saved["drop_start_sec"],
        line_freq    = saved["line_freq"],
        bandpass     = saved["bandpass"],
        resample_hz  = saved["resample_hz"],
        fb_bands     = saved.get("fb_bands",   [(5,45),(12,45),(18,45),(24,45),(30,45)]),
        weight_exp   = saved.get("weight_exp", 1.25),
        calib_weight = 0.3,
        clench_gate_sec = clench_gate_sec,
        freq_to_class   = freq_to_class,
        freqs           = saved["freqs"],
    )
    freq_map = class_to_freq_map(freq_to_class)

    print(f"[pipeline] Loaded {model_file}")
    print(f"[pipeline] Classes: {model.K}  |  Freqs: {sorted(freq_to_class)}")
    print(f"[pipeline] Window: {st.win_sec}s  |  Stride: {st.stride_sec}s  |  Ch: {n_channels}")

    # ── EMG clench-gate ────────────────────────────────────────────────────────
    emg_inlet = None
    if clench_gate_sec > 0:
        emg_streams = resolve_byprop("name", emg_stream_name, timeout=1)
        if emg_streams:
            emg_inlet = StreamInlet(emg_streams[0])
            print(f"[pipeline] EMGControl — clench gate {clench_gate_sec}s active.")

    print("[pipeline] Running — waiting for data...\n")

    # ── Main loop ──────────────────────────────────────────────────────────────
    while True:
        # Pull EEG
        chunk, _ = eeg.pull_chunk(timeout=0.0)
        if chunk:
            new_data = np.asarray(chunk, dtype=np.float64).T[:n_channels, :]
            if new_data.shape[0] != n_channels:
                continue
            ns = new_data.shape[1]
            st.samples_seen += ns
            if ns >= st.buffer_len:
                st.batch = new_data[:, -st.buffer_len:]
            else:
                st.batch[:, :-ns] = st.batch[:, ns:]
                st.batch[:, -ns:] = new_data
        else:
            time.sleep(0.002)

        # Pull markers
        if markers is not None:
            while True:
                m_sample, _ = markers.pull_sample(timeout=0.0)
                if m_sample is None:
                    break
                _handle_marker(float(m_sample[0]), st, model)

        # Stride gate
        if not (st.samples_seen >= st.next_predict_sample + st.stride_len):
            continue
        st.next_predict_sample = st.samples_seen

        if st.samples_seen < st.window_len + st.drop_warmup:
            continue

        # EMG clench gate
        if emg_inlet is not None:
            while True:
                esamp, _ = emg_inlet.pull_sample(timeout=0.0)
                if esamp is None:
                    break
                if float(esamp[0]) != 0.0:
                    st.last_clench_t = time.time()
        if clench_gate_sec > 0 and time.time() - st.last_clench_t < clench_gate_sec:
            continue

        # Predict
        try:
            buf_proc, epoch_sfreq = preprocess(
                st.batch, sfreq=st.sfreq, line_freq=st.line_freq,
                bandpass=st.bandpass, resample_hz=st.resample_hz,
            )
            win_resampled = int(st.win_sec * epoch_sfreq)
            epoch = buf_proc[:, -win_resampled:]
            epoch = signal.detrend(epoch, axis=-1, type="linear")
            mu    = np.median(epoch, axis=-1, keepdims=True)
            std   = epoch.std(axis=-1, keepdims=True) + 1e-12
            epoch = (epoch - mu) / std
            if np.any(epoch.max(axis=-1) - epoch.min(axis=-1) > ARTIFACT_PTP_Z):
                continue

            if st.in_calibration:
                if st.calib_current_class is not None:
                    st.calib_windows.append(epoch.copy())
                    st.calib_labels.append(st.calib_current_class)
                continue

            if st.calib_model is not None:
                base_s,  _ = model.predict_scores(epoch)
                calib_s, _ = st.calib_model.predict_scores(epoch)
                fused       = blend_scores(base_s, calib_s, st.calib_weight)
                predicted_class = int(np.argmax(fused))
            else:
                predicted_class, _ = model.predict(epoch)

            predicted_freq = freq_map[predicted_class]
            pred_outlet.push_sample([float(predicted_freq)])
            print(f"[pipeline] predicted {predicted_freq} Hz")

        except Exception:
            print("[pipeline] ERROR during prediction:")
            traceback.print_exc()


def _handle_marker(m: float, st: _PipelineState, model: FBTRCA) -> None:
    """Mutate pipeline state in response to one marker value."""
    # Calibration cues must be checked before the legacy test-cue range
    # because 150+freq overlaps with legacy 100+freq for high frequencies.
    if m == CALIB_START:
        st.in_calibration      = True
        st.calib_windows.clear()
        st.calib_labels.clear()
        st.calib_current_class = None
        st.batch[:]            = 0.0
        st.samples_seen        = 0
        st.next_predict_sample = 0
        print("[pipeline] Calibration started.")
        return

    if st.in_calibration and CALIB_CUE_BASE < m < CALIB_CUE_BASE + 500:
        freq_val = m - CALIB_CUE_BASE
        if freq_val in st.freq_to_class:
            st.calib_current_class = st.freq_to_class[freq_val]
            st.batch[:] = 0.0
            st.samples_seen = 0
            st.next_predict_sample = 0
            print(f"[pipeline] Calib cue: {freq_val} Hz (class {st.calib_current_class})")
        return

    if st.in_calibration and _LEGACY_CALIB_BASE < m < _LEGACY_CALIB_BASE + 100:
        freq_val = m - _LEGACY_CALIB_BASE
        if freq_val in st.freq_to_class:
            st.calib_current_class = st.freq_to_class[freq_val]
            st.batch[:] = 0.0
            st.samples_seen = 0
            st.next_predict_sample = 0
            print(f"[pipeline] (legacy) Calib cue: {freq_val} Hz")
        return

    if m == EXP_START:
        st.in_stimulus = True
        return

    if m == EXP_STOP:
        st.in_stimulus = False
        return

    if m == CALIB_DONE:
        st.in_calibration = False
        if len(st.calib_windows) >= len(st.freqs):
            X_c = np.stack(st.calib_windows)
            y_c = np.array(st.calib_labels, dtype=int)
            print(f"[pipeline] Fitting calibration model on {len(y_c)} windows...")
            try:
                st.calib_model = FBTRCA(
                    sfreq=st.resample_hz,
                    filter_bands=st.fb_bands,
                    weight_exp=st.weight_exp,
                    trca_reg=1e-6,
                ).fit(X_c, y_c)
                print(f"[pipeline] Calib model ready — "
                      f"{st.calib_weight:.0%} calib / {1-st.calib_weight:.0%} base")
            except Exception:
                traceback.print_exc()
        else:
            print("[pipeline] Not enough calibration windows.")
        st.calib_current_class = None


def main() -> None:
    parser = argparse.ArgumentParser(description="SSVEP live classifier")
    parser.add_argument("model_file", help="Path to .pkl model file")
    parser.add_argument("--lsl-stream-name",  default=LSL_EEG_STREAM)
    parser.add_argument("--emg-stream-name",  default=LSL_EMG_STREAM)
    parser.add_argument("--clench-gate-sec", type=float, default=DEFAULT_CLENCH_GATE)
    args = parser.parse_args()
    _run(
        model_file      = args.model_file,
        lsl_stream_name = args.lsl_stream_name,
        emg_stream_name = args.emg_stream_name,
        clench_gate_sec = args.clench_gate_sec,
    )


if __name__ == "__main__":
    main()
