"""
CLASSIFY mode — trains a fresh FBTRCA model then launches live classification.

Automatically selects all frequencies for which XDF training data exists
(for the current subject). CLI override: --frequencies.

Steps:
  1. Scan data directory for XDFs
  2. Load + preprocess all data
  3. Fit FBTRCA
  4. Save pkl to models dir
  5. Launch live_pipeline subprocess (reads pkl, pushes SSVEPPredictions)
  6. Launch classify_screen GUI (shows stimuli, reads SSVEPPredictions)
"""

from __future__ import annotations

import glob
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np

from ssvep_toolkit.core.fbtrca import FBTRCA
from ssvep_toolkit.core.preprocessing import preprocess
from ssvep_toolkit.core.windowing import windowize
from ssvep_toolkit.defaults import (
    BANDPASS, DROP_END_SEC, DROP_START_SEC,
    FB_BANDS, LINE_FREQ, RESAMPLE_HZ, STRIDE_SEC, WEIGHT_EXP, WIN_SEC,
)
from ssvep_toolkit.io.xdf_reader import freq_from_name, load_file


def _stream_output(proc: subprocess.Popen, tag: str) -> None:
    for line in proc.stdout:
        print(f"[{tag}] {line}", end="")


def run(args: Namespace) -> None:
    data_path = Path(args.data_dir) / args.subject
    xdf_paths = sorted(glob.glob(str(data_path / "**" / "*.xdf"), recursive=True))

    valid_paths = []
    for p in xdf_paths:
        try:
            freq_from_name(p)
            valid_paths.append(p)
        except ValueError:
            pass

    if args.frequencies:
        filter_freqs = {float(f) for f in args.frequencies.split(",")}
        valid_paths  = [p for p in valid_paths if freq_from_name(p) in filter_freqs]

    if not valid_paths:
        print(f"[classify] No XDF files found for subject '{args.subject}' "
              f"under {data_path}.\n"
              f"Run --mode train first.")
        sys.exit(1)

    freqs = sorted({freq_from_name(p) for p in valid_paths})
    freq_to_class = {f: i for i, f in enumerate(freqs)}
    channel_idxs  = [int(c) for c in args.channels.split(",")]

    print(f"[classify] Training on {len(valid_paths)} files, "
          f"frequencies: {freqs}")

    # Load + preprocess
    Xs, ys, sfreq = [], [], float(RESAMPLE_HZ)
    for p in valid_paths:
        try:
            X, sf = load_file(p, channel_idxs)
            X, _  = preprocess(X, sfreq=sf, line_freq=LINE_FREQ,
                                bandpass=BANDPASS, resample_hz=RESAMPLE_HZ)
            windows = windowize(X, RESAMPLE_HZ,
                                win_sec=args.window_length, stride_sec=args.stride,
                                drop_start_sec=DROP_START_SEC, drop_end_sec=DROP_END_SEC)
            cls = freq_to_class[freq_from_name(p)]
            Xs.append(windows)
            ys.append(np.full(len(windows), cls, dtype=int))
            print(f"  OK  {os.path.basename(p):55s} {len(windows):3d} windows")
        except Exception as e:
            print(f"  SKIP {os.path.basename(p):55s} {e}")

    if not Xs:
        print("[classify] No windows loaded — aborting.")
        sys.exit(1)

    X_all = np.concatenate(Xs)
    y_all = np.concatenate(ys)
    print(f"[classify] Total windows: {X_all.shape}")

    model = FBTRCA(sfreq=RESAMPLE_HZ, filter_bands=FB_BANDS,
                   weight_exp=WEIGHT_EXP, trca_reg=1e-6).fit(X_all, y_all)

    # Save pkl
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    freq_tag = "_".join(str(f) for f in freqs)
    pkl_path = models_dir / f"{args.subject}_{freq_tag}.pkl"
    model_info = {
        "model":          model,
        "freqs":          freqs,
        "freq_to_class":  freq_to_class,
        "sfreq":          RESAMPLE_HZ,
        "n_channels":     len(channel_idxs),
        "win_sec":        args.window_length,
        "stride_sec":     args.stride,
        "drop_start_sec": DROP_START_SEC,
        "drop_end_sec":   DROP_END_SEC,
        "line_freq":      LINE_FREQ,
        "bandpass":       BANDPASS,
        "resample_hz":    RESAMPLE_HZ,
        "fb_bands":       FB_BANDS,
        "weight_exp":     WEIGHT_EXP,
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(model_info, f)
    print(f"[classify] Model saved → {pkl_path}")

    # ── Launch subprocesses ───────────────────────────────────────────────────
    processes: dict[str, subprocess.Popen] = {}

    def _launch(key: str, cmd: list[str]) -> subprocess.Popen:
        p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        processes[key] = p
        threading.Thread(target=_stream_output, args=(p, key), daemon=True).start()
        return p

    def _shutdown(signum=None, frame=None) -> None:
        print("\n[classify] shutting down...")
        for name, p in processes.items():
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    pipeline_cmd = [
        sys.executable, "-m", "ssvep_toolkit.live_pipeline",
        str(pkl_path),
        "--lsl-stream-name",  args.lsl_stream_name,
        "--emg-stream-name",  args.emg_stream_name,
        "--clench-gate-sec",  str(args.clench_gate_sec),
    ]
    gui_cmd = [
        sys.executable, "-m", "ssvep_toolkit.gui.classify_screen",
        "--frequencies",              ",".join(str(f) for f in freqs),
        "--emg-stream-name",          args.emg_stream_name,
        "--calibration-weight",       str(args.calibration_weight),
        "--calibration-sec-per-freq", str(args.calibration_sec_per_freq),
        "--calibration-break-sec",    str(args.calibration_break_sec),
    ]

    _launch("pipeline", pipeline_cmd)
    time.sleep(1.0)   # let pipeline connect to EEG stream first
    _launch("gui",     gui_cmd)

    # Watch: if either exits, shut down
    try:
        while True:
            for name, p in list(processes.items()):
                if p.poll() is not None:
                    print(f"[classify] {name} exited (code {p.returncode})")
                    _shutdown()
            time.sleep(0.5)
    except KeyboardInterrupt:
        _shutdown()
