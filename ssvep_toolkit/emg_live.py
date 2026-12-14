#!/usr/bin/env python3
"""
emg_live.py — Live EMG clench classifier → LSL outlet

Outputs to the LSL stream "EMGControl" (float32, 1 channel):
   -1.0  left-hand clench
    0.0  no clench (or returning to rest)
   +1.0  right-hand clench

Usage:
    python -m ssvep_toolkit.emg_live \\
        --labels-csv  /path/to/EMG_1.csv \\
        --data-csv    /path/to/BrainFlow-RAW.csv \\
        --emg-stream  emg_stream
"""

from __future__ import annotations

import argparse
import collections
import signal
import sys
import threading
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch
from sklearn.svm import SVC
from pylsl import StreamInfo, StreamOutlet, StreamInlet, resolve_byprop

from ssvep_toolkit.defaults import LSL_EMG_STREAM

quit_flag = threading.Event()


def _handle_signal(signum, frame):
    print("\n[emglive] stop signal received")
    quit_flag.set()


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT,  _handle_signal)


def _bandpass(sig: np.ndarray, low: float = 20, high: float = 450,
              fs: float = 1000, order: int = 4) -> np.ndarray:
    nyq  = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, sig)


def _train_model(labels_csv: str, data_csv: str) -> SVC:
    """Fit an SVC on the provided recording + label CSV files."""
    emg_labels = pd.read_csv(labels_csv)
    emg_raw    = pd.read_csv(data_csv, header=None, sep=r"[,\t\s]+", engine="python")

    timestamp  = emg_raw.iloc[:, -2]
    signal_raw = emg_raw.iloc[:, 1]

    df = pd.DataFrame({"timestamp": timestamp, "signal": signal_raw})
    df["label"] = "relax"
    for i in range(len(emg_labels) - 1):
        start_t = emg_labels.loc[i,   "timestamp_unix"]
        end_t   = emg_labels.loc[i+1, "timestamp_unix"]
        lab     = emg_labels.loc[i,   "label"]
        mask    = (df["timestamp"] >= start_t) & (df["timestamp"] < end_t)
        df.loc[mask, "label"] = lab

    df["filtered"] = _bandpass(df["signal"].values)

    window, step = 200, 50
    X, y = [], []
    for s in range(0, len(df) - window, step):
        seg = df.iloc[s : s + window]
        sig = seg["filtered"].values
        X.append([
            np.mean(np.abs(sig)),
            np.std(sig),
            np.max(sig) - np.min(sig),
            np.sqrt(np.mean(sig ** 2)),
            np.sum(np.abs(np.diff(sig))),
        ])
        y.append(seg["label"].mode()[0])

    X_arr = np.array(X)
    y_arr = np.where(np.array(y) == "clench", 1, 0)
    clf   = SVC(kernel="rbf", class_weight="balanced", probability=True)
    clf.fit(X_arr, y_arr)
    return clf


def _extract_features(sig: np.ndarray) -> np.ndarray:
    return np.array([[
        np.mean(np.abs(sig)),
        np.std(sig),
        np.max(sig) - np.min(sig),
        np.sqrt(np.mean(sig ** 2)),
        np.sum(np.abs(np.diff(sig))),
    ]])


def run(labels_csv: str, data_csv: str, emg_stream_name: str) -> None:
    print("[emglive] loading training data and fitting model...")
    model = _train_model(labels_csv, data_csv)
    print("[emglive] model trained.")

    out_info = StreamInfo(
        name=LSL_EMG_STREAM,
        type="Markers",
        channel_count=1,
        nominal_srate=0,
        channel_format="float32",
        source_id="emg_control_01",
    )
    outlet = StreamOutlet(out_info)
    print(f'[emglive] LSL outlet "{LSL_EMG_STREAM}" ready.')

    print(f"[emglive] searching for stream '{emg_stream_name}'...")
    streams = []
    while not streams and not quit_flag.is_set():
        streams = resolve_byprop("name", emg_stream_name, timeout=2.0)
        if not streams:
            print("[emglive] no stream found, retrying...")
            time.sleep(0.5)
    if quit_flag.is_set():
        return
    inlet = StreamInlet(streams[0])
    print(f"[emglive] connected to: {streams[0].name()}")

    fs          = 250
    chunk_size  = int(fs * 0.5)
    buffer_ch1: collections.deque = collections.deque()
    buffer_ch2: collections.deque = collections.deque()
    last_output = 0

    def _highpass(x: np.ndarray) -> np.ndarray:
        b, a = butter(4, 20 / (fs / 2), btype="highpass")
        return filtfilt(b, a, x)

    def _notch(x: np.ndarray) -> np.ndarray:
        b, a = iirnotch(60 / (fs / 2), 30)
        return filtfilt(b, a, x)

    print("[emglive] streaming — waiting for clenches...")
    while not quit_flag.is_set():
        samples, _ = inlet.pull_chunk(max_samples=50)
        if not samples:
            time.sleep(0.005)
        if samples:
            arr = np.array(samples)
            buffer_ch1.extend(arr[:, 0])
            buffer_ch2.extend(arr[:, 1])

        if len(buffer_ch1) >= chunk_size and len(buffer_ch2) >= chunk_size:
            c1 = np.array([buffer_ch1.popleft() for _ in range(chunk_size)])
            c1 = _notch(_highpass(c1))
            p1 = model.predict(_extract_features(c1))[0]

            c2 = np.array([buffer_ch2.popleft() for _ in range(chunk_size)])
            c2 = _notch(_highpass(c2))
            p2 = model.predict(_extract_features(c2))[0]

            output = int(p2) - int(p1)
            if output != 0 or last_output != 0:
                outlet.push_sample([float(output)])
                print(f"[emglive] pushed {output:+d}  (ch1={p1}, ch2={p2})")
            last_output = output

    print("[emglive] exited cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live EMG clench classifier")
    parser.add_argument("--labels-csv",   required=True,
                        help="CSV file with timestamp_unix and label columns")
    parser.add_argument("--data-csv",     required=True,
                        help="BrainFlow raw CSV file")
    parser.add_argument("--emg-stream",   default="emg_stream",
                        help="LSL stream name to pull EMG from (default: emg_stream)")
    args = parser.parse_args()
    run(args.labels_csv, args.data_csv, args.emg_stream)


if __name__ == "__main__":
    main()
