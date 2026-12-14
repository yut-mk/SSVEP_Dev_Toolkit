#!/usr/bin/env python3
"""
ssvep_toolkit CLI — main entry point.

Usage:
    python -m ssvep_toolkit --mode {train,test,classify} [options]
    python -m ssvep_toolkit.cli --mode train ...
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from ssvep_toolkit.defaults import (
    CALIB_BREAK_SEC, CALIB_SEC_PER_FREQ, CALIB_WEIGHT,
    CLENCH_GATE_SEC,
    DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_RESULTS_DIR, DEFAULT_SUBJECT,
    LSL_EEG_STREAM, LSL_EMG_STREAM,
    STRIDE_SEC, WIN_SEC,
)


def _stream_output(proc: subprocess.Popen, tag: str) -> None:
    for line in proc.stdout:
        print(f"[{tag}] {line}", end="")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ssvep_toolkit",
        description="Hardware-agnostic SSVEP toolkit",
    )
    p.add_argument("--mode", required=True, choices=["train", "test", "classify"],
                   help="Operating mode")

    # Subject / paths
    p.add_argument("--subject",     default=DEFAULT_SUBJECT)
    p.add_argument("--data-dir",    default=DEFAULT_DATA_DIR)
    p.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p.add_argument("--models-dir",  default=DEFAULT_MODELS_DIR)

    # Frequency selection
    p.add_argument("--freq",        type=float, default=None,
                   help="[train] pre-fill the frequency prompt")
    p.add_argument("--frequencies", default=None,
                   help="[classify/test] comma-separated Hz values to use")

    # Signal processing
    p.add_argument("--window-length", type=float, default=WIN_SEC,
                   help=f"Classification window in seconds (default: {WIN_SEC})")
    p.add_argument("--stride",        type=float, default=STRIDE_SEC,
                   help=f"Stride between windows in seconds (default: {STRIDE_SEC})")
    p.add_argument("--channels",      default=",".join(str(i) for i in range(8)),
                   help="Comma-separated EEG channel indices (default: 0-7)")

    # Device
    p.add_argument("--device",          default="unicorn",
                   choices=["unicorn", "lsl"],
                   help="EEG source device adapter")
    p.add_argument("--lsl-stream-name", default=LSL_EEG_STREAM,
                   help=f"LSL EEG stream name (default: {LSL_EEG_STREAM})")
    p.add_argument("--emg-device",      default="real",
                   choices=["real", "off", "synthetic"])
    p.add_argument("--emg-stream-name", default=LSL_EMG_STREAM,
                   help=f"LSL EMG stream name (default: {LSL_EMG_STREAM})")

    # EMG clench gate
    p.add_argument("--clench-gate-sec", type=float, default=CLENCH_GATE_SEC,
                   help=f"EMG gate duration in seconds; 0 to disable (default: {CLENCH_GATE_SEC})")

    # Calibration overlay
    p.add_argument("--calibration-weight",        type=float, default=CALIB_WEIGHT,
                   help=f"Calibration model blend weight (default: {CALIB_WEIGHT})")
    p.add_argument("--calibration-sec-per-freq",  type=float, default=CALIB_SEC_PER_FREQ,
                   help=f"Seconds per frequency during calibration (default: {CALIB_SEC_PER_FREQ})")
    p.add_argument("--calibration-break-sec",     type=float, default=CALIB_BREAK_SEC,
                   help=f"Break between calibration frequencies (default: {CALIB_BREAK_SEC})")

    # Test style
    p.add_argument("--test-style", default="lofo", choices=["lofo", "cued"],
                   help="TEST mode evaluation style (default: lofo)")

    return p


def _launch_device(args: argparse.Namespace) -> subprocess.Popen | None:
    """Start the EEG device subprocess if needed."""
    if args.device == "unicorn":
        p = subprocess.Popen(
            [sys.executable, "-u", "-m", "ssvep_toolkit.devices.unicorn"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        threading.Thread(target=_stream_output, args=(p, "unicorn"), daemon=True).start()
        return p

    # lsl: no subprocess needed
    return None


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    processes: dict[str, subprocess.Popen] = {}

    def shutdown(signum=None, frame=None) -> None:
        print("\n[cli] shutting down...")
        device_proc = processes.get("device")
        if device_proc and device_proc.poll() is None:
            print("[cli] stopping device...")
            device_proc.send_signal(signal.SIGTERM)
            try:
                device_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                device_proc.kill()
        for name, p in processes.items():
            if name == "device":
                continue
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Launch device
    device_proc = _launch_device(args)
    if device_proc is not None:
        processes["device"] = device_proc
        time.sleep(2.0)   # let device come up before mode starts

    # Dispatch to mode
    if args.mode == "train":
        from ssvep_toolkit.modes.train import run
        run(args)

    elif args.mode == "test":
        from ssvep_toolkit.modes.test import run
        run(args)

    elif args.mode == "classify":
        from ssvep_toolkit.modes.classify import run
        run(args)

    shutdown()


if __name__ == "__main__":
    main()
