"""TRAIN mode entry point — launches the train GUI subprocess."""

from __future__ import annotations

import subprocess
import sys
from argparse import Namespace


def run(args: Namespace, extra_argv: list[str] | None = None) -> None:
    """
    Launch the TRAIN GUI.

    The GUI handles EEG recording, XDF writing, and marker streaming
    directly — no separate live_pipeline process is needed in TRAIN mode.
    """
    cmd = [
        sys.executable, "-m", "ssvep_toolkit.gui.train_screen",
        "--subject",  args.subject,
        "--data-dir", args.data_dir,
        "--lsl-stream-name", args.lsl_stream_name,
        "--emg-stream-name", args.emg_stream_name,
        "--calibration-sec-per-freq", str(args.calibration_sec_per_freq),
        "--calibration-break-sec",    str(args.calibration_break_sec),
    ]
    if args.freq is not None:
        cmd += ["--freq", str(args.freq)]
    subprocess.run(cmd)
