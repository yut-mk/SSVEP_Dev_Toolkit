"""
TEST mode — LOFO cross-validation with ITR reporting.

Scans the subject's data directory for XDF files, runs leave-one-file-out
cross-validation using FBTRCA, and displays results in a GUI window.

Supports two test styles:
  lofo (default) — LOFO cross-validation offline
  cued           — live 6-trial × 10s cued accuracy test (via live_pipeline)
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import pickle
import sys
import tempfile
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np

from ssvep_toolkit.core.fbtrca import FBTRCA
from ssvep_toolkit.core.preprocessing import preprocess
from ssvep_toolkit.core.windowing import windowize
from ssvep_toolkit.defaults import (
    BANDPASS, DROP_END_SEC, DROP_START_SEC, EEG_CHANNEL_IDXS,
    FB_BANDS, LINE_FREQ, RESAMPLE_HZ, STRIDE_SEC, WEIGHT_EXP, WIN_SEC,
    DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, DEFAULT_SUBJECT,
)
from ssvep_toolkit.io.xdf_reader import freq_from_name, load_file


def _itr(n_classes: int, accuracy: float, trial_sec: float) -> float:
    """
    Information Transfer Rate in bits/minute (Wolpaw 2000 formula).

    Parameters
    ----------
    n_classes : Number of SSVEP frequency classes.
    accuracy  : Pooled classification accuracy (0.0–1.0).
    trial_sec : Effective trial length in seconds (WIN_SEC).
    """
    p = max(1e-9, min(1.0 - 1e-9, accuracy))
    if n_classes < 2:
        return 0.0
    if p == 1.0:
        B = math.log2(n_classes)
    else:
        B = math.log2(n_classes) + p * math.log2(p) + (1 - p) * math.log2(
            (1 - p) / (n_classes - 1)
        )
    B = max(0.0, B)
    trials_per_min = 60.0 / trial_sec
    return B * trials_per_min


def _load_dataset(
    paths: list[str],
    channel_idxs: list[int],
    win_sec: float,
    stride_sec: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Load all XDF files into a dict: path → (windows, labels).
    Files that fail to load are skipped with a warning.
    """
    freq_set = sorted({freq_from_name(p) for p in paths})
    freq_to_class = {f: i for i, f in enumerate(freq_set)}
    file_data = {}
    for p in paths:
        try:
            X, sf = load_file(p, channel_idxs)
            X, sf = preprocess(X, sfreq=sf, line_freq=LINE_FREQ,
                                bandpass=BANDPASS, resample_hz=RESAMPLE_HZ)
            windows = windowize(X, sf, win_sec=win_sec, stride_sec=stride_sec,
                                 drop_start_sec=DROP_START_SEC, drop_end_sec=DROP_END_SEC)
            cls  = freq_to_class[freq_from_name(p)]
            y    = np.full(len(windows), cls, dtype=int)
            file_data[p] = (windows, y)
            print(f"  OK   {os.path.basename(p):55s} {len(windows):3d} windows")
        except Exception as e:
            print(f"  SKIP {os.path.basename(p):55s} {e}")
    return file_data, freq_to_class, freq_set


def lofo_validate(
    file_data: dict,
    freq_to_class: dict,
    freqs: list[float],
    sfreq: float,
    filter_bands: list = FB_BANDS,
    weight_exp: float = WEIGHT_EXP,
) -> dict:
    """
    Run leave-one-file-out cross-validation.

    Returns a results dict suitable for the test_screen GUI and CSV export.
    """
    per_class_all = {f: {"correct": 0, "total": 0} for f in freqs}
    fold_accs: list[float] = []
    valid = list(file_data.keys())

    for held in valid:
        train_paths = [p for p in valid if p != held]
        counts: dict[int, int] = {}
        for p in train_paths:
            c = freq_to_class[freq_from_name(p)]
            counts[c] = counts.get(c, 0) + 1
        if any(counts.get(c, 0) == 0 for c in range(len(freqs))):
            continue

        Xs, ys = zip(*[file_data[p] for p in train_paths])
        X_tr, y_tr = np.concatenate(Xs), np.concatenate(ys)
        X_te, y_te = file_data[held]

        mdl = FBTRCA(
            sfreq=sfreq, filter_bands=filter_bands,
            weight_exp=weight_exp, trca_reg=1e-6,
        ).fit(X_tr, y_tr)
        preds = np.array([mdl.predict(ep)[0] for ep in X_te])
        acc   = float((preds == y_te).mean())
        fold_accs.append(acc)

        held_freq = freq_from_name(held)
        for cls_idx, freq in enumerate(freqs):
            mask = y_te == cls_idx
            if mask.any():
                per_class_all[freq]["correct"] += int((preds[mask] == y_te[mask]).sum())
                per_class_all[freq]["total"]   += int(mask.sum())

        print(f"  {os.path.basename(held):55s} {held_freq:5.1f} hz  "
              f"acc={acc*100:5.1f}%")

    mean_acc = float(np.mean(fold_accs)) if fold_accs else 0.0
    std_acc  = float(np.std(fold_accs))  if fold_accs else 0.0

    per_freq_pct = {}
    total_correct = total_total = 0
    for freq in freqs:
        c = per_class_all[freq]["correct"]
        t = per_class_all[freq]["total"]
        per_freq_pct[str(freq)] = 100.0 * c / t if t > 0 else float("nan")
        total_correct += c
        total_total   += t

    pooled_acc   = total_correct / total_total if total_total > 0 else 0.0
    itr          = _itr(len(freqs), pooled_acc, WIN_SEC)

    print(f"\n  Overall: {mean_acc*100:.1f}% ± {std_acc*100:.1f}%")
    print(f"  ITR:     {itr:.1f} bits/min")

    return {
        "freqs":        freqs,
        "per_freq_acc": per_freq_pct,
        "mean_acc":     mean_acc * 100,
        "std_acc":      std_acc  * 100,
        "itr_bits_min": itr,
    }


def run(args: Namespace) -> None:
    data_path = Path(args.data_dir) / args.subject
    xdf_paths = sorted(glob.glob(str(data_path / "**" / "*.xdf"), recursive=True))
    if not xdf_paths:
        print(f"[test] No XDF files found under {data_path}")
        sys.exit(1)

    valid_paths = []
    for p in xdf_paths:
        try:
            freq_from_name(p)
            valid_paths.append(p)
        except ValueError:
            print(f"  SKIP (no freq in name): {os.path.basename(p)}")

    if args.frequencies:
        filter_freqs = {float(f) for f in args.frequencies.split(",")}
        valid_paths  = [p for p in valid_paths if freq_from_name(p) in filter_freqs]

    channel_idxs = [int(c) for c in args.channels.split(",")]

    print("=" * 65)
    print(f"LOFO CROSS-VALIDATION — subject: {args.subject}")
    print("=" * 65)
    file_data, freq_to_class, freqs = _load_dataset(
        valid_paths, channel_idxs, args.window_length, args.stride)
    if not file_data:
        print("[test] No valid files after loading — aborting.")
        sys.exit(1)

    # We need sfreq — take it from the first loaded file
    first_windows, _ = next(iter(file_data.values()))
    # sfreq after resampling is always RESAMPLE_HZ
    sfreq = float(RESAMPLE_HZ)

    print()
    results = lofo_validate(file_data, freq_to_class, freqs, sfreq)

    # Save CSV
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
    freq_tag   = "_".join(str(f) for f in sorted(freqs))
    csv_path   = results_dir / f"{args.subject}_{stamp}_{freq_tag}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["freq_hz", "pooled_acc_pct"])
        for freq in freqs:
            w.writerow([freq, results["per_freq_acc"][str(freq)]])
        w.writerow(["mean_acc", results["mean_acc"]])
        w.writerow(["std_acc",  results["std_acc"]])
        w.writerow(["itr_bits_min", results["itr_bits_min"]])
    print(f"[test] Results saved to {csv_path}")
    results["csv_path"] = str(csv_path)

    # Show GUI
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json.dump(results, tf, default=str)
        tf_path = tf.name

    import subprocess
    subprocess.run([sys.executable, "-m", "ssvep_toolkit.gui.test_screen",
                    "--results-json", tf_path])
    os.unlink(tf_path)
