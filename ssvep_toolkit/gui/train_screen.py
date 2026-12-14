#!/usr/bin/env python3
"""
TRAIN mode GUI — single-frequency stimulus display with auto-XDF save.

Workflow:
  1. Enter a frequency (or accept pre-filled --freq value).
  2. Press SPACE to start the stimulus.
  3. Press SPACE again to stop and auto-save an XDF.
  4. Repeat for the next frequency.
  5. Press C to run the calibration overlay.
  6. ESC / Q to quit.

Usage (launched by cli.py):
    python -m ssvep_toolkit.gui.train_screen [options]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pygame
from pylsl import StreamInlet, resolve_byprop

from ssvep_toolkit.defaults import (
    CALIB_BREAK_SEC, CALIB_SEC_PER_FREQ,
    LSL_EEG_STREAM, LSL_MARKER_STREAM,
    SCREEN_H, SCREEN_W, TARGET_FPS,
    DEFAULT_DATA_DIR, DEFAULT_SUBJECT,
)
from ssvep_toolkit.gui.emg_indicator import EMGIndicator
from ssvep_toolkit.gui.stimuli import (
    BG_COLOR, DIM_COLOR, STATUS_BG, STATUS_H, TEXT_COLOR,
    draw_checkerboard, draw_checkerboard_idle,
    STIM_PX, BORDER_PX,
)
from ssvep_toolkit.io.lsl_streams import make_marker_outlet, resolve_emg_inlet
from ssvep_toolkit.io.markers import (
    CALIB_CUE_BASE, CALIB_DONE, CALIB_START,
    EXP_START, EXP_STOP,
    encode_calib_cue,
)
from ssvep_toolkit.io.xdf_writer import XDFWriter

FREQ_COLOR = (255, 165, 0)


def _freq_input_screen(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
    prefill: str = "",
) -> float | None:
    """
    Show a text input box; return the entered frequency or None if quit.
    """
    text = prefill
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return None
            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    return None
                if ev.key == pygame.K_RETURN:
                    try:
                        val = float(text.strip())
                        if val > 0:
                            return val
                    except ValueError:
                        pass
                elif ev.key == pygame.K_BACKSPACE:
                    text = text[:-1]
                elif ev.unicode in "0123456789.":
                    text += ev.unicode

        screen.fill(BG_COLOR)
        pygame.draw.rect(screen, STATUS_BG, (0, 0, SCREEN_W, STATUS_H))

        prompt = font_lg.render("Enter stimulus frequency (Hz):", True, TEXT_COLOR)
        screen.blit(prompt, (SCREEN_W // 2 - prompt.get_width() // 2, SCREEN_H // 2 - 80))

        box_w, box_h = 260, 56
        box_x = SCREEN_W // 2 - box_w // 2
        box_y = SCREEN_H // 2 - 10
        pygame.draw.rect(screen, STATUS_BG, (box_x, box_y, box_w, box_h), border_radius=6)
        pygame.draw.rect(screen, FREQ_COLOR, (box_x, box_y, box_w, box_h), 2, border_radius=6)
        val_surf = font_lg.render(text or " ", True, FREQ_COLOR)
        screen.blit(val_surf, (box_x + 12, box_y + box_h // 2 - val_surf.get_height() // 2))

        hint = font_sm.render("ENTER to confirm  |  ESC to quit", True, DIM_COLOR)
        screen.blit(hint, (SCREEN_W // 2 - hint.get_width() // 2, box_y + box_h + 16))

        pygame.display.flip()
        clock.tick(60)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freq",       type=float, default=None)
    parser.add_argument("--subject",    default=DEFAULT_SUBJECT)
    parser.add_argument("--data-dir",   default=DEFAULT_DATA_DIR)
    parser.add_argument("--lsl-stream-name", default=LSL_EEG_STREAM)
    parser.add_argument("--emg-stream-name", default="EMGControl")
    parser.add_argument("--calibration-sec-per-freq", type=float, default=CALIB_SEC_PER_FREQ)
    parser.add_argument("--calibration-break-sec",    type=float, default=CALIB_BREAK_SEC)
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("SSVEP Toolkit — TRAIN")
    clock = pygame.time.Clock()

    font_xl = pygame.font.SysFont("Arial", 80, bold=True)
    font_lg = pygame.font.SysFont("Arial", 36, bold=True)
    font_md = pygame.font.SysFont("Arial", 22)
    font_sm = pygame.font.SysFont("Arial", 14)

    marker_outlet = make_marker_outlet("train")
    print('[train] Marker outlet "SSVEPMarkers" ready.')

    # Connect EMG for indicator
    emg_inlet = resolve_emg_inlet(timeout=1.0)
    emg_indicator = EMGIndicator(SCREEN_W, font_md)

    # Connect EEG stream for XDF recording
    eeg_inlet = None
    print("[train] Searching for EEG stream...")
    es = resolve_byprop("name", args.lsl_stream_name, timeout=2)
    if not es:
        es = resolve_byprop("type", "EEG", timeout=2)
    if es:
        eeg_inlet = StreamInlet(es[0])
        eeg_info  = es[0]
        print(f"[train] Connected to EEG: {es[0].name()}")
    else:
        print("[train] WARNING: No EEG stream found — XDF will be empty.")
        eeg_info = None

    stim_rect = pygame.Rect(
        SCREEN_W // 2 - STIM_PX // 2,
        STATUS_H + (SCREEN_H - STATUS_H) // 2 - STIM_PX // 2,
        STIM_PX, STIM_PX,
    )

    # State
    current_freq: float | None = None
    running_stim: bool = False
    t_stim = time.perf_counter()
    prev_phase = 0
    xdf_writer: XDFWriter | None = None
    eeg_buffer: list = []
    ts_buffer:  list = []

    in_calibration  = False
    calib_freq_idx  = 0
    calib_freqs:    list[float] = []
    calib_t         = 0.0
    CALIB_SEC       = args.calibration_sec_per_freq
    CALIB_BREAK     = args.calibration_break_sec

    prefill = str(args.freq) if args.freq else ""

    def start_stim(freq: float) -> XDFWriter | None:
        nonlocal running_stim, t_stim, prev_phase
        running_stim = True
        t_stim       = time.perf_counter()
        prev_phase   = 0
        marker_outlet.push_sample([float(EXP_START)])
        if eeg_inlet is None:
            return None
        out_dir  = Path(args.data_dir) / args.subject
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
        n_ch     = eeg_info.channel_count() if eeg_info else 8
        path     = out_dir / f"{args.subject}_{freq}hz_{stamp}.xdf"
        print(f"[train] Recording to {path}")
        return XDFWriter(path, n_channels=n_ch, sfreq=eeg_info.nominal_srate() if eeg_info else 250)

    def stop_stim(freq: float, writer: XDFWriter | None) -> None:
        nonlocal running_stim
        running_stim = False
        marker_outlet.push_sample([float(EXP_STOP)])
        if writer is not None:
            writer.close()
            print(f"[train] Saved XDF for {freq} Hz")

    while True:
        # ── Get frequency if not set ──────────────────────────────────────────
        if current_freq is None and not in_calibration:
            current_freq = _freq_input_screen(screen, clock, font_lg, font_md, font_sm, prefill)
            prefill = ""
            if current_freq is None:
                pygame.quit()
                sys.exit()
            print(f"[train] Frequency set to {current_freq} Hz")

        # ── Events ───────────────────────────────────────────────────────────
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                if xdf_writer:
                    stop_stim(current_freq, xdf_writer)
                pygame.quit(); sys.exit()

            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    if xdf_writer:
                        stop_stim(current_freq, xdf_writer)
                    pygame.quit(); sys.exit()

                if ev.key == pygame.K_SPACE and not in_calibration:
                    if not running_stim:
                        xdf_writer = start_stim(current_freq)
                    else:
                        stop_stim(current_freq, xdf_writer)
                        xdf_writer   = None
                        current_freq = None

                if ev.key == pygame.K_c and not in_calibration and not running_stim:
                    calib_freqs     = [current_freq] if current_freq else []
                    if not calib_freqs:
                        continue
                    in_calibration  = True
                    calib_freq_idx  = 0
                    calib_t         = time.perf_counter()
                    marker_outlet.push_sample([float(CALIB_START)])
                    marker_outlet.push_sample([encode_calib_cue(calib_freqs[0])])
                    xdf_writer = start_stim(calib_freqs[0])

        # ── Calibration state machine ─────────────────────────────────────────
        if in_calibration:
            elapsed = time.perf_counter() - calib_t
            on_break = not running_stim and calib_freq_idx < len(calib_freqs)
            if on_break:
                if elapsed >= CALIB_BREAK:
                    xdf_writer = start_stim(calib_freqs[calib_freq_idx])
                    marker_outlet.push_sample([encode_calib_cue(calib_freqs[calib_freq_idx])])
                    calib_t = time.perf_counter()
            else:
                if elapsed >= CALIB_SEC:
                    calib_freq_idx += 1
                    stop_stim(calib_freqs[calib_freq_idx - 1], xdf_writer)
                    xdf_writer = None
                    if calib_freq_idx >= len(calib_freqs):
                        marker_outlet.push_sample([float(CALIB_DONE)])
                        in_calibration = False
                    else:
                        calib_t = time.perf_counter()

        # ── EEG recording ─────────────────────────────────────────────────────
        if running_stim and xdf_writer is not None and eeg_inlet is not None:
            chunk, timestamps = eeg_inlet.pull_chunk(timeout=0.0)
            if chunk:
                import numpy as np
                xdf_writer.write_eeg_chunk(np.array(chunk), np.array(timestamps))

        # ── Phase and markers ─────────────────────────────────────────────────
        freq = current_freq or (calib_freqs[calib_freq_idx - 1] if (in_calibration and calib_freq_idx > 0) else 0.0)
        phase = 0
        if freq and running_stim:
            stim_now = time.perf_counter() - t_stim
            phase    = int(stim_now * freq * 2) % 2
            if phase == 0 and prev_phase != 0:
                marker_outlet.push_sample([float(freq)])
                if xdf_writer is not None:
                    xdf_writer.write_marker(float(freq), time.perf_counter())
            prev_phase = phase

        # ── EMG indicator ──────────────────────────────────────────────────────
        if emg_inlet is not None:
            s, _ = emg_inlet.pull_sample(timeout=0.0)
            if s is not None:
                emg_indicator.update(s[0])

        # ── Draw ───────────────────────────────────────────────────────────────
        screen.fill(BG_COLOR)
        pygame.draw.rect(screen, STATUS_BG, (0, 0, SCREEN_W, STATUS_H))

        if freq:
            if running_stim:
                draw_checkerboard(screen, stim_rect, phase)
            else:
                draw_checkerboard_idle(screen, stim_rect)
            bw = BORDER_PX * 2
            br = pygame.Rect(stim_rect.x - bw, stim_rect.y - bw,
                             stim_rect.w + bw * 2, stim_rect.h + bw * 2)
            pygame.draw.rect(screen, FREQ_COLOR, br, bw)
            freq_lbl = font_md.render(f"{freq} Hz", True, FREQ_COLOR)
            screen.blit(freq_lbl, (stim_rect.centerx - freq_lbl.get_width() // 2,
                                    stim_rect.y - freq_lbl.get_height() - 6))

        # Status bar
        bar_mid = STATUS_H // 2
        mode_lbl = font_md.render("TRAIN MODE", True, (255, 200, 60))
        screen.blit(mode_lbl, (16, bar_mid - mode_lbl.get_height() // 2))

        if running_stim:
            msg = f"Recording {freq} Hz — SPACE to stop & save"
            col = (80, 255, 80)
        elif in_calibration:
            msg = "CALIBRATING"
            col = (255, 200, 60)
        else:
            msg = "SPACE = start stimulus  |  C = calibrate  |  ESC = quit"
            col = DIM_COLOR
        mid_lbl = font_sm.render(msg, True, col)
        screen.blit(mid_lbl, (SCREEN_W // 2 - mid_lbl.get_width() // 2,
                               bar_mid - mid_lbl.get_height() // 2))

        emg_indicator.draw(screen)
        pygame.display.flip()
        clock.tick(TARGET_FPS)


if __name__ == "__main__":
    main()
