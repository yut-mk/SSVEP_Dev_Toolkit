#!/usr/bin/env python3
"""
CLASSIFY mode GUI — live stimulus grid with prediction highlight.

Displays all trained frequencies as flickering stimuli.
The top-predicted stimulus gets a bold highlight box (updated each stride).
C key triggers the calibration overlay.

Usage (launched by cli.py → modes/classify.py):
    python -m ssvep_toolkit.gui.classify_screen --model <pkl> [options]
"""

from __future__ import annotations

import argparse
import sys
import time

import pygame

from ssvep_toolkit.defaults import (
    CALIB_BREAK_SEC, CALIB_SEC_PER_FREQ,
    LSL_EMG_STREAM,
    SCREEN_H, SCREEN_W, TARGET_FPS,
)
from ssvep_toolkit.gui.emg_indicator import EMGIndicator
from ssvep_toolkit.gui.stimuli import (
    BG_COLOR, DIM_COLOR, STATUS_BG, STATUS_H, TEXT_COLOR,
    STIM_PX, BORDER_PX,
    draw_checkerboard, draw_checkerboard_idle, draw_stimulus_box,
    make_stim_rects,
)
from ssvep_toolkit.io.lsl_streams import (
    make_marker_outlet, resolve_emg_inlet, resolve_prediction_inlet,
)
from ssvep_toolkit.io.markers import (
    CALIB_DONE, CALIB_START, EXP_START, EXP_STOP,
    encode_calib_cue,
)

FREQ_COLORS = [
    (255, 165,   0),
    ( 80, 160, 255),
    (210,  80, 255),
    (100, 220, 100),
    (255,  80,  80),
    ( 80, 220, 220),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequencies",     required=True,
                        help="Comma-separated Hz values")
    parser.add_argument("--emg-stream-name", default=LSL_EMG_STREAM)
    parser.add_argument("--calibration-weight",        type=float, default=0.3)
    parser.add_argument("--calibration-sec-per-freq",  type=float, default=CALIB_SEC_PER_FREQ)
    parser.add_argument("--calibration-break-sec",     type=float, default=CALIB_BREAK_SEC)
    args = parser.parse_args()

    freqs = [float(f) for f in args.frequencies.split(",")]
    _run(freqs, args)


def _run(freqs: list[float], args: argparse.Namespace) -> None:
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("SSVEP Toolkit — CLASSIFY")
    clock = pygame.time.Clock()

    font_lg = pygame.font.SysFont("Arial", 28, bold=True)
    font_md = pygame.font.SysFont("Arial", 22)
    font_sm = pygame.font.SysFont("Arial", 14)

    marker_outlet = make_marker_outlet("classify")
    pred_inlet    = resolve_prediction_inlet(timeout=3.0)
    emg_inlet     = resolve_emg_inlet(args.emg_stream_name, timeout=1.0)
    emg_indicator = EMGIndicator(SCREEN_W, font_md)

    if pred_inlet is None:
        print("[classify] WARNING: No SSVEPPredictions stream — highlight will not update.")

    n = len(freqs)
    stim_rects, stim_cx = make_stim_rects(freqs, SCREEN_W, SCREEN_H)
    colors = [FREQ_COLORS[i % len(FREQ_COLORS)] for i in range(n)]

    # State
    running_stim   = False
    t_stim         = time.perf_counter()
    prev_phases    = [0] * n
    highlighted    = -1   # index of currently top-predicted stimulus

    in_calibration = False
    calib_freq_idx = 0
    calib_t        = 0.0
    CALIB_SEC      = args.calibration_sec_per_freq
    CALIB_BREAK    = args.calibration_break_sec

    def start_stim() -> None:
        nonlocal running_stim, t_stim, prev_phases
        running_stim = True
        t_stim       = time.perf_counter()
        prev_phases  = [0] * n
        marker_outlet.push_sample([float(EXP_START)])

    def stop_stim() -> None:
        nonlocal running_stim
        running_stim = False
        marker_outlet.push_sample([float(EXP_STOP)])

    # Start stimulus immediately in classify mode
    start_stim()

    while True:
        now = time.perf_counter()

        # ── Events ───────────────────────────────────────────────────────────
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    stop_stim()
                    pygame.quit(); sys.exit()

                if ev.key == pygame.K_SPACE and not in_calibration:
                    if running_stim:
                        stop_stim()
                    else:
                        start_stim()

                if ev.key == pygame.K_c and not in_calibration:
                    in_calibration = True
                    calib_freq_idx = 0
                    calib_t        = time.perf_counter()
                    marker_outlet.push_sample([float(CALIB_START)])
                    marker_outlet.push_sample([encode_calib_cue(freqs[0])])
                    if not running_stim:
                        start_stim()

        # ── Calibration state machine ─────────────────────────────────────────
        if in_calibration:
            elapsed  = now - calib_t
            on_break = not running_stim and calib_freq_idx < n
            if on_break:
                if elapsed >= CALIB_BREAK:
                    start_stim()
                    marker_outlet.push_sample([encode_calib_cue(freqs[calib_freq_idx])])
                    calib_t = now
            else:
                if elapsed >= CALIB_SEC:
                    calib_freq_idx += 1
                    if calib_freq_idx >= n:
                        stop_stim()
                        marker_outlet.push_sample([float(CALIB_DONE)])
                        in_calibration = False
                        calib_freq_idx = 0
                        start_stim()
                    else:
                        stop_stim()
                        calib_t = now

        # ── Phase computation ─────────────────────────────────────────────────
        stim_now = now - t_stim
        phases   = []
        for i, freq in enumerate(freqs):
            phase = int(stim_now * freq * 2) % 2
            phases.append(phase)
            if running_stim and phase == 0 and prev_phases[i] != 0:
                marker_outlet.push_sample([float(freq)])
        if running_stim:
            prev_phases = phases[:]

        # ── Poll prediction ───────────────────────────────────────────────────
        if pred_inlet is not None:
            s, _ = pred_inlet.pull_sample(timeout=0.0)
            if s is not None:
                pf = float(s[0])
                if pf in freqs:
                    highlighted = freqs.index(pf)

        # ── EMG indicator ──────────────────────────────────────────────────────
        if emg_inlet is not None:
            s, _ = emg_inlet.pull_sample(timeout=0.0)
            if s is not None:
                emg_indicator.update(s[0])

        # ── Draw ──────────────────────────────────────────────────────────────
        screen.fill(BG_COLOR)
        pygame.draw.rect(screen, STATUS_BG, (0, 0, SCREEN_W, STATUS_H))

        for i, (rect, freq, color, phase) in enumerate(
            zip(stim_rects, freqs, colors, phases)
        ):
            is_hi = (i == highlighted)
            draw_stimulus_box(
                surface=screen, rect=rect, phase=phase,
                running=running_stim, color=color, freq=freq,
                font=font_md, is_highlighted=is_hi,
            )

        # Calibration overlay bar
        bar_x = stim_rects[0].x
        bar_w = stim_rects[-1].right - bar_x
        bar_y = min(r.y for r in stim_rects) - 30
        bar_h = 12
        if in_calibration:
            elapsed  = now - calib_t
            on_break = not running_stim and calib_freq_idx < n
            if on_break:
                fill  = min(1.0, elapsed / CALIB_BREAK)
                label = f"Break — next freq in {max(0.0, CALIB_BREAK - elapsed):.0f}s"
                col   = DIM_COLOR
            else:
                fill  = min(1.0, elapsed / CALIB_SEC)
                fi    = min(calib_freq_idx, n - 1)
                label = f"Calibrating {fi+1}/{n}  —  {max(0.0, CALIB_SEC - elapsed):.1f}s left"
                col   = colors[fi]
            pygame.draw.rect(screen, (50, 50, 60), (bar_x, bar_y, bar_w, bar_h), border_radius=4)
            pygame.draw.rect(screen, col, (bar_x, bar_y, int(bar_w * fill), bar_h), border_radius=4)
            lbl = font_sm.render(label, True, col)
            screen.blit(lbl, (bar_x + bar_w // 2 - lbl.get_width() // 2,
                               bar_y - lbl.get_height() - 2))

        # Status bar
        bar_mid = STATUS_H // 2
        mode_lbl = font_md.render("CLASSIFY MODE", True, (120, 255, 160))
        screen.blit(mode_lbl, (16, bar_mid - mode_lbl.get_height() // 2))

        if in_calibration:
            hint = "CALIBRATING…"
            col  = (255, 200, 60)
        elif running_stim:
            hint = "Running — C=calibrate  SPACE=pause  ESC=quit"
            col  = DIM_COLOR
        else:
            hint = "Paused — SPACE=resume  C=calibrate  ESC=quit"
            col  = DIM_COLOR
        hint_lbl = font_sm.render(hint, True, col)
        screen.blit(hint_lbl, (SCREEN_W // 2 - hint_lbl.get_width() // 2,
                                bar_mid - hint_lbl.get_height() // 2))

        emg_indicator.draw(screen)
        pygame.display.flip()
        clock.tick(TARGET_FPS)


if __name__ == "__main__":
    main()
