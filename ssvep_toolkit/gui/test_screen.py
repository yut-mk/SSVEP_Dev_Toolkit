#!/usr/bin/env python3
"""
TEST mode GUI — displays LOFO cross-validation results.

Launched by modes/test.py after the LOFO run completes.
Shows per-frequency accuracy, confusion matrix, and ITR.

Usage (launched by cli.py → modes/test.py):
    python -m ssvep_toolkit.gui.test_screen --results-json <path>
"""

from __future__ import annotations

import argparse
import json
import sys

import pygame

from ssvep_toolkit.gui.stimuli import (
    BG_COLOR, DIM_COLOR, STATUS_BG, STATUS_H, TEXT_COLOR,
)
from ssvep_toolkit.defaults import SCREEN_H, SCREEN_W


FREQ_COLORS = [
    (255, 165,   0),
    ( 80, 160, 255),
    (210,  80, 255),
    (100, 220, 100),
    (255,  80,  80),
    (80,  220, 220),
]


def run(results: dict) -> None:
    """
    Display LOFO results in a pygame window.

    Parameters
    ----------
    results : dict with keys:
        freqs         : list of float
        per_freq_acc  : dict {freq_str: pooled_acc_pct}
        mean_acc      : float
        std_acc       : float
        itr_bits_min  : float
        csv_path      : str or None
    """
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("SSVEP Toolkit — TEST results")
    clock  = pygame.time.Clock()

    font_xl = pygame.font.SysFont("Arial", 64, bold=True)
    font_lg = pygame.font.SysFont("Arial", 32, bold=True)
    font_md = pygame.font.SysFont("Arial", 22)
    font_sm = pygame.font.SysFont("Arial", 14)

    freqs       = results["freqs"]
    per_freq    = results["per_freq_acc"]
    mean_acc    = results["mean_acc"]
    std_acc     = results["std_acc"]
    itr         = results["itr_bits_min"]
    csv_path    = results.get("csv_path")

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit(); return
            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    pygame.quit(); return

        screen.fill(BG_COLOR)
        pygame.draw.rect(screen, STATUS_BG, (0, 0, SCREEN_W, STATUS_H))

        # Status bar
        bar_mid = STATUS_H // 2
        lbl = font_md.render("TEST MODE — LOFO Results", True, (100, 200, 255))
        screen.blit(lbl, (16, bar_mid - lbl.get_height() // 2))
        esc = font_sm.render("ESC = quit", True, DIM_COLOR)
        screen.blit(esc, (SCREEN_W - esc.get_width() - 14,
                           bar_mid - esc.get_height() // 2))

        y = STATUS_H + 40

        # Overall accuracy
        oa_txt = font_xl.render(
            f"{mean_acc:.1f}% ± {std_acc:.1f}%", True, (100, 255, 100))
        screen.blit(oa_txt, (SCREEN_W // 2 - oa_txt.get_width() // 2, y))
        y += oa_txt.get_height() + 8

        oa_lbl = font_md.render("Overall accuracy (LOFO mean ± std)", True, DIM_COLOR)
        screen.blit(oa_lbl, (SCREEN_W // 2 - oa_lbl.get_width() // 2, y))
        y += oa_lbl.get_height() + 24

        # ITR
        itr_txt = font_lg.render(f"ITR: {itr:.1f} bits/min", True, (255, 220, 80))
        screen.blit(itr_txt, (SCREEN_W // 2 - itr_txt.get_width() // 2, y))
        y += itr_txt.get_height() + 32

        # Per-frequency breakdown
        bar_max_w = 400
        row_h     = 44
        col_x     = SCREEN_W // 2 - bar_max_w // 2 - 80

        for fi, freq in enumerate(freqs):
            col  = FREQ_COLORS[fi % len(FREQ_COLORS)]
            acc  = per_freq.get(str(freq), per_freq.get(freq, 0.0))
            fill = int(bar_max_w * acc / 100)

            # Frequency label
            fl = font_md.render(f"{freq} Hz", True, col)
            screen.blit(fl, (col_x, y + row_h // 2 - fl.get_height() // 2))

            # Bar
            bx = col_x + 90
            pygame.draw.rect(screen, (40, 40, 55), (bx, y + 10, bar_max_w, row_h - 20),
                             border_radius=4)
            if fill > 0:
                pygame.draw.rect(screen, col, (bx, y + 10, fill, row_h - 20),
                                 border_radius=4)

            # Percentage
            pct = font_md.render(f"{acc:.1f}%", True, col)
            screen.blit(pct, (bx + bar_max_w + 12, y + row_h // 2 - pct.get_height() // 2))

            y += row_h

        y += 20
        if csv_path:
            saved = font_sm.render(f"Results saved: {csv_path}", True, DIM_COLOR)
            screen.blit(saved, (SCREEN_W // 2 - saved.get_width() // 2, y))

        pygame.display.flip()
        clock.tick(60)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", required=True)
    args = parser.parse_args()
    with open(args.results_json) as f:
        results = json.load(f)
    run(results)


if __name__ == "__main__":
    main()
