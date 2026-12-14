"""Flickering checkerboard stimulus drawing utilities."""

from __future__ import annotations

import math

import pygame

from ssvep_toolkit.defaults import CHECKER_PX, STIM_PX

BG_COLOR   = (18,  18,  28)
STATUS_BG  = (28,  28,  42)
TEXT_COLOR = (220, 220, 220)
DIM_COLOR  = (90,  90, 100)
STATUS_H   = 50
BORDER_PX  = 5
STIM_GAP   = 300


def draw_checkerboard(surface: pygame.Surface, rect: pygame.Rect, phase: int) -> None:
    """Draw a flickering black-and-white checkerboard inside *rect*."""
    x0, y0, w, h = rect.x, rect.y, rect.width, rect.height
    rows = math.ceil(h / CHECKER_PX)
    cols = math.ceil(w / CHECKER_PX)
    for r in range(rows):
        for c in range(cols):
            px = x0 + c * CHECKER_PX
            py = y0 + r * CHECKER_PX
            pw = min(CHECKER_PX, x0 + w - px)
            ph = min(CHECKER_PX, y0 + h - py)
            if pw <= 0 or ph <= 0:
                continue
            white = (r + c + phase) % 2 == 0
            pygame.draw.rect(surface, (255, 255, 255) if white else (0, 0, 0),
                             (px, py, pw, ph))


def draw_checkerboard_idle(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Draw a dim grey static checkerboard (stimulus not running)."""
    x0, y0, w, h = rect.x, rect.y, rect.width, rect.height
    rows = math.ceil(h / CHECKER_PX)
    cols = math.ceil(w / CHECKER_PX)
    for r in range(rows):
        for c in range(cols):
            px = x0 + c * CHECKER_PX
            py = y0 + r * CHECKER_PX
            pw = min(CHECKER_PX, x0 + w - px)
            ph = min(CHECKER_PX, y0 + h - py)
            if pw <= 0 or ph <= 0:
                continue
            col = (70, 70, 80) if (r + c) % 2 == 0 else (45, 45, 55)
            pygame.draw.rect(surface, col, (px, py, pw, ph))


def make_stim_rects(
    frequencies: list[float],
    screen_w: int,
    screen_h: int,
    stim_size: int = STIM_PX,
    gap: int = STIM_GAP,
) -> tuple[list[pygame.Rect], list[int]]:
    """
    Compute stimulus box rects and their centre-x positions.

    Returns
    -------
    stim_rects : list of pygame.Rect, one per frequency
    stim_cx    : list of int x-centres
    """
    n       = len(frequencies)
    total_w = n * stim_size + (n - 1) * gap
    x_start = (screen_w - total_w) // 2 + stim_size // 2
    stim_cx = [x_start + i * (stim_size + gap) for i in range(n)]
    stim_cy = screen_h // 2
    rects   = [
        pygame.Rect(cx - stim_size // 2, stim_cy - stim_size // 2, stim_size, stim_size)
        for cx in stim_cx
    ]
    return rects, stim_cx


def draw_stimulus_box(
    surface: pygame.Surface,
    rect: pygame.Rect,
    phase: int,
    running: bool,
    color: tuple[int, int, int],
    freq: float,
    font: pygame.font.Font,
    is_highlighted: bool = False,
    border_px: int = BORDER_PX,
) -> None:
    """
    Draw one stimulus box: checkerboard + border + frequency label.
    A double-width white box is drawn around the highlighted (top-predicted) stimulus.
    """
    if running:
        draw_checkerboard(surface, rect, phase)
    else:
        draw_checkerboard_idle(surface, rect)

    bw        = border_px * 2 if is_highlighted else border_px
    bord_rect = pygame.Rect(rect.x - bw, rect.y - bw,
                             rect.w + bw * 2, rect.h + bw * 2)
    pygame.draw.rect(surface, color, bord_rect, bw)

    if is_highlighted:
        gr = pygame.Rect(bord_rect.x - 4, bord_rect.y - 4,
                          bord_rect.w + 8, bord_rect.h + 8)
        pygame.draw.rect(surface, (255, 255, 255), gr, 3)
        arrow = font.render("▼ LOOK HERE ▼", True, color)
        surface.blit(arrow, (rect.centerx - arrow.get_width() // 2,
                              rect.y - arrow.get_height() - 30))

    freq_txt = font.render(f"{freq} Hz", True, color)
    surface.blit(freq_txt, (
        rect.centerx - freq_txt.get_width() // 2,
        rect.y - freq_txt.get_height() - 4,
    ))
