"""EMG L/R indicator widget — small fixed-corner box showing clench state."""

from __future__ import annotations

import pygame


_BOX_W    = 80
_BOX_H    = 36
_MARGIN   = 10
_BG       = (30, 30, 44)
_ACTIVE_L = (80, 200, 255)
_ACTIVE_R = (255, 140, 80)
_INACTIVE = (60, 60, 80)


class EMGIndicator:
    """
    Small two-panel L/R indicator shown in the top-right corner.

    Parameters
    ----------
    screen_w : Total screen width (used to compute position).
    """

    def __init__(self, screen_w: int, font: pygame.font.Font) -> None:
        self._rect = pygame.Rect(
            screen_w - _BOX_W - _MARGIN,
            _MARGIN,
            _BOX_W,
            _BOX_H,
        )
        self._font  = font
        self._value = 0  # -1 / 0 / +1

    def update(self, value: float) -> None:
        """Set current EMG state.  -1 = left, 0 = none, +1 = right."""
        self._value = int(value)

    def draw(self, surface: pygame.Surface) -> None:
        """Render the indicator onto *surface*."""
        r = self._rect
        half_w = r.width // 2

        l_rect = pygame.Rect(r.x,          r.y, half_w,     r.height)
        r_rect = pygame.Rect(r.x + half_w, r.y, r.width - half_w, r.height)

        l_col = _ACTIVE_L if self._value == -1 else _INACTIVE
        r_col = _ACTIVE_R if self._value ==  1 else _INACTIVE

        pygame.draw.rect(surface, l_col, l_rect, border_top_left_radius=4,
                         border_bottom_left_radius=4)
        pygame.draw.rect(surface, r_col, r_rect, border_top_right_radius=4,
                         border_bottom_right_radius=4)
        pygame.draw.rect(surface, (50, 50, 70), r, 1, border_radius=4)

        for text, rect, active in [("L", l_rect, self._value == -1),
                                    ("R", r_rect, self._value ==  1)]:
            col  = (255, 255, 255) if active else (120, 120, 140)
            surf = self._font.render(text, True, col)
            surface.blit(surf, (
                rect.centerx - surf.get_width()  // 2,
                rect.centery - surf.get_height() // 2,
            ))
