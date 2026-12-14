"""Softmax-blended calibration score fusion."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _softmax(x: NDArray) -> NDArray:
    e = np.exp(x - x.max())
    return e / e.sum()


def blend_scores(
    base_scores: NDArray,
    calib_scores: NDArray,
    weight: float,
) -> NDArray:
    """
    Combine base model and calibration model scores via softmax blending.

    Both score vectors are softmax-normalised before blending so that
    differences in raw score magnitude between models don't let one
    class dominate.

    Parameters
    ----------
    base_scores  : (K,) raw FBTRCA fused scores from the base model.
    calib_scores : (K,) raw FBTRCA fused scores from the calib model.
    weight       : Fraction assigned to the calibration model (0.0–1.0).
                   Default in production is 0.3.

    Returns
    -------
    fused : (K,) blended probability-like scores, sums to 1.
    """
    return (1.0 - weight) * _softmax(base_scores) + weight * _softmax(calib_scores)
