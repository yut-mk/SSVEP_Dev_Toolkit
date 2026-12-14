"""
Regression test: softmax-blended calibration scores.

Verifies that ssvep_toolkit.core.calibration.blend_scores produces
output identical to the inline implementation in the original live_pipeline.py.
This test catches any refactor that accidentally changes the blending logic.
"""

import numpy as np
import pytest

from ssvep_toolkit.core.calibration import blend_scores, _softmax


def _reference_blend(base_scores, calib_scores, weight):
    """Verbatim copy of the blending logic from the original live_pipeline.py."""
    def _softmax_ref(x):
        e = np.exp(x - x.max())
        return e / e.sum()
    return (1 - weight) * _softmax_ref(base_scores) + weight * _softmax_ref(calib_scores)


class TestSoftmax:
    def test_sums_to_one(self):
        x = np.array([1.0, 2.0, 3.0])
        assert abs(_softmax(x).sum() - 1.0) < 1e-9

    def test_numerically_stable_large_values(self):
        x = np.array([1000.0, 1001.0, 999.0])
        result = _softmax(x)
        assert np.all(np.isfinite(result))
        assert abs(result.sum() - 1.0) < 1e-9

    def test_uniform_input(self):
        x = np.zeros(4)
        expected = np.full(4, 0.25)
        np.testing.assert_allclose(_softmax(x), expected, atol=1e-9)


class TestBlendScores:
    @pytest.mark.parametrize("weight", [0.0, 0.1, 0.3, 0.5, 0.9, 1.0])
    def test_matches_reference(self, weight):
        rng = np.random.default_rng(42)
        base  = rng.standard_normal(5)
        calib = rng.standard_normal(5)
        expected = _reference_blend(base, calib, weight)
        actual   = blend_scores(base, calib, weight)
        np.testing.assert_allclose(actual, expected, atol=1e-12,
                                   err_msg=f"Mismatch at weight={weight}")

    def test_weight_zero_equals_base_softmax(self):
        base  = np.array([1.0, 2.0, 3.0])
        calib = np.array([3.0, 2.0, 1.0])
        result = blend_scores(base, calib, weight=0.0)
        np.testing.assert_allclose(result, _softmax(base), atol=1e-12)

    def test_weight_one_equals_calib_softmax(self):
        base  = np.array([1.0, 2.0, 3.0])
        calib = np.array([3.0, 2.0, 1.0])
        result = blend_scores(base, calib, weight=1.0)
        np.testing.assert_allclose(result, _softmax(calib), atol=1e-12)

    def test_output_sums_to_one(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            b = rng.standard_normal(3)
            c = rng.standard_normal(3)
            w = float(rng.uniform(0, 1))
            assert abs(blend_scores(b, c, w).sum() - 1.0) < 1e-9

    def test_argmax_changes_with_weight(self):
        # Base strongly prefers class 0; calib strongly prefers class 2.
        base  = np.array([10.0,  0.0, -5.0])
        calib = np.array([-5.0,  0.0, 10.0])
        # At weight=0 (base only), class 0 wins
        assert np.argmax(blend_scores(base, calib, 0.0)) == 0
        # At weight=1 (calib only), class 2 wins
        assert np.argmax(blend_scores(base, calib, 1.0)) == 2
