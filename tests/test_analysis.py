"""Tests for spectral feature extraction helpers."""

from __future__ import annotations

import unittest

import numpy as np

from spectral_ids.analysis import _orientation_invariant_sign_flips


class AnalysisHelperTests(unittest.TestCase):
    def test_sign_flip_count_is_global_orientation_invariant(self):
        baseline = np.array([False, False, False, True])
        current = np.array([True, True, True, False])

        self.assertEqual(_orientation_invariant_sign_flips(baseline, current), 0)

    def test_sign_flip_count_uses_smaller_global_orientation(self):
        baseline = np.array([False, False, False, True])
        current = np.array([True, True, False, False])

        self.assertEqual(_orientation_invariant_sign_flips(baseline, current), 1)

    def test_sign_flip_count_requires_matching_shapes(self):
        with self.assertRaises(ValueError):
            _orientation_invariant_sign_flips(
                np.array([False]),
                np.array([False, True]),
            )


if __name__ == "__main__":
    unittest.main()
