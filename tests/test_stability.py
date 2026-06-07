"""Unit tests for intact stability computations."""

import sys
import os
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.stability.intact import compute_intact_stability
from core.stability.gz_curve import compute_gz_curve


class TestStabilityRectangularBarge(unittest.TestCase):
    """Rectangular barge: L=100, B=20 (half-breadth=10), T=5.

    Analytical values:
        Volume = 10 000 m³
        KB = T/2 = 2.5 m
        IT = (2/3) × ∫₀¹⁰⁰ 10³ dx = (2/3) × 1000 × 100 = 66 666.67 m⁴
        BM = IT / V = 66 666.67 / 10 000 = 6.667 m
        With KG = 3.0: GM = 2.5 + 6.667 − 3.0 = 6.167 m
    """

    def setUp(self):
        self.stations = np.linspace(0, 100, 11)
        self.waterlines = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.offsets = np.full((11, 6), 10.0)
        self.result = compute_intact_stability(
            self.stations, self.waterlines, self.offsets,
            draft=5.0, kg=3.0,
        )

    def test_kb(self):
        self.assertAlmostEqual(self.result['kb_m'], 2.5, places=1)

    def test_bm(self):
        self.assertAlmostEqual(self.result['bm_m'], 6.667, places=0)

    def test_gm(self):
        expected_gm = 2.5 + 6.667 - 3.0
        self.assertAlmostEqual(self.result['gm_m'], expected_gm, places=0)

    def test_volume(self):
        self.assertAlmostEqual(self.result['volume_m3'], 10000.0, places=0)

    def test_lcb_at_midship(self):
        """LCB should be at midship (50 m) for a symmetric barge."""
        self.assertAlmostEqual(self.result['lcb_m'], 50.0, places=0)


class TestGZCurve(unittest.TestCase):
    """GZ curve for the rectangular barge."""

    def setUp(self):
        stations = np.linspace(0, 100, 11)
        waterlines = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        offsets = np.full((11, 6), 10.0)
        self.gz_data = compute_gz_curve(
            stations, waterlines, offsets,
            draft=5.0, kg=3.0,
            heel_angles_deg=np.arange(0, 91, 10, dtype=np.float64),
        )

    def test_gz_at_zero_heel(self):
        """GZ should be 0 at 0° heel."""
        self.assertAlmostEqual(self.gz_data['gz_m'][0], 0.0, places=10)

    def test_positive_gm(self):
        """GM must be positive for a stable vessel."""
        self.assertGreater(self.gz_data['gm_m'], 0)

    def test_max_gz_positive(self):
        """Maximum GZ should be positive."""
        self.assertGreater(self.gz_data['max_gz_m'], 0)


if __name__ == '__main__':
    unittest.main()
