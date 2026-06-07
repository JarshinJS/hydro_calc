"""Unit tests for displacement computation using a rectangular barge."""

import sys
import os
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.hydrostatics.displacement import compute_displacement


class TestDisplacementRectangularBarge(unittest.TestCase):
    """Rectangular barge: L=100 m, B=20 m (half-breadth=10 m), T=5 m.

    Analytical values:
        Volume = L × B × T = 100 × 20 × 5 = 10 000 m³
        Displacement = 1.025 × 10 000 = 10 250 tonnes
    """

    def setUp(self):
        self.stations = np.linspace(0, 100, 11)
        self.waterlines = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.offsets = np.full((11, 6), 10.0)

    def test_volume(self):
        result = compute_displacement(
            self.stations, self.waterlines, self.offsets, draft=5.0
        )
        self.assertAlmostEqual(result['volume_m3'], 10000.0, places=0)

    def test_displacement(self):
        result = compute_displacement(
            self.stations, self.waterlines, self.offsets, draft=5.0
        )
        self.assertAlmostEqual(
            result['displacement_tonnes'], 10250.0, places=0
        )

    def test_half_draft_volume(self):
        """At half draft (2.5 m) the volume should be half: 5 000 m³."""
        result = compute_displacement(
            self.stations, self.waterlines, self.offsets, draft=2.5
        )
        self.assertAlmostEqual(result['volume_m3'], 5000.0, places=0)

    def test_sectional_areas_shape(self):
        result = compute_displacement(
            self.stations, self.waterlines, self.offsets, draft=5.0
        )
        self.assertEqual(len(result['sectional_areas']), 11)


class TestDisplacementTriangularSection(unittest.TestCase):
    """Triangular section: half-breadth varies linearly from 0 at keel to B/2 at WL.

    At station i: y(z) = (B/2) × z / T = 10 × z / 5 = 2z
    Sectional area = 2 × ∫₀⁵ 2z dz = 2 × z² |₀⁵ = 50 m²
    Volume ≈ 50 × 100 = 5 000 m³
    """

    def setUp(self):
        self.stations = np.linspace(0, 100, 11)
        self.waterlines = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        # Half-breadth increases linearly with waterline
        self.offsets = np.zeros((11, 6))
        for j, wl in enumerate(self.waterlines):
            self.offsets[:, j] = 2.0 * wl  # y = 2z → y(5)=10 m half-breadth

    def test_volume(self):
        result = compute_displacement(
            self.stations, self.waterlines, self.offsets, draft=5.0
        )
        self.assertAlmostEqual(result['volume_m3'], 5000.0, places=0)


if __name__ == '__main__':
    unittest.main()
