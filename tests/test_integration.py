"""Unit tests for numerical integration routines."""

import sys
import os
import unittest
import numpy as np

# Ensure project root is on the path for standalone execution
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.numerics.integration import (
    trapezoidal_nonuniform,
    simpsons_nonuniform,
    integrate_with_error,
    moment_integral,
)

class TestTrapezoidalNonuniform(unittest.TestCase):
    def test_linear_exact(self):
        """Exact for linear functions regardless of spacing."""
        x = np.array([0.0, 0.5, 1.5, 3.0, 4.0])
        y = 2.0 * x + 1.0
        self.assertAlmostEqual(trapezoidal_nonuniform(y, x), 20.0, places=10)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            trapezoidal_nonuniform(np.array([1, 2, 3.0]), np.array([0, 1.0]))

class TestSimpsonsNonuniform(unittest.TestCase):
    def test_quadratic_exact_uniform(self):
        x = np.linspace(0, 4, 5)
        y = x ** 2
        self.assertAlmostEqual(simpsons_nonuniform(y, x), 64.0 / 3.0, places=10)

    def test_cubic_exact_uniform(self):
        x = np.linspace(0, 4, 5)
        y = x ** 3
        self.assertAlmostEqual(simpsons_nonuniform(y, x), 64.0, places=10)

    def test_four_points_38_rule(self):
        x = np.linspace(0, 3, 4)
        y = x ** 2
        self.assertAlmostEqual(simpsons_nonuniform(y, x), 9.0, places=10)

    def test_six_points_mixed(self):
        x = np.linspace(0, 5, 6)
        y = x ** 2
        self.assertAlmostEqual(simpsons_nonuniform(y, x), 125.0 / 3.0, places=8)

    def test_fallback_nonuniform(self):
        """When spacing is highly erratic, Simpson's non-uniform falls back to trapezoidal."""
        x = np.array([0.0, 0.5, 3.0, 4.0]) # completely totally uniform
        y = x ** 2
        # For non-uniform, it effectively calculates trapezoidal chunks where tolerance fails
        trap = trapezoidal_nonuniform(y, x)
        simp = simpsons_nonuniform(y, x)
        self.assertAlmostEqual(simp, trap, places=10)

class TestErrorTracking(unittest.TestCase):
    def test_error_tracking(self):
        x = np.linspace(0, 4, 5)
        y = x ** 2
        # exact simpson is 64/3. Trap underestimates slightly.
        val, dev, warns = integrate_with_error(y, x, tol=1e-6)
        self.assertAlmostEqual(val, 64./3., places=10)
        self.assertTrue(len(warns) > 0) # Trap = 22.0, Simp = 21.333, diff is ~0.666 > 1e-6!

class TestMomentIntegral(unittest.TestCase):
    def test_first_moment(self):
        x = np.linspace(0, 4, 5)
        y = np.ones_like(x)
        self.assertAlmostEqual(moment_integral(y, x, power=1), 8.0, places=10)

if __name__ == '__main__':
    unittest.main()
