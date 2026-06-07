"""
Numerical integration methods for hydrostatic calculations — upgraded engine.

METHODOLOGY (for submission report):
======================================
We implement two principal rules from classical numerical analysis:

1. COMPOSITE SIMPSON'S 1/3 RULE
   For N intervals (N+1 points) with uniform spacing h:
       ∫ f dx ≈ (h/3) [f₀ + 4f₁ + 2f₂ + 4f₃ + … + 4f_{N-1} + f_N]
   Requires even N. Truncation error O(h⁴) — far more accurate than Trapezoidal.

2. SIMPSON'S 3/8 RULE (tail correction for odd-interval blocks)
   For exactly 3 intervals (4 points) with uniform spacing h:
       ∫ f dx ≈ (3h/8) [f₀ + 3f₁ + 3f₂ + f₃]
   Truncation error O(h⁴). Used to handle the 3-interval remainder when
   the total interval count is odd (since 1/3 rule requires even N).

3. TRAPEZOIDAL RULE (non-uniform spacing fallback)
   ∫ f dx ≈ Σ (xᵢ₊₁ - xᵢ)(fᵢ + fᵢ₊₁)/2
   Truncation error O(h²). Used when spacing is non-uniform, or as a
   cross-validation reference against Simpson's results.

COMPOSITE STRATEGY:
   For each integration call, the `simpsons_composite` function detects
   uniform-spacing blocks and applies Simpson's 1/3, with a 3/8 tail where
   needed, then falls back to Trapezoidal for any non-uniform residual.
   This matches the tabulated Simpson's rule approach taught in naval architecture
   (Muckle, 1975; Barras, 2004) and used in commercial hydrostatics software.

CROSS-VALIDATION:
   `integrate_with_error` runs both Trapezoidal and Simpson's and reports the
   absolute deviation as an integration quality metric.  Deviations >0.1% of
   the Simpson's result trigger a diagnostic warning.

Units note: all inputs are assumed to be in SI units (metres, metres², etc.)
"""

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Trapezoidal Rule (general non-uniform spacing)
# ---------------------------------------------------------------------------

def trapezoidal_nonuniform(y: NDArray[np.float64], x: NDArray[np.float64]) -> float:
    """Generalised trapezoidal rule for non-uniform spacing.

    Formula:   ∫ f(x) dx  ≈  Σᵢ (xᵢ₊₁ − xᵢ)(fᵢ + fᵢ₊₁) / 2

    Truncation error: O(h²) per interval.  Suitable as a cross-check or
    when spacing is genuinely non-uniform and Simpson's cannot be applied.

    Parameters
    ----------
    y : array_like, shape (n,)
        Function values at the tabulated points.
    x : array_like, shape (n,)
        Corresponding x-coordinates (must be sorted ascending).

    Returns
    -------
    float
        Numerical estimate of the definite integral.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)

    if len(y) != len(x):
        raise ValueError("y and x arrays must have the same length.")
    if len(y) < 2:
        return 0.0

    dx = np.diff(x)
    return float(np.sum(0.5 * dx * (y[:-1] + y[1:])))


# ---------------------------------------------------------------------------
# Composite Simpson's Rule (uniform-spacing detection + 3/8 tail)
# ---------------------------------------------------------------------------

def simpsons_composite(y: NDArray[np.float64], x: NDArray[np.float64],
                       tol: float = 1e-6) -> float:
    """Composite Simpson's 1/3 + 3/8 rule with non-uniform spacing fallback.

    Algorithm (for each contiguous block of uniform-spaced intervals):
      - Even interval count  → Pure 1/3 rule, error O(h⁵) per pair
      - Odd interval count ≥ 3 → 1/3 rule for first (N-3) intervals,
                                  3/8 rule for the final 3 intervals
      - Single interval       → Trapezoidal fallback for that segment

    Non-uniform spacing blocks are handled by the Trapezoidal rule to avoid
    the O(h⁴) error that would arise from applying Simpson's over unequal steps.

    Parameters
    ----------
    y   : array_like, shape (n,) — function values
    x   : array_like, shape (n,) — x-coordinates (sorted ascending)
    tol : float — relative tolerance for detecting uniform spacing
                  (default 1e-6 of the local interval size)

    Returns
    -------
    float
        Composite numerical integral.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = len(x)

    if n < 2:
        return 0.0
    if n == 2:
        # Single interval — only Trapezoidal is possible.
        return 0.5 * (x[1] - x[0]) * (y[0] + y[1])
    if n == 3:
        # Two intervals — apply 1/3 rule directly.
        h1 = x[1] - x[0]
        h2 = x[2] - x[1]
        if abs(h2 - h1) <= tol * max(abs(h1), 1e-12):
            return (h1 / 3.0) * (y[0] + 4.0 * y[1] + y[2])
        else:
            return trapezoidal_nonuniform(y, x)

    integral = 0.0
    i = 0
    while i < n - 1:
        # ---- Detect the extent of a uniform-spacing block starting at i ----
        j = i + 1
        h_ref = x[j] - x[j - 1]
        while j < n - 1:
            h_next = x[j + 1] - x[j]
            if abs(h_next - h_ref) > tol * max(abs(h_ref), 1e-12):
                break
            j += 1

        n_int = j - i          # number of uniform-spacing intervals in this block
        h = h_ref              # uniform step size

        if n_int == 1:
            # Isolated non-uniform or single-interval segment → Trapezoidal.
            integral += 0.5 * h * (y[i] + y[i + 1])
            i += 1
        elif n_int % 2 == 0:
            # ---- Even interval count: pure 1/3 rule ----
            # Apply pairs of intervals (2 intervals per application).
            k = i
            for _ in range(n_int // 2):
                integral += (h / 3.0) * (y[k] + 4.0 * y[k + 1] + y[k + 2])
                k += 2
            i = j
        else:
            # ---- Odd interval count (≥ 3): 1/3 for first (n_int-3), 3/8 for last 3 ----
            k = i
            # Apply 1/3 rule to (n_int - 3) intervals first (that count is even):
            n_13 = n_int - 3
            for _ in range(n_13 // 2):
                integral += (h / 3.0) * (y[k] + 4.0 * y[k + 1] + y[k + 2])
                k += 2
            # Apply 3/8 rule to the final 3 intervals (4 points):
            # Formula: (3h/8)(f₀ + 3f₁ + 3f₂ + f₃)
            integral += (3.0 * h / 8.0) * (
                y[k] + 3.0 * y[k + 1] + 3.0 * y[k + 2] + y[k + 3]
            )
            i = j

    return float(integral)


# ---------------------------------------------------------------------------
# Legacy alias (maintains backward compatibility with existing callers)
# ---------------------------------------------------------------------------

def simpsons_nonuniform(y: NDArray[np.float64], x: NDArray[np.float64],
                        tol: float = 1e-6) -> float:
    """Backward-compatible alias for simpsons_composite.

    Existing modules (displacement.py, waterplane.py, etc.) import this name.
    The underlying implementation is now `simpsons_composite`, which fixes the
    n==2 edge-case silent zero return from the original block-scan heuristic.
    """
    return simpsons_composite(y, x, tol)


# ---------------------------------------------------------------------------
# Moment integrals
# ---------------------------------------------------------------------------

def moment_integral(y: NDArray[np.float64], x: NDArray[np.float64],
                    power: int = 1) -> float:
    """Compute the weighted moment integral  ∫ xᵖ · f(x) dx.

    Used for computing:
        power=1  → longitudinal moment  (LCB, LCF numerators)
        power=2  → second moment of area (BML calculation)

    Delegates to `simpsons_composite` for maximum accuracy.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    weighted = y * (x ** power)
    return simpsons_composite(weighted, x)


def integrate_first_moment(f_vals: NDArray[np.float64],
                           x_vals: NDArray[np.float64]) -> float:
    """Compute ∫ x · f(x) dx — convenience wrapper for power=1 moments."""
    return moment_integral(f_vals, x_vals, power=1)


def integrate_second_moment(f_vals: NDArray[np.float64],
                            x_vals: NDArray[np.float64]) -> float:
    """Compute ∫ x² · f(x) dx — convenience wrapper for power=2 moments."""
    return moment_integral(f_vals, x_vals, power=2)


# ---------------------------------------------------------------------------
# Cross-validation utility
# ---------------------------------------------------------------------------

def integrate_with_error(
    y: NDArray[np.float64],
    x: NDArray[np.float64],
    tol: float = 1e-6,
) -> tuple[float, float, list[str]]:
    """Integrate using Simpson's composite rule; cross-validate with Trapezoidal.

    The deviation between the two estimates quantifies integration quality:
      - For smooth functions, Simpson's is O(h⁴) and Trapezoidal is O(h²),
        so their difference gives an upper-bound on the Trapezoidal error.
      - If deviation exceeds 0.1% of the Simpson's value, a warning is raised.

    Returns
    -------
    (integral_val, deviation, warnings_list)
        integral_val : float  — preferred Simpson's estimate
        deviation    : float  — |Simpson − Trapezoidal|
        warnings_list: list   — diagnostic messages (empty = good)
    """
    trap_val = trapezoidal_nonuniform(y, x)
    simp_val = simpsons_composite(y, x, tol)

    deviation = abs(simp_val - trap_val)
    warns: list[str] = []

    # Threshold: absolute 1e-6 OR relative 0.1% of Simpson's magnitude.
    rel_thresh = 1e-3 * abs(simp_val + 1e-12)
    if deviation > tol and deviation > rel_thresh:
        warns.append(
            f"Integration deviation ({deviation:.3e}) exceeds tolerance. "
            f"Trapezoidal={trap_val:.4e}, Simpson's={simp_val:.4e}. "
            f"Check for non-uniform spacing or rapidly-varying integrand."
        )

    return simp_val, deviation, warns
