"""Interpolation utilities for hydrostatic calculations — upgraded."""

import numpy as np
from numpy.typing import NDArray


def linear_interpolate(x: NDArray[np.float64], y: NDArray[np.float64],
                       x_new: NDArray[np.float64]) -> NDArray[np.float64]:
    """Piecewise linear interpolation.

    Args:
        x: Known x-coordinates (must be sorted ascending).
        y: Known y-values corresponding to x.
        x_new: Points at which to interpolate.

    Returns:
        Interpolated y-values at x_new.

    Raises:
        ValueError: If x and y differ in length, fewer than 2 points,
                    or x is not strictly increasing.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_new = np.asarray(x_new, dtype=np.float64)

    if len(x) != len(y):
        raise ValueError("x and y must have the same length.")
    if len(x) < 2:
        raise ValueError("At least 2 data points are required.")
    if not np.all(np.diff(x) > 0):
        raise ValueError("x must be strictly increasing.")

    return np.interp(x_new, x, y)


def interpolate_station(waterlines: NDArray[np.float64],
                        offsets: NDArray[np.float64],
                        target_wl: float) -> float:
    """Interpolate the half-breadth at a specific waterline for one station.

    Args:
        waterlines: Sorted array of waterline heights.
        offsets: Half-breadth values at each waterline for this station.
        target_wl: Target waterline height to interpolate at.

    Returns:
        Interpolated half-breadth value.
    """
    return float(np.interp(target_wl, waterlines, offsets))


def interpolate_at_draft(
    stations:   NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets:    NDArray[np.float64],
    target_draft: float,
) -> NDArray[np.float64]:
    """Return the half-breadth array at a given draft for all stations.

    METHODOLOGY:
        For each station i, performs linear interpolation of offsets[i, :]
        along the waterline axis to find the half-breadth at `target_draft`.
        Uses np.interp, which:
          - Returns offsets[i, 0] if target_draft < waterlines[0]  (keel bound)
          - Returns offsets[i,-1] if target_draft > waterlines[-1] (deck bound)
        This is the standard tabular interpolation approach used in all
        commercial hydrostatics programs (Maxsurf, NAPA, Orca3D).

    Parameters
    ----------
    stations      : shape (N_stn,)  — station x-positions
    waterlines    : shape (N_wl,)   — waterline heights, sorted ascending
    offsets       : shape (N_stn, N_wl) — half-breadth table
    target_draft  : float — draft at which to extract breadths

    Returns
    -------
    half_breadths : NDArray, shape (N_stn,)
        Half-breadth at each station for the given draft.
    """
    n_stn = len(stations)
    half_breadths = np.zeros(n_stn, dtype=np.float64)
    for i in range(n_stn):
        half_breadths[i] = float(np.interp(target_draft, waterlines, offsets[i, :]))
    return half_breadths


def build_dense_waterline_grid(
    waterlines:    NDArray[np.float64],
    target_draft:  float,
    n_points:      int = 200,
) -> NDArray[np.float64]:
    """Generate a dense, evenly-spaced sub-grid from 0 to target_draft.

    Used to improve KB accuracy by integrating Aw(z) on a refined grid
    rather than only at the sparse tabular waterline positions.

    Parameters
    ----------
    waterlines   : original (sparse) waterline array — bounds check only
    target_draft : upper limit of the dense grid
    n_points     : number of integration points (default 200, always odd
                   to allow pure Simpson's 1/3 application)

    Returns
    -------
    dense_z : NDArray, shape (n_points,)
        Dense waterline heights from 0 to target_draft.
    """
    # Ensure odd number of points → even number of intervals → pure 1/3 rule.
    if n_points % 2 == 0:
        n_points += 1
    t_upper = min(float(target_draft), float(waterlines[-1]))
    return np.linspace(0.0, t_upper, n_points, dtype=np.float64)
