"""Offset table normalization and coordinate grid generation."""

from typing import Tuple

import numpy as np
from numpy.typing import NDArray


def normalize_offsets(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Normalize offset data to a consistent coordinate system.

    Guarantees:
        - Stations sorted ascending (AP = 0 → FP = L)
        - Waterlines sorted ascending (keel = 0 → design WL)
        - All half-breadths non-negative

    Args:
        stations: Station positions.
        waterlines: Waterline heights.
        offsets: Half-breadth values, shape (n_stations, n_waterlines).

    Returns:
        Tuple of normalized (stations, waterlines, offsets).
    """
    stations = np.asarray(stations, dtype=np.float64).copy()
    waterlines = np.asarray(waterlines, dtype=np.float64).copy()
    offsets = np.asarray(offsets, dtype=np.float64).copy()

    # Sort stations ascending
    if len(stations) >= 2 and stations[0] > stations[-1]:
        stations = stations[::-1]
        offsets = offsets[::-1, :]

    # Sort waterlines ascending
    if len(waterlines) >= 2 and waterlines[0] > waterlines[-1]:
        waterlines = waterlines[::-1]
        offsets = offsets[:, ::-1]

    # Half-breadths must be non-negative
    offsets = np.abs(offsets)

    return stations, waterlines, offsets


def build_coordinate_grid(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build a 2-D coordinate meshgrid from station and waterline arrays.

    Args:
        stations: 1-D array of station positions (longitudinal).
        waterlines: 1-D array of waterline heights (vertical).

    Returns:
        Tuple of (X, Z) meshgrids with 'ij' indexing so that
        X[i, j] is the longitudinal position and Z[i, j] is the height.
    """
    return np.meshgrid(stations, waterlines, indexing='ij')
