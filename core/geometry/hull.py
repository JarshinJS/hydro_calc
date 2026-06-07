"""Hull geometry computations from offset data."""

import numpy as np
from typing import Optional, Tuple
from numpy.typing import NDArray

from core.numerics.integration import simpsons_nonuniform

def extract_waterplane(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
    draft: float,
) -> NDArray[np.float64]:
    """Extract discrete half-breadths at a specific draft using linear interpolation."""
    half_breadths = np.zeros(len(stations), dtype=np.float64)
    for i in range(len(stations)):
        half_breadths[i] = float(np.interp(draft, waterlines, offsets[i, :]))
    return half_breadths

def compute_sectional_areas(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
    draft: Optional[float] = None,
) -> NDArray[np.float64]:
    """Compute immersed sectional area at each station up to draft."""
    if draft is None:
        draft = float(waterlines[-1])

    wl_sub = waterlines[waterlines <= draft + 1e-9].copy()
    if len(wl_sub) == 0 or abs(wl_sub[-1] - draft) > 1e-9:
        wl_sub = np.append(wl_sub, draft)

    n_stations = len(stations)
    areas = np.zeros(n_stations, dtype=np.float64)

    for i in range(n_stations):
        # We need all half breadths up to draft
        hb_full = np.array(
            [float(np.interp(wl, waterlines, offsets[i, :])) for wl in wl_sub],
            dtype=np.float64,
        )
        area = simpsons_nonuniform(hb_full, wl_sub)
        areas[i] = 2.0 * area

    return areas
