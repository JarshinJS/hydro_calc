"""Displacement and volume computations."""

from typing import Dict, Optional
import numpy as np
from numpy.typing import NDArray

from core.numerics.integration import simpsons_nonuniform
from core.geometry.hull import compute_sectional_areas

SEAWATER_DENSITY = 1.025  # tonnes per cubic metre

def compute_displacement(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
    draft: Optional[float] = None,
    density: float = SEAWATER_DENSITY,
) -> Dict[str, float | NDArray]:
    """Compute displaced volume and mass displacement."""
    sectional_areas = compute_sectional_areas(
        stations, waterlines, offsets, draft
    )
    volume = simpsons_nonuniform(sectional_areas, stations)
    displacement = density * volume

    return {
        'volume_m3': volume,
        'displacement_tonnes': displacement,
        'sectional_areas': sectional_areas,
    }
