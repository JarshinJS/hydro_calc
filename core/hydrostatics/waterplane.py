"""Waterplane area and moment-of-inertia computations."""

from typing import Dict, Optional
import numpy as np
from numpy.typing import NDArray

from core.numerics.integration import simpsons_nonuniform, moment_integral
from core.geometry.hull import extract_waterplane

def compute_waterplane_properties(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
    draft: Optional[float] = None,
) -> Dict[str, float | NDArray]:
    """Compute rigororous waterplane area and moments of inertia."""
    if draft is None:
        draft = float(waterlines[-1])

    half_breadths = extract_waterplane(stations, waterlines, offsets, draft)

    # Aw = 2 * ∫ y(x) dx
    area = 2.0 * simpsons_nonuniform(half_breadths, stations)

    # Transverse Second Moment IT = 2/3 * ∫ y^3 dx
    it = (2.0 / 3.0) * simpsons_nonuniform(half_breadths ** 3, stations)

    # Longitudinal Center of Flotation LCF = ∫ x (2y) dx / Aw
    moment_x = 2.0 * moment_integral(half_breadths, stations, power=1)
    lcf = moment_x / area if abs(area) > 1e-12 else 0.0

    # Longitudinal Second Moment about x=0: IL0 = 2 * ∫ x^2 y dx
    il_0 = 2.0 * moment_integral(half_breadths, stations, power=2)
    
    # Via parallel axis theorem, IL = IL0 - Aw * LCF^2
    il = il_0 - area * lcf ** 2

    return {
        'waterplane_area_m2': area,
        'it_m4': it,
        'il_m4': il,
        'il_0_m4': il_0,
        'lcf_m': lcf,
        'half_breadths_at_draft': half_breadths,
    }
