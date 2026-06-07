"""Intact stability parameter computations."""

from typing import Dict, Optional
import numpy as np
from numpy.typing import NDArray

from core.hydrostatics.displacement import compute_displacement
from core.hydrostatics.waterplane import compute_waterplane_properties
from core.hydrostatics.centers import compute_centers
from core.validation.checks import validate_hydrostatics

def compute_intact_stability(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
    draft: Optional[float] = None,
    kg: Optional[float] = None,
) -> Dict[str, float | NDArray | list]:
    """Compute primary intact stability parameters."""
    if draft is None:
        draft = float(waterlines[-1])
    if kg is None:
        kg = 0.6 * draft

    disp = compute_displacement(stations, waterlines, offsets, draft)
    wp = compute_waterplane_properties(stations, waterlines, offsets, draft)
    centers = compute_centers(stations, waterlines, offsets, draft)

    volume = disp['volume_m3']
    kb = centers['kb_m']
    
    # Transverse BM
    bm = wp['it_m4'] / volume if volume > 1e-12 else 0.0
    
    # Longitudinal BML
    bml = wp['il_m4'] / volume if volume > 1e-12 else 0.0

    km = kb + bm
    gm = km - kg
    gml = kb + bml - kg

    # Validation Checks
    warns = validate_hydrostatics(volume, gm)

    return {
        'kb_m': kb,
        'bm_m': bm,
        'km_m': km,
        'kg_m': kg,
        'gm_m': gm,
        'bml_m': bml,
        'gml_m': gml,
        'volume_m3': volume,
        'displacement_tonnes': disp['displacement_tonnes'],
        'waterplane_area_m2': wp['waterplane_area_m2'],
        'lcb_m': centers['lcb_m'],
        'lcf_m': wp['lcf_m'],
        'sectional_areas': disp['sectional_areas'],
        'warnings': warns
    }
