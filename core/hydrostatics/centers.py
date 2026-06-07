"""Centre of buoyancy computations — fixed KB integration.

BUG FIX (vs previous version):
  The previous implementation averaged two separate volume estimates to compute
  KB, which introduced systematic error.  The correct formulation is:

      KB = ∫₀ᵀ Aw(z)·z dz / ∫₀ᵀ Aw(z) dz

  where Aw(z) is the waterplane area at height z.  We evaluate this on a
  dense sub-grid (201 evenly-spaced points, always odd → pure 1/3 rule)
  to minimise quadrature error.
"""

from typing import Dict, Optional
import numpy as np
from numpy.typing import NDArray

from core.numerics.integration import simpsons_composite
from core.numerics.interpolation import (
    interpolate_at_draft,
    build_dense_waterline_grid,
)
from core.geometry.hull import compute_sectional_areas


def compute_centers(
    stations:   NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets:    NDArray[np.float64],
    draft:      Optional[float] = None,
) -> Dict[str, float | NDArray]:
    """Compute longitudinal and vertical centres of buoyancy.

    LCB = ∫ A(x)·x dx / V       (moment of sectional areas about AP)
    KB  = ∫₀ᵀ Aw(z)·z dz / V   (moment of waterplane areas about baseline)

    Both integrals use Composite Simpson's 1/3 + 3/8 rule for O(h⁴) accuracy.
    """
    if draft is None:
        draft = float(waterlines[-1])

    # --- LCB ---
    sec_areas = compute_sectional_areas(stations, waterlines, offsets, draft)
    volume    = simpsons_composite(sec_areas, stations)
    mom_x     = simpsons_composite(sec_areas * stations, stations)
    lcb       = mom_x / volume if abs(volume) > 1e-12 else 0.0

    # --- KB: pure waterplane-moment method on dense sub-grid ---
    dense_z  = build_dense_waterline_grid(waterlines, draft, n_points=201)
    aw_at_z  = np.zeros(len(dense_z), dtype=np.float64)

    for j, z in enumerate(dense_z):
        hb_j        = interpolate_at_draft(stations, waterlines, offsets, z)
        aw_at_z[j]  = 2.0 * simpsons_composite(hb_j, stations)

    vol_kb = simpsons_composite(aw_at_z,            dense_z)  # ∫ Aw(z) dz ≈ V
    mom_z  = simpsons_composite(aw_at_z * dense_z,  dense_z)  # ∫ Aw(z)·z dz
    kb     = mom_z / vol_kb if abs(vol_kb) > 1e-12 else 0.0

    return {
        "lcb_m":          lcb,
        "kb_m":           kb,
        "volume_m3":      volume,
        "sectional_areas": sec_areas,
    }
