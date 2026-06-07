"""GZ (righting lever) curve computation using exact KN integration."""

from typing import Dict, Optional
import numpy as np
from numpy.typing import NDArray

from core.stability.intact import compute_intact_stability
from core.stability.kn_curve import compute_kn_curves

def compute_gz_curve(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
    draft: float,
    kg: float,
    heel_angles_deg: Optional[NDArray[np.float64]] = None,
) -> Dict:
    """Compute the GZ curve via algebraic relation to geometric KN curves.
    
    Formula: GZ(θ) = KN(θ) - KG × sin(θ)
    """
    stability = compute_intact_stability(
        stations, waterlines, offsets, draft, kg
    )
    
    if heel_angles_deg is None:
        heel_angles_deg = np.arange(0, 91, 5, dtype=np.float64)
        
    kn_data = compute_kn_curves(stations, waterlines, offsets, draft, heel_angles_deg)
    
    heel_rad = np.deg2rad(heel_angles_deg)
    kn_m = kn_data['kn_m']
    
    # GZ = KN - KG * sin(theta)
    gz = kn_m - kg * np.sin(heel_rad)
    gz[0] = 0.0 # Strict upright zero crossing
    
    # Angle of vanishing stability (first positive->negative crossing aside from 0)
    vanishing_angle: Optional[float] = None
    for i in range(1, len(gz)):
        if gz[i - 1] > 0 and gz[i] <= 0:
            vanishing_angle = float(
                np.interp(
                    0, [gz[i], gz[i - 1]],
                    [heel_angles_deg[i], heel_angles_deg[i - 1]],
                )
            )
            break
            
    max_idx = int(np.argmax(gz))
    max_gz = float(gz[max_idx])
    max_gz_angle = float(heel_angles_deg[max_idx])

    return {
        'heel_angles_deg': heel_angles_deg,
        'heel_angles_rad': heel_rad,
        'gz_m': gz,
        'kn_m': kn_m,
        'gm_m': stability['gm_m'],
        'bm_m': stability['bm_m'],
        'max_gz_m': max_gz,
        'max_gz_angle_deg': max_gz_angle,
        'vanishing_angle_deg': vanishing_angle,
        'stability_data': stability,
    }
