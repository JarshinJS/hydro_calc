"""Scattered KN and GZ stability bounds evaluating robust dynamic boundaries."""

import numpy as np
from typing import Dict, List, Tuple

from core.numerics.integration import trapezoidal_nonuniform
from core.hydrostatics.scattered import compute_hydrostatics_xyz
from core.geometry.sections import _build_interpolator, compute_sectional_areas_at_draft

def _evaluate_inclined_volume_xyz(
    sections: Dict[float, List[Tuple[float, float]]],
    theta_rad: float,
    z_eq: float
) -> Tuple[float, float]:
    """Dynamically reconstruct volumetric integration across 3D grouped boundaries intersecting an arbitrary angled $Z_eq$."""
    
    stations = np.array(list(sections.keys()))
    areas = np.zeros(len(stations))
    moments_y = np.zeros(len(stations))
    
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)
    
    for i, stn in enumerate(stations):
        pts = sections[stn]
        if len(pts) < 2:
            continue
            
        y_pts = np.array([p[0] for p in pts])
        z_pts = np.array([p[1] for p in pts])
        
        # Orient points per heel angle
        # Starboard boundary (y > 0)
        y_sb = y_pts * cos_t + z_pts * sin_t
        z_sb = z_pts * cos_t - y_pts * sin_t
        
        # Port boundary (y < 0)
        y_pt = -y_pts * cos_t + z_pts * sin_t
        z_pt = z_pts * cos_t + y_pts * sin_t
        
        poly_y = np.concatenate((y_sb[::-1], y_pt))
        poly_z = np.concatenate((z_sb[::-1], z_pt))
        
        submerged_mask = poly_z <= z_eq
        if not np.any(submerged_mask):
            continue
            
        # Numerical Polygon intersection boundary solver
        sub_y, sub_z = [], []
        n_pts = len(poly_y)
        
        for j in range(n_pts - 1):
            y1, z1 = poly_y[j], poly_z[j]
            y2, z2 = poly_y[j+1], poly_z[j+1]
            
            p1_in = z1 <= z_eq
            p2_in = z2 <= z_eq
            
            if p1_in:
                sub_y.append(y1)
                sub_z.append(z1)
                
            if p1_in != p2_in and abs(z2 - z1) > 1e-9:
                # Interpolate intersection precisely
                t = (z_eq - z1) / (z2 - z1)
                y_i = y1 + t * (y2 - y1)
                sub_y.append(y_i)
                sub_z.append(z_eq)
                
        if len(sub_y) > 2:
            sub_y.append(sub_y[0])
            sub_z.append(sub_z[0])
            
            sy = np.array(sub_y)
            sz = np.array(sub_z)
            
            term = sy[:-1]*sz[1:] - sy[1:]*sz[:-1]
            a = 0.5 * np.sum(term)
            
            if a < 0:
                a = -a
                term = -term
                
            yc = np.sum((sy[:-1] + sy[1:]) * term) / (6.0 * a + 1e-12)
            
            areas[i] = a
            moments_y[i] = a * yc
            
    vol = trapezoidal_nonuniform(areas, stations)
    mom = trapezoidal_nonuniform(moments_y, stations)
    kn = mom / vol if vol > 1e-12 else 0.0
    
    return vol, kn


def compute_stability_curves_xyz(
    sections: Dict[float, List[Tuple[float, float]]],
    draft: float,
    kg: float,
    hydro_vol: float,
    heel_angles_deg: np.ndarray = np.arange(0, 91, 10, dtype=np.float64)
) -> Dict:
    """Computes exact volumetric KN and resulting algebraic GZ vectors."""
    heel_rad = np.deg2rad(heel_angles_deg)
    kn_vals = np.zeros_like(heel_rad)
    
    # Establish absolute bounding limits for bisection searches dynamically based on maximum input heights
    max_z = max(max(pt[1] for pt in pts) for pts in sections.values() if pts)
    search_upper = float(max_z) * 2.0
    
    for idx, angle in enumerate(heel_rad):
        if abs(angle) < 1e-9:
            kn_vals[idx] = 0.0
            continue
            
        z_low = 0.0
        z_high = search_upper
        
        kn_found = 0.0
        # Volumetric Bisection iteration solving exact equivalent displacement mapping
        for _ in range(35):
            z_mid = (z_low + z_high) / 2.0
            v_mid, k_mid = _evaluate_inclined_volume_xyz(sections, angle, z_mid)
            
            if v_mid > hydro_vol:
                z_high = z_mid
            else:
                z_low = z_mid
                
            kn_found = k_mid
            if abs(v_mid - hydro_vol) < 1e-3 * hydro_vol:
                break
                
        kn_vals[idx] = kn_found

    gz = kn_vals - kg * np.sin(heel_rad)
    gz[0] = 0.0 # Force physical zero crossing constraint

    return {
        'heel_angles_deg': heel_angles_deg,
        'kn_m': kn_vals,
        'gz_m': gz
    }
