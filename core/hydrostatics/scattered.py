"""Advanced Hydrostatic physics mapping for unordered 3D coordinate point sets."""

import numpy as np
from typing import Dict, List, Tuple

from core.numerics.integration import simpsons_nonuniform, trapezoidal_nonuniform, moment_integral
from core.geometry.sections import compute_sectional_areas_at_draft, extract_waterplane_scattered, _build_interpolator

def compute_hydrostatics_xyz(
    sections: Dict[float, List[Tuple[float, float]]], draft: float, kg: float = 0.0
) -> Dict[str, float]:
    """Evaluates intact transverse and longitudinal stability parameters directly from grouped stations."""
    
    # 1. Geometry Maps
    areas_dict = compute_sectional_areas_at_draft(sections, draft)
    stations = np.array(list(areas_dict.keys()), dtype=np.float64)
    areas = np.array(list(areas_dict.values()), dtype=np.float64)
    
    # 2. Extract bounding limits
    lbp = float(stations[-1] - stations[0]) if len(stations) > 1 else 0.0
    stations_wp, breadths = extract_waterplane_scattered(sections, draft)
    beam = float(np.max(breadths) * 2.0) if len(breadths) > 0 else 0.0
    
    # 3. Form Parameters
    # Volume = ∫ A(x) dx
    volume = trapezoidal_nonuniform(areas, stations)
    disp = volume * 1.025
    
    # Waterplane Aw = 2 * ∫ y(x) dx
    aw = 2.0 * trapezoidal_nonuniform(breadths, stations_wp)
    
    # LCB = ∫ x·A(x) dx / Volume
    mom_x_vol = moment_integral(areas, stations, power=1)
    lcb = mom_x_vol / volume if volume > 1e-12 else 0.0
    
    # LCF = ∫ x (2y) dx / Aw
    mom_x_aw = 2.0 * moment_integral(breadths, stations_wp, power=1)
    lcf = mom_x_aw / aw if aw > 1e-12 else 0.0

    # 4. Vertical Center of Buoyancy (KB)
    # KB = ∫ A(x) * z_centroid dx / Volume
    z_centroids = np.zeros(len(stations))
    for i, (stn, pts) in enumerate(sections.items()):
        # Isolate exactly up to Draft bounds independently
        f_y = _build_interpolator(pts)
        z_raw = np.array([p[1] for p in pts])
        z_sub = z_raw[z_raw <= draft].copy()
        
        if len(z_sub) == 0 or abs(z_sub[-1] - draft) > 1e-9:
            z_sub = np.append(z_sub, draft)
            
        y_sub = np.array([f_y(z) for z in z_sub])
        
        area_stn = areas[i]
        
        if area_stn > 1e-12:
            # ∫ z*y(z) dz
            mom_z = trapezoidal_nonuniform(y_sub * z_sub, z_sub)
            z_centroids[i] = (2.0 * mom_z) / area_stn
        else:
            z_centroids[i] = 0.0

    # ∫ A(x) * z_centroid dx
    kb_mom = trapezoidal_nonuniform(areas * z_centroids, stations)
    kb = kb_mom / volume if volume > 1e-12 else 0.0
    
    # 5. Stability Metacenters
    # IT = 2/3 * ∫ y^3 dx
    it = (2.0 / 3.0) * trapezoidal_nonuniform(breadths**3, stations_wp)
    bm = it / volume if volume > 1e-12 else 0.0
    
    # IL = 2 * ∫ x^2 * y dx - Aw * LCF^2
    il_0 = 2.0 * moment_integral(breadths, stations_wp, power=2)
    il = il_0 - aw * (lcf**2)
    bml = il / volume if volume > 1e-12 else 0.0
    
    km = kb + bm
    gm = km - kg
    gml = kb + bml - kg
    
    # 6. Coefficients
    cb = volume / (lbp * beam * draft) if (lbp * beam * draft) > 1e-9 else 0.0
    cwp = aw / (lbp * beam) if (lbp * beam) > 1e-9 else 0.0
    cm = np.max(areas) / (beam * draft) if (beam * draft) > 1e-9 else 0.0
    cp = volume / (np.max(areas) * lbp) if (np.max(areas) * lbp) > 1e-9 else 0.0

    return {
        'volume_m3': volume,
        'displacement_tonnes': disp,
        'waterplane_area_m2': aw,
        'lcb_m': lcb,
        'lcf_m': lcf,
        'kb_m': kb,
        'bm_m': bm,
        'km_m': km,
        'gm_m': gm,
        'bml_m': bml,
        'gml_m': gml,
        'cb': cb,
        'cwp': cwp,
        'cm': cm,
        'cp': cp,
        'lbp_m': lbp,
        'beam_m': beam,
        'draft_m': draft,
        'kg_m': kg,
        'sectional_areas': areas.tolist()
    }
