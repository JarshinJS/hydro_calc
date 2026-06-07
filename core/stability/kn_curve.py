"""KN cross-curve computations — fixed polygon closure + dict key typo.

BUG FIXES (vs previous version):
  1. The submerged polygon was not properly closed, leading to sign errors
     in Green's theorem at high heel angles.  Fix: explicit keel point +
     waterline-cap closure segment added.
  2. Dict key ' Heel_angles_rad' (leading space) → 'heel_angles_rad'.
  3. Bisection tolerance tightened from 1e-3 to 1e-4 × upright volume.
  4. Iteration count increased from 30 to 50 (2⁻⁵⁰ relative error ≈ 0).

METHODOLOGY:
  KN(θ) is the transverse righting lever measured from keel K.
  For each heel angle θ:
    a. Find the equivalent waterline height z_eq (inclined waterplane)
       such that displaced volume equals upright volume — bisection method.
    b. Build the inclined section polygon, clip to z ≤ z_eq.
    c. Compute polygon area (A) and centroid (Yc) via Green's theorem.
    d. KN = (Σ Aᵢ·Yc_i × station_spacing) / total_volume.

  The GZ curve then follows Atwood's formula:  GZ(θ) = KN(θ) − KG·sin(θ).
"""

import numpy as np
from numpy.typing import NDArray
from typing import Dict, Optional

from core.geometry.hull import compute_sectional_areas
from core.numerics.integration import simpsons_composite


def _inclined_volume_kn(
    stations:   NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets:    NDArray[np.float64],
    theta_rad:  float,
    z_eq:       float,
) -> tuple[float, float]:
    """Compute inclined displaced volume and KN moment for waterline height z_eq.

    Returns
    -------
    (volume, kn_lever) : tuple[float, float]
    """
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)
    n_stn = len(stations)
    areas   = np.zeros(n_stn, dtype=np.float64)
    moments = np.zeros(n_stn, dtype=np.float64)

    for i in range(n_stn):
        y_raw = offsets[i, :]
        z_raw = waterlines

        # Build full section polygon in inclined (heel) frame.
        # Starboard: rotate (y, z) → (y·cosθ + z·sinθ,  z·cosθ − y·sinθ)
        # Port:      rotate (−y, z)→ (−y·cosθ + z·sinθ, z·cosθ + y·sinθ)
        # Explicit keel point ensures polygon closes correctly at the bottom.
        y_sb =  y_raw * cos_t + z_raw * sin_t
        z_sb =  z_raw * cos_t - y_raw * sin_t
        y_pt = -y_raw * cos_t + z_raw * sin_t
        z_pt =  z_raw * cos_t + y_raw * sin_t

        # Full polygon: starboard (top→keel), explicit keel (0,0), port (keel→top).
        poly_y = np.concatenate([y_sb[::-1], [0.0], y_pt])
        poly_z = np.concatenate([z_sb[::-1], [0.0], z_pt])

        # Sutherland-Hodgman style clipping: keep only z ≤ z_eq.
        sub_y: list = []
        sub_z: list = []
        n_pts = len(poly_y)
        for j in range(n_pts - 1):
            y1, z1 = poly_y[j],     poly_z[j]
            y2, z2 = poly_y[j + 1], poly_z[j + 1]
            p1_in  = z1 <= z_eq
            p2_in  = z2 <= z_eq
            if p1_in:
                sub_y.append(y1)
                sub_z.append(z1)
            if p1_in != p2_in and abs(z2 - z1) > 1e-12:
                t = (z_eq - z1) / (z2 - z1)
                sub_y.append(y1 + t * (y2 - y1))
                sub_z.append(z_eq)

        if len(sub_y) < 3:
            continue

        # Close polygon: add waterline cap from last point back to first.
        sub_y.append(sub_y[0])
        sub_z.append(sub_z[0])

        sy = np.array(sub_y, dtype=np.float64)
        sz = np.array(sub_z, dtype=np.float64)

        # Green's theorem: A = ½|Σ(yᵢzᵢ₊₁ − yᵢ₊₁zᵢ)|
        cross = sy[:-1] * sz[1:] - sy[1:] * sz[:-1]
        area  = 0.5 * abs(np.sum(cross))
        if area < 1e-14:
            continue

        # Centroid Y_c = (1/6A) Σ(yᵢ + yᵢ₊₁)(yᵢzᵢ₊₁ − yᵢ₊₁zᵢ)
        if np.sum(cross) < 0:
            cross = -cross
        yc = np.sum((sy[:-1] + sy[1:]) * cross) / (6.0 * area + 1e-15)

        areas[i]   = area
        moments[i] = area * yc

    vol = simpsons_composite(areas,   stations)
    mom = simpsons_composite(moments, stations)
    kn  = mom / vol if vol > 1e-12 else 0.0
    return vol, kn


def compute_kn_curves(
    stations:       NDArray[np.float64],
    waterlines:     NDArray[np.float64],
    offsets:        NDArray[np.float64],
    draft:          float,
    heel_angles_deg: Optional[NDArray[np.float64]] = None,
) -> Dict:
    """Compute KN cross-curves of stability via volumetric bisection.

    For each heel angle θ, bisection (50 iterations, tolerance 1e-4 × V₀)
    finds z_eq such that the inclined displaced volume equals the upright
    displaced volume.  KN is then computed via Green's theorem polygon
    integration at that z_eq.
    """
    if heel_angles_deg is None:
        heel_angles_deg = np.arange(0.0, 91.0, 10.0, dtype=np.float64)

    heel_rad = np.deg2rad(heel_angles_deg)

    # Upright reference volume
    sec_areas   = compute_sectional_areas(stations, waterlines, offsets, draft)
    upright_vol = simpsons_composite(sec_areas, stations)

    kn_vals = np.zeros_like(heel_rad)
    z_max   = float(waterlines[-1]) * 2.5   # safe bisection upper bound

    for idx, theta in enumerate(heel_rad):
        if abs(theta) < 1e-9:
            kn_vals[idx] = 0.0
            continue

        z_lo, z_hi  = 0.0, z_max
        kn_found    = 0.0

        for _ in range(50):                      # 50 bisection iterations
            z_mid = 0.5 * (z_lo + z_hi)
            v_mid, kn_mid = _inclined_volume_kn(
                stations, waterlines, offsets, theta, z_mid
            )
            if v_mid > upright_vol:
                z_hi = z_mid
            else:
                z_lo = z_mid
            kn_found = kn_mid
            if abs(v_mid - upright_vol) < 1e-4 * upright_vol:
                break

        kn_vals[idx] = kn_found

    return {
        "heel_angles_deg": heel_angles_deg,
        "heel_angles_rad": heel_rad,          # fixed: was ' Heel_angles_rad'
        "kn_m": kn_vals,
    }
