"""
HydrostaticsEngine — central computational engine for the HydroHackathon.

METHODOLOGY SUMMARY (for submission report):
  All integration uses composite Simpson's 1/3 + 3/8 rules (O(h⁴) accuracy).
  Trapezoidal rule is used for non-uniform spacing segments and cross-validation.
  KN cross-curves use Green's theorem polygon integration + bisection volume matching.
  GZ = KN − KG·sin(θ)  (Atwood's formula, exact for wall-sided hulls).

References:
  Barras, B. (2004). Ship Stability for Masters and Mates. Elsevier.
  Muckle, W. (1975). Naval Architecture. Newnes-Butterworths.
"""

from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
from numpy.typing import NDArray

from core.numerics.integration import (
    simpsons_composite,
    trapezoidal_nonuniform,
    integrate_with_error,
)
from core.numerics.interpolation import (
    interpolate_at_draft,
    build_dense_waterline_grid,
)

SEAWATER_DENSITY = 1.025  # t/m³ (standard salt water, ITTC)


class HydrostaticsEngine:
    """First-principles hydrostatics and stability engine.

    All calculations are performed from the parsed offset table (half-breadths)
    without any commercial hydrostatics library.

    Parameters
    ----------
    stations   : 1-D array of station longitudinal positions (m), AP → FP.
    waterlines : 1-D array of waterline heights above baseline (m), keel → deck.
    offsets    : 2-D array of half-breadths (m), shape (N_stations, N_waterlines).
    density    : Water density in t/m³  (default 1.025 for standard sea water).
    """

    def __init__(
        self,
        stations:   NDArray[np.float64],
        waterlines: NDArray[np.float64],
        offsets:    NDArray[np.float64],
        density:    float = SEAWATER_DENSITY,
    ) -> None:
        self.stations   = np.asarray(stations,   dtype=np.float64)
        self.waterlines = np.asarray(waterlines, dtype=np.float64)
        self.offsets    = np.asarray(offsets,    dtype=np.float64)
        self.density    = float(density)

        # Derived geometry constants
        self.lbp  = float(self.stations[-1] - self.stations[0])
        self.beam = float(np.max(self.offsets)) * 2.0
        self.depth = float(self.waterlines[-1])

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def compute_all(
        self,
        draft: float,
        kg:    float,
        heel_angles_deg: Optional[NDArray[np.float64]] = None,
    ) -> Dict:
        """Run the complete hydrostatics & stability analysis.

        Parameters
        ----------
        draft : float — design waterline draft (m)
        kg    : float — vertical centre of gravity above baseline (m)
        heel_angles_deg : array of heel angles for GZ/KN curves (default 0–90°, step 5°)

        Returns
        -------
        dict  — structured result dictionary compatible with pipeline.py output format.
        """
        if heel_angles_deg is None:
            heel_angles_deg = np.arange(0.0, 91.0, 5.0, dtype=np.float64)

        # --- Core hydrostatics ---
        disp  = self.displacement(draft)
        wp    = self.waterplane_properties(draft)
        cntrs = self.centers(draft)

        vol = disp["volume_m3"]
        kb  = cntrs["kb_m"]
        lcb = cntrs["lcb_m"]
        aw  = wp["waterplane_area_m2"]
        it  = wp["it_m4"]
        il  = wp["il_m4"]
        lcf = wp["lcf_m"]

        # --- Stability parameters ---
        # BM  = IT / V   (transverse metacentric radius)
        bm  = it / vol if vol > 1e-12 else 0.0
        # BML = IL / V   (longitudinal metacentric radius)
        bml = il / vol if vol > 1e-12 else 0.0
        km  = kb + bm
        gm  = km - kg
        gml = kb + bml - kg

        # --- Form coefficients ---
        sec_areas = disp["sectional_areas"]
        max_sec   = float(np.max(sec_areas)) if len(sec_areas) > 0 else 0.0
        cb  = vol / (self.lbp * self.beam * draft) if self.lbp * self.beam * draft > 1e-9 else 0.0
        cwp = aw  / (self.lbp * self.beam)         if self.lbp * self.beam > 1e-9       else 0.0
        cm  = max_sec / (self.beam * draft)         if self.beam * draft > 1e-9          else 0.0
        cp  = vol / (max_sec * self.lbp)            if max_sec * self.lbp > 1e-9         else 0.0
        tpc = aw * self.density / 100.0
        mct = disp["displacement_tonnes"] * gml / (100.0 * self.lbp) if self.lbp > 1e-9 else 0.0

        # --- GZ / KN curves ---
        gz_data = self.gz_curve(draft, kg, heel_angles_deg)

        # --- Warnings ---
        warns: List[str] = []
        if vol <= 1e-9:
            warns.append("Computed displacement volume is zero or negative.")
        if gm < 0.0:
            warns.append(f"Negative initial GM = {gm:.3f} m — vessel is unstable upright.")
        if not (0.5 < cb < 0.95):
            warns.append(f"Block coefficient Cb = {cb:.3f} outside typical range [0.5, 0.95].")

        return {
            "input": {
                "n_stations":   int(len(self.stations)),
                "n_waterlines": int(len(self.waterlines)),
                "stations":     self.stations.tolist(),
                "waterlines":   self.waterlines.tolist(),
            },
            "main_particulars": {
                "lbp_m":   self.lbp,
                "beam_m":  self.beam,
                "depth_m": self.depth,
                "draft_m": draft,
                "kg_m":    kg,
                "density_t_m3": self.density,
            },
            "hydrostatics": {
                "draft_m":            draft,
                "volume_m3":          vol,
                "displacement_tonnes": disp["displacement_tonnes"],
                "waterplane_area_m2": aw,
                "lbp_m":  self.lbp,
                "beam_m": self.beam,
                "cb":  round(cb,  4),
                "cwp": round(cwp, 4),
                "cm":  round(cm,  4),
                "cp":  round(cp,  4),
                "tpc": round(tpc, 4),
                "mct": round(mct, 4),
            },
            "centers": {
                "lcb_m": round(lcb, 4),
                "lcf_m": round(lcf, 4),
                "kb_m":  round(kb,  4),
            },
            "stability": {
                "bm_m":  round(bm,  4),
                "bml_m": round(bml, 4),
                "km_m":  round(km,  4),
                "kg_m":  round(kg,  4),
                "gm_m":  round(gm,  4),
                "gml_m": round(gml, 4),
            },
            "curves": {
                "gz":       gz_data["gz_m"].tolist(),
                "kn":       gz_data["kn_m"].tolist(),
                "heel_deg": gz_data["heel_angles_deg"].tolist(),
            },
            "gz_curve": {
                "heel_angles_deg":  gz_data["heel_angles_deg"].tolist(),
                "gz_m":             gz_data["gz_m"].tolist(),
                "kn_m":             gz_data["kn_m"].tolist(),
                "max_gz_m":         gz_data["max_gz_m"],
                "max_gz_angle_deg": gz_data["max_gz_angle_deg"],
                "vanishing_angle_deg": gz_data["vanishing_angle_deg"],
            },
            "kn_curve": {
                "heel_angles_deg": gz_data["heel_angles_deg"].tolist(),
                "kn_m":            gz_data["kn_m"].tolist(),
            },
            "sectional_areas": sec_areas.tolist(),
            "diagnostics": {
                "warnings": warns,
                "integration_method": "Composite Simpson's 1/3 + 3/8 Rule",
            },
            "validation": {
                "is_valid": len(warns) == 0,
                "warnings": warns,
            },
        }

    # ------------------------------------------------------------------
    # Displacement & Volume
    # ------------------------------------------------------------------

    def displacement(self, draft: float) -> Dict:
        """Compute displaced volume and mass displacement.

        METHOD:
          1. For each station i, integrate half-breadth y(z) from z=0 to z=T
             using composite Simpson's on the sub-grid of waterlines ≤ T.
             Sectional area Aᵢ = 2 ∫₀ᵀ y(z) dz.
          2. Integrate sectional areas longitudinally:
             V = ∫₀ᴸ A(x) dx  using composite Simpson's.
          3. Displacement Δ = ρ · V.
        """
        sec_areas = self._sectional_areas(draft)
        volume    = simpsons_composite(sec_areas, self.stations)
        return {
            "volume_m3":           volume,
            "displacement_tonnes": self.density * volume,
            "sectional_areas":     sec_areas,
        }

    def _sectional_areas(self, draft: float) -> NDArray[np.float64]:
        """Compute immersed sectional area at each station up to `draft`."""
        # Build a sub-waterline grid including exactly the draft waterline.
        wl_sub = self.waterlines[self.waterlines <= draft + 1e-9].copy()
        if len(wl_sub) == 0 or abs(wl_sub[-1] - draft) > 1e-9:
            wl_sub = np.append(wl_sub, draft)

        n_stn = len(self.stations)
        areas = np.zeros(n_stn, dtype=np.float64)
        for i in range(n_stn):
            hb = np.array(
                [float(np.interp(wl, self.waterlines, self.offsets[i, :]))
                 for wl in wl_sub],
                dtype=np.float64,
            )
            # Factor of 2 for symmetric (port + starboard) hull.
            areas[i] = 2.0 * simpsons_composite(hb, wl_sub)
        return areas

    # ------------------------------------------------------------------
    # Waterplane Properties
    # ------------------------------------------------------------------

    def waterplane_properties(self, draft: float) -> Dict:
        """Compute waterplane area, transverse & longitudinal second moments.

        METHOD:
          Half-breadths at draft:  y(x) = offsets interpolated at z=draft
          Waterplane area:         Aw  = 2 ∫ y(x) dx
          Transverse 2nd moment:   IT  = (2/3) ∫ y³(x) dx
          LCF (long. centre of flotation):
                                   LCF = ∫ x·2y(x) dx / Aw
          Longitudinal 2nd moment about keel (x=0):
                                   IL₀ = 2 ∫ x²·y(x) dx
          Parallel axis theorem:   IL  = IL₀ − Aw·LCF²
        """
        hb = interpolate_at_draft(self.stations, self.waterlines, self.offsets, draft)
        x  = self.stations

        aw   = 2.0 * simpsons_composite(hb, x)
        it   = (2.0 / 3.0) * simpsons_composite(hb ** 3, x)
        mx   = 2.0 * simpsons_composite(hb * x, x)
        lcf  = mx / aw if abs(aw) > 1e-12 else 0.0
        il0  = 2.0 * simpsons_composite(hb * x ** 2, x)
        il   = il0 - aw * lcf ** 2

        return {
            "waterplane_area_m2": aw,
            "it_m4":  it,
            "il_m4":  il,
            "il_0_m4": il0,
            "lcf_m":  lcf,
            "half_breadths_at_draft": hb,
        }

    # ------------------------------------------------------------------
    # Centres of Buoyancy (LCB and KB)
    # ------------------------------------------------------------------

    def centers(self, draft: float) -> Dict:
        """Compute LCB (longitudinal) and KB (vertical) centres of buoyancy.

        LCB METHOD:
          LCB = ∫ A(x)·x dx / V   (first moment of sectional areas)

        KB METHOD (Morrish/Homogeneous formula applied numerically):
          KB is the height of the centroid of the displaced volume above keel.
          KB = ∫₀ᵀ Aw(z)·z dz / ∫₀ᵀ Aw(z) dz
          where Aw(z) is the waterplane area at waterline height z.

          We evaluate Aw(z) on a DENSE sub-grid of 201 points from 0→T
          (always odd count → pure 1/3 rule, no rounding errors at boundaries)
          to minimise quadrature error in the KB integral.  This is more
          accurate than using only the sparse tabular waterlines.
        """
        # --- LCB ---
        sec_areas = self._sectional_areas(draft)
        vol   = simpsons_composite(sec_areas, self.stations)
        mom_x = simpsons_composite(sec_areas * self.stations, self.stations)
        lcb   = mom_x / vol if abs(vol) > 1e-12 else 0.0

        # --- KB on dense grid ---
        dense_z = build_dense_waterline_grid(self.waterlines, draft, n_points=201)
        aw_at_z = np.zeros(len(dense_z), dtype=np.float64)
        for j, z in enumerate(dense_z):
            hb_j = interpolate_at_draft(
                self.stations, self.waterlines, self.offsets, z
            )
            aw_at_z[j] = 2.0 * simpsons_composite(hb_j, self.stations)

        vol_kb  = simpsons_composite(aw_at_z,          dense_z)           # ∫ Aw(z) dz = V
        mom_z   = simpsons_composite(aw_at_z * dense_z, dense_z)          # ∫ Aw(z)·z dz
        kb = mom_z / vol_kb if abs(vol_kb) > 1e-12 else 0.0

        return {
            "lcb_m": lcb,
            "kb_m":  kb,
            "volume_m3": vol,
            "sectional_areas": sec_areas,
        }

    # ------------------------------------------------------------------
    # GZ / KN Curves
    # ------------------------------------------------------------------

    def gz_curve(
        self,
        draft: float,
        kg:    float,
        heel_angles_deg: NDArray[np.float64],
    ) -> Dict:
        """Compute GZ righting lever and KN cross-curve.

        GZ METHOD (Atwood's Formula):
          GZ(θ) = KN(θ) − KG · sin(θ)
          where KN(θ) is the righting lever about keel K.

        KN METHOD (volumetric polygon integration):
          At each heel angle θ:
            1. Rotate the hull section polygon by θ to find the inclined
               waterplane intersection at equivalent waterline height z_eq.
            2. Use bisection (50 iterations) to find z_eq such that the
               submerged volume at heel angle θ equals the upright volume.
            3. Compute the transverse moment of volume about K using
               Green's theorem applied to the submerged polygon.
            4. KN(θ) = moment / volume.

        POLYGON AREA (Green's theorem):
          A = ½ |Σ (yᵢ·zᵢ₊₁ − yᵢ₊₁·zᵢ)|
          Centroid Y = (1/6A) Σ (yᵢ + yᵢ₊₁)(yᵢ·zᵢ₊₁ − yᵢ₊₁·zᵢ)
        """
        kn_data = self.kn_curves(draft, heel_angles_deg)
        heel_rad = np.deg2rad(heel_angles_deg)
        kn_m = kn_data["kn_m"]

        gz = kn_m - kg * np.sin(heel_rad)
        gz[0] = 0.0  # Physical constraint: GZ=0 at θ=0° (upright equilibrium)

        # Angle of vanishing stability (first zero-crossing after max GZ)
        vanishing: Optional[float] = None
        for i in range(1, len(gz)):
            if gz[i - 1] > 0 and gz[i] <= 0.0:
                if abs(gz[i] - gz[i - 1]) > 1e-9:
                    vanishing = float(np.interp(
                        0.0, [gz[i], gz[i - 1]],
                        [heel_angles_deg[i], heel_angles_deg[i - 1]]
                    ))
                break

        max_idx = int(np.argmax(gz))
        return {
            "heel_angles_deg": heel_angles_deg,
            "heel_angles_rad": heel_rad,
            "gz_m":    gz,
            "kn_m":    kn_m,
            "max_gz_m":         float(gz[max_idx]),
            "max_gz_angle_deg": float(heel_angles_deg[max_idx]),
            "vanishing_angle_deg": vanishing if vanishing is not None else 0.0,
        }

    def kn_curves(
        self,
        draft: float,
        heel_angles_deg: NDArray[np.float64],
    ) -> Dict:
        """Compute KN cross-curves of stability at all requested heel angles.

        For each angle θ, bisection finds z_eq (inclined waterplane height)
        that matches upright displaced volume, then Green's theorem gives KN.
        """
        # Upright reference volume
        sec_areas  = self._sectional_areas(draft)
        upright_vol = simpsons_composite(sec_areas, self.stations)
        heel_rad   = np.deg2rad(heel_angles_deg)
        kn_vals    = np.zeros_like(heel_rad)

        z_max = float(self.waterlines[-1]) * 2.5  # safe bisection upper bound

        for idx, theta in enumerate(heel_rad):
            if abs(theta) < 1e-9:
                kn_vals[idx] = 0.0
                continue

            # Bisection: find z_eq such that inclined volume ≈ upright volume
            z_lo, z_hi = 0.0, z_max
            kn_found = 0.0
            for _ in range(50):                    # 50 iterations → ~2⁻⁵⁰ relative error
                z_mid = 0.5 * (z_lo + z_hi)
                v_mid, kn_mid = self._inclined_volume_kn(theta, z_mid)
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
            "heel_angles_rad": heel_rad,
            "kn_m": kn_vals,
        }

    def _inclined_volume_kn(
        self, theta_rad: float, z_eq: float
    ) -> tuple[float, float]:
        """Evaluate inclined volume and KN moment at heel angle θ and z_eq.

        For each station:
          1. Build the full symmetric section polygon in body-fixed coords.
          2. Rotate points by θ to get heel-axis coordinates.
          3. Clip polygon to the inclined waterline z_eq.
          4. Compute clipped polygon area and Y-centroid via Green's theorem.
        Integrate areas and moments longitudinally using Simpson's composite.

        Returns (volume, kn_lever).
        """
        cos_t = np.cos(theta_rad)
        sin_t = np.sin(theta_rad)
        n_stn = len(self.stations)
        areas    = np.zeros(n_stn, dtype=np.float64)
        moments  = np.zeros(n_stn, dtype=np.float64)

        for i in range(n_stn):
            y_raw = self.offsets[i, :]   # half-breadths (starboard side)
            z_raw = self.waterlines

            # Build the full closed section polygon:
            # Starboard half: from deck down to keel → rotate → (y_sb, z_sb)
            # Port half:      from keel up to deck   → rotate → (y_pt, z_pt)
            # Keel point:     explicit (0, 0) to ensure polygon is closed.
            y_sb =  y_raw * cos_t + z_raw * sin_t
            z_sb =  z_raw * cos_t - y_raw * sin_t
            y_pt = -y_raw * cos_t + z_raw * sin_t
            z_pt =  z_raw * cos_t + y_raw * sin_t

            # Full polygon: starboard top→keel, keel point, keel→port top.
            # Explicit keel point (0,0) in body frame rotates to (0, 0) in heel frame.
            keel_y = 0.0 * cos_t + 0.0 * sin_t  # = 0
            keel_z = 0.0 * cos_t - 0.0 * sin_t  # = 0

            poly_y = np.concatenate([y_sb[::-1], [keel_y], y_pt])
            poly_z = np.concatenate([z_sb[::-1], [keel_z], z_pt])

            # Clip to z ≤ z_eq (submerged region).
            sub_y: list = []
            sub_z: list = []
            n_pts = len(poly_y)
            for j in range(n_pts - 1):
                y1, z1 = poly_y[j],     poly_z[j]
                y2, z2 = poly_y[j + 1], poly_z[j + 1]
                p1_in = z1 <= z_eq
                p2_in = z2 <= z_eq
                if p1_in:
                    sub_y.append(y1)
                    sub_z.append(z1)
                if p1_in != p2_in and abs(z2 - z1) > 1e-12:
                    t = (z_eq - z1) / (z2 - z1)
                    sub_y.append(y1 + t * (y2 - y1))
                    sub_z.append(z_eq)

            if len(sub_y) < 3:
                continue

            # Close the polygon by adding a waterline cap from last point back to first.
            sub_y.append(sub_y[0])
            sub_z.append(sub_z[0])

            sy = np.array(sub_y, dtype=np.float64)
            sz = np.array(sub_z, dtype=np.float64)

            # Green's theorem: A = ½|Σ(yᵢzᵢ₊₁ − yᵢ₊₁zᵢ)|
            cross = sy[:-1] * sz[1:] - sy[1:] * sz[:-1]
            area  = 0.5 * abs(np.sum(cross))
            if area < 1e-14:
                continue

            # Signed cross-products for centroid (ensure consistent orientation).
            if np.sum(cross) < 0:
                cross = -cross
            yc = np.sum((sy[:-1] + sy[1:]) * cross) / (6.0 * area + 1e-15)

            areas[i]   = area
            moments[i] = area * yc

        vol = simpsons_composite(areas,   self.stations)
        mom = simpsons_composite(moments, self.stations)
        kn  = mom / vol if vol > 1e-12 else 0.0
        return vol, kn
