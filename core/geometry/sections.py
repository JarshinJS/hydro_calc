"""Geometry reconstruction from grouped 3D scattered sections."""

from typing import Dict, List, Tuple, Callable
import numpy as np

from core.numerics.integration import simpsons_nonuniform, trapezoidal_nonuniform


def _build_interpolator(pts: List[Tuple[float, float]]) -> Callable[[float], float]:
    """Generates a strict linear interpolator f(z) -> y for a single physical section.
    
    Safe bounded linear interpolation is used to map sparse coordinates natively 
    preventing non-physical splines wobbling beyond mathematical boundary elements.
    If the requested Z sits above the maximum coordinate deck, we bound it directly 
    to the extreme local deck half-breadth (straight-sided). Default hull origin Z 
    anchors at 0 if floating above bounds.
    """
    y_vals = np.array([p[0] for p in pts], dtype=np.float64)
    z_vals = np.array([p[1] for p in pts], dtype=np.float64)

    def f(z: float) -> float:
        if z < z_vals[0]:
            return 0.0 # Bounded to Keel
        if z > z_vals[-1]:
            # Extrapolate straight-sided up to the infinite bounds
            return float(y_vals[-1])
        return float(np.interp(z, z_vals, y_vals))
        
    return f


def compute_sectional_areas(sections: Dict[float, List[Tuple[float, float]]]) -> Dict[float, float]:
    """Computes exact integrated $A(x) = 2 \\times \\int_0^T y(z) dz$ iteratively.
    
    This function inherently computes the total area of the fully submerged 
    raw outline explicitly stored inside the grouped definitions.
    """
    areas = {}
    
    for stn_x, pts in sections.items():
        if len(pts) < 2:
            areas[stn_x] = 0.0
            continue
            
        y_vals = np.array([p[0] for p in pts])
        z_vals = np.array([p[1] for p in pts])
        
        # Rigorous fallback to numeric Trapezoids for unstructured non-uniform points to prevent 
        # standard offset assumptions violating raw data bounds.
        areas[stn_x] = 2.0 * trapezoidal_nonuniform(y_vals, z_vals)
        
    return areas

def compute_sectional_areas_at_draft(
    sections: Dict[float, List[Tuple[float, float]]], draft: float
) -> Dict[float, float]:
    """Truncated geometric section area evaluation locked identically to a buoyant waterline T."""
    areas = {}
    
    for stn_x, pts in sections.items():
        if len(pts) < 2:
            areas[stn_x] = 0.0
            continue
            
        z_raw = np.array([p[1] for p in pts])
        
        # Sub-slice points exactly underneath buoyant sinkage draft
        sub_z = z_raw[z_raw <= draft].copy()
        
        if len(sub_z) == 0 or abs(sub_z[-1] - draft) > 1e-9:
            sub_z = np.append(sub_z, draft)
            
        f_y = _build_interpolator(pts)
        sub_y = np.array([f_y(z) for z in sub_z])
        
        areas[stn_x] = 2.0 * trapezoidal_nonuniform(sub_y, sub_z)
        
    return areas

def extract_waterplane_scattered(
    sections: Dict[float, List[Tuple[float, float]]], draft: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates continuous geometric breadth bounds traversing arbitrary coordinate groups."""
    stations = []
    breadths = []
    
    for stn_x, pts in sections.items():
        f_y = _build_interpolator(pts)
        stations.append(stn_x)
        breadths.append(f_y(draft))
        
    return np.array(stations), np.array(breadths)
