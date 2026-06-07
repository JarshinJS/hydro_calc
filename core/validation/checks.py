"""Physical validation checks for hydrostatics and integrity limits."""

import numpy as np
from numpy.typing import NDArray
from typing import List

def validate_geometry(offsets: NDArray[np.float64]) -> List[str]:
    """Check raw geometric integrity of the offset table."""
    warns = []
    if np.any(offsets < 0):
        warns.append("Negative half-breadths detected. Results may be physically invalid.")
    return warns

def validate_hydrostatics(volume: float, gm: float) -> List[str]:
    """Check macro outputs of intact stability computation."""
    warns = []
    if volume <= 1e-9:
        warns.append("Computed volume of displacement is zero or negative.")
    
    if gm < 0.0:
        warns.append(f"Negative initial stability (GM = {gm:.3f} m). Vessel is unstable upright.")
    elif gm > 100.0:
        warns.append(f"Unrealistically high GM detected ({gm:.3f} m). Check offset dimension scaling.")
        
    return warns
