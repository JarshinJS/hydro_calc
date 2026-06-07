"""Validate offset table data before computation.

Checks dimensional consistency, missing values, monotonicity, and
minimum data requirements for meaningful hydrostatic analysis.
"""

from dataclasses import dataclass, field
from typing import List

import numpy as np
from numpy.typing import NDArray


@dataclass
class ValidationResult:
    """Container for validation outcomes."""
    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def validate_offset_data(
    stations: NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets: NDArray[np.float64],
) -> ValidationResult:
    """Validate the offset table data.

    Checks performed:
        1. offsets is a 2-D array
        2. Row count matches stations, column count matches waterlines
        3. No NaN values in stations, waterlines, or offsets
        4. At least 3 stations and 2 waterlines
        5. Warns on negative offsets and non-monotonic coordinates

    Args:
        stations: 1-D array of station positions.
        waterlines: 1-D array of waterline heights.
        offsets: 2-D array of half-breadths.

    Returns:
        ValidationResult with is_valid flag and error/warning lists.
    """
    result = ValidationResult()

    # --- Dimensionality ---
    if offsets.ndim != 2:
        result.is_valid = False
        result.errors.append(
            f"Offsets must be a 2-D array, got {offsets.ndim}-D."
        )
        return result

    if offsets.shape[0] != len(stations):
        result.is_valid = False
        result.errors.append(
            f"Station count ({len(stations)}) ≠ offset row count "
            f"({offsets.shape[0]})."
        )

    if offsets.shape[1] != len(waterlines):
        result.is_valid = False
        result.errors.append(
            f"Waterline count ({len(waterlines)}) ≠ offset column count "
            f"({offsets.shape[1]})."
        )

    # --- NaN checks ---
    nan_count = int(np.sum(np.isnan(offsets)))
    if nan_count > 0:
        result.is_valid = False
        result.errors.append(
            f"Offset table contains {nan_count} missing (NaN) value(s)."
        )

    if np.any(np.isnan(stations)):
        result.is_valid = False
        result.errors.append("Station positions contain NaN values.")

    if np.any(np.isnan(waterlines)):
        result.is_valid = False
        result.errors.append("Waterline heights contain NaN values.")

    # --- Negative offsets (warning, not error) ---
    if not np.all(np.isnan(offsets)) and np.nanmin(offsets) < 0:
        result.warnings.append(
            "Offset table contains negative values — treating as signed offsets."
        )

    # --- Monotonicity warnings ---
    if len(stations) >= 2 and not (
        np.all(np.diff(stations) > 0) or np.all(np.diff(stations) < 0)
    ):
        result.warnings.append(
            "Station positions are not monotonically ordered."
        )

    if len(waterlines) >= 2 and not np.all(np.diff(waterlines) > 0):
        result.warnings.append(
            "Waterline heights are not in ascending order."
        )

    # --- Minimum data ---
    if len(stations) < 3:
        result.is_valid = False
        result.errors.append(
            "At least 3 stations are required for meaningful analysis."
        )

    if len(waterlines) < 2:
        result.is_valid = False
        result.errors.append("At least 2 waterlines are required.")

    return result
