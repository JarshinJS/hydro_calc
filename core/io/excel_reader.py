"""Read ship offset tables from Excel/CSV files.

Upgraded Robust IO Parser:
- Reads blindly through unstructured noise.
- Auto-detects mathematical axes inside messy tables utilizing monotonic vector hunting.
- Handles mixed data types, string spaces, and unindexed grids natively.
"""

import os
from typing import Dict, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def read_offset_table(file_path: str) -> Dict[str, Any]:
    """Read a messy offset table and return structured data dictionary.

    Args:
        file_path: Path to an Excel (.xlsx/.xls) or CSV (.csv) file.

    Returns:
        Dict containing:
            stations: 1-D array of station positions (x)
            waterlines: 1-D array of waterline heights (z)
            offsets: 2-D array of half-breadths y(x, z)
            dx: station spacing array
            dz: waterline spacing array
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    # 1. Blind load without assuming any structure headers
    if ext in ('.xlsx', '.xls'):
        df = pd.read_excel(file_path, header=None, index_col=None, engine='openpyxl')
    elif ext == '.csv':
        df = pd.read_csv(file_path, header=None, index_col=None)
        if len(df.columns) <= 1:
            df = pd.read_csv(file_path, header=None, index_col=None, sep=';')
    else:
        raise ValueError(f"Unsupported file format: {ext}. Use .xlsx, .xls, or .csv.")

    # 2. Coerce string garbage strictly to NaN
    num_df = df.apply(pd.to_numeric, errors='coerce')

    # 3. Vector Hunting: Find monotonic axes forming the matrix grid
    row_cands = []
    for r in num_df.index:
        vals = num_df.loc[r].dropna()
        if len(vals) > 2 and (vals.is_monotonic_increasing or vals.is_monotonic_decreasing):
            span = abs(float(np.max(vals)) - float(np.min(vals)))
            row_cands.append((r, len(vals), span))

    col_cands = []
    for c in num_df.columns:
        vals = num_df[c].dropna()
        if len(vals) > 2 and (vals.is_monotonic_increasing or vals.is_monotonic_decreasing):
            span = abs(float(np.max(vals)) - float(np.min(vals)))
            col_cands.append((c, len(vals), span))

    if not row_cands or not col_cands:
        raise ValueError(
            "Could not auto-detect strictly monotonic table axes in the file. "
            "Please ensure there is a clear numeric row/column of station and waterline positions."
        )

    # Sort logic: primary key = length of vector, secondary = physical span
    row_cands.sort(key=lambda x: (x[1], x[2]), reverse=True)
    col_cands.sort(key=lambda x: (x[1], x[2]), reverse=True)

    h_idx = row_cands[0][0]
    v_idx = col_cands[0][0]

    raw_h = num_df.loc[h_idx]
    raw_v = num_df[v_idx]

    # Exclude the intersecting cell itself which is usually 0, empty, or a label
    valid_cols = [c for c in raw_h.dropna().index if c != v_idx]
    valid_rows = [r for r in raw_v.dropna().index if r != h_idx]

    if not valid_cols or not valid_rows:
        raise ValueError("Matrix intersection parsing failed. Format mismatch.")

    # 4. Extract the bounded intersection block
    inner_df = num_df.loc[valid_rows, valid_cols]

    # 5. Interpolate mathematical voids and nan cavities
    inner_df = inner_df.interpolate(method='linear', axis=1, limit_direction='both')
    inner_df = inner_df.interpolate(method='linear', axis=0, limit_direction='both')
    inner_df = inner_df.fillna(0.0)

    h_axis = raw_h[valid_cols].values.astype(np.float64)
    v_axis = raw_v[valid_rows].values.astype(np.float64)
    matrix = inner_df.values.astype(np.float64)

    # 6. Differentiate physical assignments via length span
    span_h = abs(np.max(h_axis) - np.min(h_axis))
    span_v = abs(np.max(v_axis) - np.min(v_axis))

    if span_h >= span_v:
        stations = h_axis
        waterlines = v_axis
        offsets = matrix.T
    else:
        stations = v_axis
        waterlines = h_axis
        offsets = matrix

    # 7. Strictly monotonic sorting bounds
    st_sort = np.argsort(stations)
    wl_sort = np.argsort(waterlines)

    stations = stations[st_sort]
    waterlines = waterlines[wl_sort]
    offsets = offsets[st_sort, :]
    offsets = offsets[:, wl_sort]

    dx = np.diff(stations)
    dz = np.diff(waterlines)

    return {
        "stations": stations,
        "waterlines": waterlines,
        "offsets": offsets,
        "dx": dx,
        "dz": dz
    }
