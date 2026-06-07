"""
Ship offset table parsers — dedicated service layer for the HydroHackathon engine.

This module provides three primary entry points:

  parse_hackathon_csv()    : Hard-wired parser for the specific CSV companion file
      '69ec3fe06117b_HydroHackathon_PS_File(1).xlsx - Offset data.csv'
      which has 3 comma-only header lines then a compound two-row table header,
      plus Stern/Stem end-profile coordinates in rows 16-24.

  parse_hackathon_excel()  : Hard-wired parser for the corresponding .xlsx source.

  parse_generic_offset_csv(): Flexible fallback for standard rectangular CSV
      offset tables with a configurable skiprows value.

All parsers return a `ShipOffsetData` dataclass used by HydrostaticsEngine.

METHODOLOGY NOTE (for submission report):
  The hackathon CSV has a unique compound-header structure that conventional
  Pandas parsers cannot handle automatically.  We parse it deterministically
  using explicit row/column slicing after a fixed skiprows=3, which skips the
  three lines that contain only commas (metadata / Excel export artefacts).

  The Stern and Stem profile coordinates stored as '(x,y,z)' strings in
  Columns 3 and 6 (rows 16–24 relative to the start of the data block, or
  rows 19–27 of the raw file) are extracted with regex and used to close the
  hull geometry at bow and stern — important for accurate KN polygon integration.
"""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class ShipOffsetData:
    """Structured container for a parsed ship offset table.

    Attributes
    ----------
    stations : NDArray[float64]
        Longitudinal station X-positions in metres, shape (N_stations,),
        sorted ascending from AP toward FP.
    waterlines : NDArray[float64]
        Waterline heights above baseline in metres, shape (N_waterlines,),
        sorted ascending from keel (0) upward.
    offsets : NDArray[float64]
        Half-breadth matrix in metres, shape (N_stations, N_waterlines).
        offsets[i, j] = half-breadth at station i, waterline j.
    particulars : Dict[str, float]
        Derived main particulars:
            lbp_m   — Length Between Perpendiculars
            beam_m  — Maximum moulded breadth (2 × max half-breadth)
            depth_m — Moulded depth (max waterline label height, e.g. WL-K)
            t_max_m — Maximum draft available in the offset table
    source_file : str
        Original file path for traceability.
    wl_labels : list[str]
        Human-readable waterline labels (e.g. ['0', 'A', 'B', …'K']).
    stern_profile : list[tuple[float,float,float]]
        Parsed (x, y, z) coordinates of the stern/AP profile.
        Used to close the hull polygon at the aft end.
    stem_profile : list[tuple[float,float,float]]
        Parsed (x, y, z) coordinates of the stem/FP profile.
        Used to close the hull polygon at the forward end.
    """
    stations:      NDArray[np.float64]
    waterlines:    NDArray[np.float64]
    offsets:       NDArray[np.float64]
    particulars:   Dict[str, float]     = field(default_factory=dict)
    source_file:   str                  = ""
    wl_labels:     List[str]            = field(default_factory=list)
    stern_profile: List[Tuple]          = field(default_factory=list)
    stem_profile:  List[Tuple]          = field(default_factory=list)


# ---------------------------------------------------------------------------
# Regex helper: parse "(x,y,z)" or "x,y,z" strings
# ---------------------------------------------------------------------------

_XYZ_RE = re.compile(
    r"\(?\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)?"
)

def _parse_xyz(cell: str) -> Optional[Tuple[float, float, float]]:
    """Extract (x, y, z) from a string like '13.73,0,0.18' or '(13.73,0,0.18)'."""
    if not isinstance(cell, str):
        return None
    m = _XYZ_RE.search(cell.strip())
    if m:
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    return None


# ---------------------------------------------------------------------------
# Hackathon CSV parser (primary target)
# ---------------------------------------------------------------------------

def parse_hackathon_csv(file_path: str) -> ShipOffsetData:
    """Parse the HydroHackathon offset-data CSV with exact structure awareness.

    CSV LAYOUT (0-based row indices AFTER skiprows=3):
    ┌──────┬──────────────────────────────────────────────────────────────────┐
    │ Row  │ Content                                                          │
    ├──────┼──────────────────────────────────────────────────────────────────┤
    │  0   │ [,, STN Spacing, X₀, X₁, …, X₂₁]  ← Station X-positions (m)   │
    │  1   │ [, STN/WL, WL Spacing, Z₀, Z₁, …] ← Waterline heights (m)     │
    │  2   │ [, '0', 0, hb₀₀, hb₀₁, …]         ← WL=0 half-breadths (m)   │
    │  3   │ [, 'A', 2.192, hb₁₀, hb₁₁, …]     ← WL=A half-breadths       │
    │ ...  │ ...                                                              │
    │  12  │ [, 'K', 37.269, hb₁₁₀, …]          ← WL=K half-breadths       │
    │  13  │ (empty)                                                          │
    │  14  │ Coordinates header                                               │
    │  15  │ STERN / STEM labels                                              │
    │  16  │ [,, , "(x,y,z)", ,, "(x,y,z)"]     ← Stern col3, Stem col6    │
    │ ...  │ (repeated for each waterline profile point)                      │
    │  24  │ last stern/stem point                                            │
    └──────┴──────────────────────────────────────────────────────────────────┘

    COLUMN INDEX MAP (0-based):
      Col 0  : ignored (blank)
      Col 1  : WL label string ('0', 'A', 'B', …, 'K')
      Col 2  : WL height / Z-coord (numeric)
      Col 3+ : half-breadth values for each station, or Stern xyz strings
      Col 6+ : Stem xyz strings (in the stern/stem section)

    Parameters
    ----------
    file_path : str — path to the CSV file.

    Returns
    -------
    ShipOffsetData
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    # -----------------------------------------------------------------------
    # 1. Load raw — no header, no index, skip the 3 comma-only header lines.
    # -----------------------------------------------------------------------
    df_raw = pd.read_csv(
        file_path,
        header=None,
        index_col=None,
        skiprows=3,
        dtype=str,          # Load everything as string — we will coerce selectively.
        keep_default_na=False,
    )

    # -----------------------------------------------------------------------
    # 2. Extract Station X-positions from Row 0, Columns 3 onward.
    #    Row 0: [, , "STN Spacing", "0", "9.98225", …, "399.29"]
    # -----------------------------------------------------------------------
    stn_raw = df_raw.iloc[0, 3:]
    stations = pd.to_numeric(stn_raw, errors='coerce').dropna().values.astype(np.float64)

    # -----------------------------------------------------------------------
    # 3. Extract Waterline heights from Row 1, Columns 3 onward.
    #    Row 1: [, "STN/WL", "WL Spacing", "0", "0.25", …, "10.0"]
    # -----------------------------------------------------------------------
    wl_raw = df_raw.iloc[1, 3:]
    waterlines = pd.to_numeric(wl_raw, errors='coerce').dropna().values.astype(np.float64)

    # -----------------------------------------------------------------------
    # 4. Extract WL labels from Column 1, Rows 2 onward.
    #    Each label is '0', 'A', 'B', …, 'K' identifying the waterline.
    # -----------------------------------------------------------------------
    n_wl  = len(waterlines)
    n_stn = len(stations)

    label_series = df_raw.iloc[2 : 2 + n_wl, 1]
    wl_labels = label_series.fillna("").astype(str).str.strip().tolist()

    # -----------------------------------------------------------------------
    # 5. Extract the half-breadth offset matrix.
    #    Rows 2..(2+n_wl-1), Columns 3..(3+n_stn-1)
    #    Each row corresponds to one waterline; each column to one station.
    # -----------------------------------------------------------------------
    raw_matrix = df_raw.iloc[2 : 2 + n_wl, 3 : 3 + n_stn].copy()
    raw_matrix = raw_matrix.apply(pd.to_numeric, errors='coerce')

    # Fill NaN voids (sparse entries, export artifacts) with bilinear interpolation.
    # Physical assumption: half-breadth varies smoothly between adjacent stations/WLs.
    raw_matrix = raw_matrix.interpolate(method='linear', axis=1, limit_direction='both')
    raw_matrix = raw_matrix.interpolate(method='linear', axis=0, limit_direction='both')
    raw_matrix = raw_matrix.fillna(0.0)

    # Transpose: raw_matrix rows=waterlines, cols=stations
    # → offsets[i, j] = half-breadth at station i, waterline j
    offsets = raw_matrix.values.T.astype(np.float64)
    offsets = np.clip(offsets, 0.0, None)   # enforce physical non-negativity

    # -----------------------------------------------------------------------
    # 6. Sort both axes ascending (defensive against export ordering).
    # -----------------------------------------------------------------------
    stn_idx = np.argsort(stations)
    wl_idx  = np.argsort(waterlines)
    stations   = stations[stn_idx]
    waterlines = waterlines[wl_idx]
    offsets    = offsets[stn_idx, :][:, wl_idx]

    # -----------------------------------------------------------------------
    # 7. Parse Stern/Stem end-profile coordinates.
    #    Rows 16..24 (relative to data start), Col 3 = Stern, Col 6 = Stem.
    #    Cells contain "(x,y,z)" strings, e.g. "13.73,0,0.18".
    #
    #    METHODOLOGY NOTE:
    #      These profile points define the physical hull boundary at AP and FP,
    #      where the half-breadth table tapers to zero.  They are used to:
    #        a) Accurately close the KN polygon at bow and stern.
    #        b) Verify that the offset table stations align with the physical
    #           hull extents (AP at x≈0, FP at x≈LBP).
    # -----------------------------------------------------------------------
    stern_profile: List[Tuple[float, float, float]] = []
    stem_profile:  List[Tuple[float, float, float]] = []

    stern_stem_start = 16    # first data row of the stern/stem section
    stern_stem_end   = min(25, len(df_raw))  # up to row 24 inclusive

    for row_idx in range(stern_stem_start, stern_stem_end):
        row = df_raw.iloc[row_idx]

        # Stern: Column 3
        if len(row) > 3:
            pt = _parse_xyz(str(row.iloc[3]))
            if pt is not None:
                stern_profile.append(pt)

        # Stem: Column 6
        if len(row) > 6:
            pt = _parse_xyz(str(row.iloc[6]))
            if pt is not None:
                stem_profile.append(pt)

    # -----------------------------------------------------------------------
    # 8. Derive main particulars.
    # -----------------------------------------------------------------------
    # Moulded depth: the WL label 'K' corresponds to the largest waterline
    # height (37.269m), which is the deck height — larger than any draft we
    # would normally compute at.  We store it as depth_m for reference.
    depth_m = float(waterlines[-1])

    # If we successfully parsed the WL labels, try to find the 'K' label
    # which marks the structural deck (highest WL height in the table).
    # In the hackathon file, WL-K is the last waterline row.
    particulars = _extract_main_particulars(stations, waterlines, offsets)
    particulars['depth_m'] = depth_m   # overwrite with actual structural depth

    return ShipOffsetData(
        stations=stations,
        waterlines=waterlines,
        offsets=offsets,
        particulars=particulars,
        source_file=os.path.abspath(file_path),
        wl_labels=wl_labels,
        stern_profile=stern_profile,
        stem_profile=stem_profile,
    )


# ---------------------------------------------------------------------------
# Hackathon Excel parser (secondary target — same data, .xlsx format)
# ---------------------------------------------------------------------------

def parse_hackathon_excel(file_path: str) -> ShipOffsetData:
    """Parse the HydroHackathon offset table Excel file deterministically.

    Excel layout (0-based row indices, raw load with header=None):
        Rows 0-2  : Empty / metadata rows (skipped)
        Row 3     : [NaN, NaN, 'STN Spacing', X₀, X₁, …, X₂₁]
        Row 4     : [NaN, 'STN/WL', 'WL Spacing', Z₀, Z₁, …]
        Rows 5-15 : Half-breadth data (one row per waterline)
        Rows 17+  : Supplementary Stern/Stem coordinate strings

    Parameters
    ----------
    file_path : str — path to the .xlsx file.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Excel file not found: {file_path}")

    df_raw = pd.read_excel(
        file_path,
        header=None,
        index_col=None,
        engine="openpyxl",
    )

    # Station X-positions (row 3, cols 3+)
    stn_raw  = pd.to_numeric(df_raw.iloc[3, 3:], errors="coerce")
    stations = stn_raw.dropna().values.astype(np.float64)

    # Waterline heights (row 4, cols 3+)
    wl_raw     = pd.to_numeric(df_raw.iloc[4, 3:], errors="coerce")
    waterlines = wl_raw.dropna().values.astype(np.float64)

    n_wl  = len(waterlines)
    n_stn = len(stations)

    # WL labels from col 1, rows 5+
    wl_labels = (
        df_raw.iloc[5 : 5 + n_wl, 1]
        .fillna("").astype(str).str.strip().tolist()
    )

    # Half-breadth matrix
    raw_matrix = df_raw.iloc[5 : 5 + n_wl, 3 : 3 + n_stn].copy()
    raw_matrix = raw_matrix.apply(pd.to_numeric, errors="coerce")
    raw_matrix = raw_matrix.interpolate(method="linear", axis=1, limit_direction="both")
    raw_matrix = raw_matrix.interpolate(method="linear", axis=0, limit_direction="both")
    raw_matrix = raw_matrix.fillna(0.0)

    offsets = raw_matrix.values.T.astype(np.float64)
    offsets = np.clip(offsets, 0.0, None)

    # Sort
    stn_idx = np.argsort(stations)
    wl_idx  = np.argsort(waterlines)
    stations   = stations[stn_idx]
    waterlines = waterlines[wl_idx]
    offsets    = offsets[stn_idx, :][:, wl_idx]

    # Stern/Stem from rows 19-27 (absolute), Col 3 = Stern, Col 6 = Stem
    stern_profile: List[Tuple[float, float, float]] = []
    stem_profile:  List[Tuple[float, float, float]] = []
    for row_idx in range(19, min(28, len(df_raw))):
        row = df_raw.iloc[row_idx]
        if len(row) > 3:
            pt = _parse_xyz(str(row.iloc[3]))
            if pt:
                stern_profile.append(pt)
        if len(row) > 6:
            pt = _parse_xyz(str(row.iloc[6]))
            if pt:
                stem_profile.append(pt)

    particulars = _extract_main_particulars(stations, waterlines, offsets)

    return ShipOffsetData(
        stations=stations,
        waterlines=waterlines,
        offsets=offsets,
        particulars=particulars,
        source_file=os.path.abspath(file_path),
        wl_labels=wl_labels,
        stern_profile=stern_profile,
        stem_profile=stem_profile,
    )


# ---------------------------------------------------------------------------
# Generic CSV parser
# ---------------------------------------------------------------------------

def parse_generic_offset_csv(
    file_path: str,
    skiprows: int = 0,
    sep: str = ",",
) -> ShipOffsetData:
    """Parse a standard rectangular CSV offset table.

    Expected layout (after skipping `skiprows` lines):
      - First column  : Station X-positions (numeric)
      - First row     : Waterline heights   (numeric column headers)
      - Inner cells   : Half-breadth values (numeric)

    Uses monotonic-vector detection to locate the axis rows/columns,
    making it resilient to minor formatting variations.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    df_raw = pd.read_csv(
        file_path, header=None, index_col=None,
        skiprows=skiprows, sep=sep,
    )
    num_df = df_raw.apply(pd.to_numeric, errors="coerce")

    # Find first monotonic-increasing column (station positions)
    stn_col = None
    for c in num_df.columns:
        col_vals = num_df[c].dropna()
        if len(col_vals) > 2 and col_vals.is_monotonic_increasing:
            stn_col = c
            break

    # Find first monotonic-increasing row (waterline heights)
    wl_row = None
    for r in num_df.index:
        row_vals = num_df.loc[r].dropna()
        if len(row_vals) > 2 and row_vals.is_monotonic_increasing:
            wl_row = r
            break

    if stn_col is None or wl_row is None:
        raise ValueError(
            "Cannot auto-detect station/waterline axes in the CSV. "
            "Use parse_hackathon_csv() for the hackathon file."
        )

    stations   = num_df[stn_col].dropna().values.astype(np.float64)
    waterlines = num_df.loc[wl_row].dropna().values.astype(np.float64)

    data_rows = [r for r in num_df.index   if r != wl_row]
    data_cols = [c for c in num_df.columns if c != stn_col]
    inner = num_df.loc[data_rows, data_cols].copy()
    inner = inner.interpolate(method="linear", axis=1, limit_direction="both")
    inner = inner.interpolate(method="linear", axis=0, limit_direction="both")
    inner = inner.fillna(0.0)

    offsets = np.clip(inner.values.astype(np.float64), 0.0, None)

    stn_idx = np.argsort(stations)
    wl_idx  = np.argsort(waterlines)
    stations   = stations[stn_idx]
    waterlines = waterlines[wl_idx]
    offsets    = offsets[stn_idx, :][:, wl_idx]

    return ShipOffsetData(
        stations=stations,
        waterlines=waterlines,
        offsets=offsets,
        particulars=_extract_main_particulars(stations, waterlines, offsets),
        source_file=os.path.abspath(file_path),
    )


# ---------------------------------------------------------------------------
# Shared utility
# ---------------------------------------------------------------------------

def _extract_main_particulars(
    stations:   NDArray[np.float64],
    waterlines: NDArray[np.float64],
    offsets:    NDArray[np.float64],
) -> Dict[str, float]:
    """Derive key ship main particulars from the parsed offset arrays.

    Definitions
    -----------
    LBP   = station span (AP → FP).
    Beam  = 2 × maximum half-breadth in the table (moulded breadth).
    Depth = maximum waterline height (structural deck height).
    """
    return {
        "lbp_m":        float(stations[-1] - stations[0]),
        "beam_m":       float(np.max(offsets)) * 2.0,
        "depth_m":      float(waterlines[-1]),
        "t_max_m":      float(waterlines[-1]),
        "ap_x_m":       float(stations[0]),
        "fp_x_m":       float(stations[-1]),
        "n_stations":   int(len(stations)),
        "n_waterlines": int(len(waterlines)),
    }
