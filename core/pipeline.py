"""Main hydrostatic analysis pipeline — orchestrating dual input processing.

ROUTING LOGIC:
  1. If the file is an .xlsx/.xls → try parse_hackathon_excel() first.
     Fallback to existing read_offset_table() if the hackathon parser fails.
  2. If the file is .csv or 3-column XYZ data → scattered 3D pipeline.
  3. Otherwise → standard 2D structured offset mesh pipeline.

The pipeline output dict is fully compatible with web/views.py and the
visualization layer.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from core.io.excel_reader import read_offset_table
from core.io.parsers import (
    parse_hackathon_excel,
    parse_hackathon_csv,
    parse_generic_offset_csv,
)
from core.io.validator import validate_offset_data
from core.geometry.offsets import normalize_offsets
from core.hydro_engine import HydrostaticsEngine
from core.stability.intact import compute_intact_stability
from core.stability.gz_curve import compute_gz_curve

# Import scattered 3D pipeline
from core.io.xyz_reader import load_xyz, group_by_station
from core.hydrostatics.scattered import compute_hydrostatics_xyz
from core.stability.scattered_curves import compute_stability_curves_xyz


# ---------------------------------------------------------------------------
# Scattered 3D XYZ pipeline (unchanged)
# ---------------------------------------------------------------------------

def run_analysis_xyz(
    file_path: str,
    draft: float,
    kg: Optional[float] = None,
    heel_angles: Optional[List[float]] = None,
) -> Dict:
    """Isolated Scattered 3D Point (X,Y,Z) architecture override."""
    if kg is None:
        kg = 0.6 * draft

    points   = load_xyz(file_path)
    sections = group_by_station(points)

    hydro     = compute_hydrostatics_xyz(sections, draft, kg)
    heel_deg  = (np.array(heel_angles, dtype=np.float64)
                 if heel_angles else np.arange(0, 91, 10, dtype=np.float64))
    curves    = compute_stability_curves_xyz(
        sections, draft, kg, hydro['volume_m3'], heel_deg
    )

    return {
        'input': {
            'file_path':   file_path,
            'n_stations':  len(sections),
            'n_waterlines': sum(len(pts) for pts in sections.values()),
            'stations':    list(sections.keys()),
            'waterlines':  [],
        },
        'validation':  {'is_valid': True, 'warnings': []},
        'main_particulars': {
            'lbp_m':   hydro['lbp_m'],
            'beam_m':  hydro['beam_m'],
            'depth_m': draft,
            'draft_m': draft,
            'kg_m':    kg,
            'density_t_m3': 1.025,
        },
        'hydrostatics': {
            'draft_m':             draft,
            'volume_m3':           hydro['volume_m3'],
            'displacement_tonnes': hydro['displacement_tonnes'],
            'waterplane_area_m2':  hydro['waterplane_area_m2'],
            'lbp_m':   hydro['lbp_m'],
            'beam_m':  hydro['beam_m'],
            'cb':  hydro['cb'],
            'cwp': hydro['cwp'],
            'cm':  hydro['cm'],
            'cp':  hydro['cp'],
            'tpc': hydro['waterplane_area_m2'] * 1.025 / 100.0,
            'mct': 0.0,
        },
        'centers': {
            'lcb_m': hydro['lcb_m'],
            'lcf_m': hydro['lcf_m'],
            'kb_m':  hydro['kb_m'],
        },
        'stability': {
            'bm_m':  hydro['bm_m'],
            'bml_m': hydro['bml_m'],
            'km_m':  hydro['km_m'],
            'kg_m':  kg,
            'gm_m':  hydro['gm_m'],
            'gml_m': hydro['gml_m'],
        },
        'curves': {
            'gz':       curves['gz_m'].tolist(),
            'kn':       curves['kn_m'].tolist(),
            'heel_deg': curves['heel_angles_deg'].tolist(),
        },
        'diagnostics': {'integration_error': 0.0, 'warnings': []},
        'gz_curve': {
            'heel_angles_deg':    curves['heel_angles_deg'].tolist(),
            'gz_m':               curves['gz_m'].tolist(),
            'kn_m':               curves['kn_m'].tolist(),
            'max_gz_m':           float(np.max(curves['gz_m'])),
            'max_gz_angle_deg':   float(
                curves['heel_angles_deg'][np.argmax(curves['gz_m'])]
            ),
            'vanishing_angle_deg': 0.0,
        },
        'kn_curve': {
            'heel_angles_deg': curves['heel_angles_deg'].tolist(),
            'kn_m':            curves['kn_m'].tolist(),
        },
        'sectional_areas': hydro['sectional_areas'],
    }


# ---------------------------------------------------------------------------
# Main 2D structured mesh pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    file_path:   str,
    draft:       Optional[float] = None,
    kg:          Optional[float] = None,
    heel_angles: Optional[List[float]] = None,
    density:     float = 1.025,
) -> Dict:
    """Execute the full hydrostatic analysis pipeline with format auto-detection.

    Priority order:
      1. Hackathon Excel format (.xlsx) → parse_hackathon_excel()
      2. Generic CSV with skiprows → parse_generic_offset_csv()
      3. Scattered XYZ (3-column CSV) → run_analysis_xyz()
      4. Generic 2D offset mesh → read_offset_table()
    """
    ext = file_path.rsplit('.', 1)[-1].lower()

    # ---- Try hackathon Excel parser first for .xlsx files ----
    if ext in ('xlsx', 'xls'):
        try:
            ship_data = parse_hackathon_excel(file_path)
            stations   = ship_data.stations
            waterlines = ship_data.waterlines
            offsets    = ship_data.offsets
            particulars = ship_data.particulars
        except Exception:
            # Fallback to generic reader
            data       = read_offset_table(file_path)
            stations   = data['stations']
            waterlines = data['waterlines']
            offsets    = data['offsets']
            particulars = {}
    else:
        # ---- CSV: try hackathon-specific parser first ----
        # The hackathon CSV has a known 3-row skip + compound header structure
        # with Stern/Stem coordinates.  We try it first, then fall back through
        # XYZ detection and finally the generic axis-hunter.
        if ext == 'csv':
            try:
                ship_data   = parse_hackathon_csv(file_path)
                stations    = ship_data.stations
                waterlines  = ship_data.waterlines
                offsets     = ship_data.offsets
                particulars = ship_data.particulars
            except Exception:
                # ---- Heuristic: 3-column XYZ vs 2D offset CSV ----
                try:
                    df = pd.read_csv(file_path, header=None)
                    if len(df.columns) <= 1:
                        df = pd.read_csv(file_path, header=None, sep=';')
                    num_df = df.apply(pd.to_numeric, errors='coerce').dropna(
                        how='all', axis=0
                    ).dropna(how='all', axis=1)
                    valid_cols = num_df.notna().sum()
                    if len(valid_cols[valid_cols > 10]) == 3 and len(num_df) > 10:
                        if draft is None:
                            draft = float(np.max(num_df.iloc[:, 2]))
                        return run_analysis_xyz(file_path, draft, kg, heel_angles)
                except Exception:
                    pass

                try:
                    ship_data   = parse_generic_offset_csv(file_path, skiprows=3)
                    stations    = ship_data.stations
                    waterlines  = ship_data.waterlines
                    offsets     = ship_data.offsets
                    particulars = ship_data.particulars
                except Exception:
                    data        = read_offset_table(file_path)
                    stations    = data['stations']
                    waterlines  = data['waterlines']
                    offsets     = data['offsets']
                    particulars = {}
        else:
            # Non-CSV, non-Excel file
            data        = read_offset_table(file_path)
            stations    = data['stations']
            waterlines  = data['waterlines']
            offsets     = data['offsets']
            particulars = {}

    # ---- Validate ----
    validation = validate_offset_data(stations, waterlines, offsets)
    if not validation.is_valid:
        raise ValueError("Validation failed:\n" + "\n".join(validation.warnings))

    stations, waterlines, offsets = normalize_offsets(stations, waterlines, offsets)

    if draft is None:
        draft = float(waterlines[-1])
    if kg is None:
        kg = 0.6 * draft

    # ---- Run via HydrostaticsEngine (the new central engine) ----
    heel_deg = (np.array(heel_angles, dtype=np.float64)
                if heel_angles else np.arange(0.0, 91.0, 5.0, dtype=np.float64))

    engine  = HydrostaticsEngine(stations, waterlines, offsets, density=density)
    results = engine.compute_all(draft=draft, kg=kg, heel_angles_deg=heel_deg)

    # Merge main particulars
    if not results.get('main_particulars'):
        results['main_particulars'] = {}
    results['main_particulars'].update({
        'lbp_m':   particulars.get('lbp_m', engine.lbp),
        'beam_m':  particulars.get('beam_m', engine.beam),
        'depth_m': particulars.get('depth_m', engine.depth),
        'draft_m': draft,
        'kg_m':    kg,
        'density_t_m3': density,
    })

    # Add file_path to input dict
    results['input']['file_path'] = file_path

    # Carry validation warnings
    warns = validation.warnings + results['diagnostics']['warnings']
    results['validation'] = {
        'is_valid': len(warns) == 0,
        'warnings': warns,
    }

    return results
