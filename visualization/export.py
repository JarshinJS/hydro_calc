"""Export hydrostatic results to CSV and Excel formats — hackathon edition."""

import os
from typing import Dict

import pandas as pd


def export_results_csv(results: Dict, output_path: str) -> str:
    """Export key hydrostatic results to a flat CSV file."""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    rows = []

    for param, value, unit in [
        ('Draft',            results['hydrostatics']['draft_m'],              'm'),
        ('Volume',           results['hydrostatics']['volume_m3'],            'm³'),
        ('Displacement',     results['hydrostatics']['displacement_tonnes'],  'tonnes'),
        ('Waterplane Area',  results['hydrostatics']['waterplane_area_m2'],   'm²'),
        ('LBP',              results['hydrostatics']['lbp_m'],                'm'),
        ('Beam',             results['hydrostatics']['beam_m'],               'm'),
        ('Cb',               results['hydrostatics']['cb'],                   '-'),
        ('Cwp',              results['hydrostatics']['cwp'],                  '-'),
        ('Cm',               results['hydrostatics']['cm'],                   '-'),
        ('Cp',               results['hydrostatics']['cp'],                   '-'),
        ('TPC',              results['hydrostatics']['tpc'],                  't/cm'),
        ('MCT',              results['hydrostatics']['mct'],                  't·m/cm'),
        ('LCB',              results['centers']['lcb_m'],                     'm from AP'),
        ('LCF',              results['centers']['lcf_m'],                     'm from AP'),
        ('KB',               results['centers']['kb_m'],                      'm'),
        ('BM (transverse)',  results['stability']['bm_m'],                    'm'),
        ('BML (longit.)',    results['stability']['bml_m'],                   'm'),
        ('KM',               results['stability']['km_m'],                    'm'),
        ('KG',               results['stability']['kg_m'],                    'm'),
        ('GM (transverse)',  results['stability']['gm_m'],                    'm'),
        ('GML (longit.)',    results['stability']['gml_m'],                   'm'),
    ]:
        rows.append({'Parameter': param, 'Value': value, 'Unit': unit})

    pd.DataFrame(rows).to_csv(output_path, index=False)
    return os.path.abspath(output_path)


def export_results_excel_hackathon(results: Dict, output_path: str) -> str:
    """Export results to a multi-sheet Excel workbook in hackathon submission format.

    Sheets
    ------
    1. Main Particulars   — LBP, B, T, D, ρ, KG
    2. Hydrostatics Summary — all computed parameters with formulae notes
    3. GZ Curve Data      — angle, KN, GZ
    4. KN Cross Curves    — angle, KN
    5. Sectional Areas    — station, area
    6. Offset Table       — raw parsed half-breadths (if available)
    """
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # ---- Sheet 1: Main Particulars ----
        mp = results.get('main_particulars', {})
        hydro = results['hydrostatics']
        mp_rows = [
            ('Length Between Perpendiculars (LBP)', mp.get('lbp_m', hydro.get('lbp_m', '-')), 'm'),
            ('Moulded Breadth (B)',                 mp.get('beam_m', hydro.get('beam_m', '-')), 'm'),
            ('Design Draft (T)',                    mp.get('draft_m', hydro.get('draft_m', '-')), 'm'),
            ('Moulded Depth (D)',                   mp.get('depth_m', '-'), 'm'),
            ('Water Density (ρ)',                   mp.get('density_t_m3', 1.025), 't/m³'),
            ('Vertical Centre of Gravity (KG)',     mp.get('kg_m', results['stability']['kg_m']), 'm'),
            ('No. of Stations',                     results['input']['n_stations'], '-'),
            ('No. of Waterlines',                   results['input']['n_waterlines'], '-'),
        ]
        pd.DataFrame(mp_rows, columns=['Parameter', 'Value', 'Unit']).to_excel(
            writer, sheet_name='Main Particulars', index=False
        )

        # ---- Sheet 2: Hydrostatics Summary ----
        summary_rows = [
            ('Displacement Volume',    hydro['volume_m3'],             'm³',      'V = ∫₀ᴸ A(x) dx'),
            ('Displacement',           hydro['displacement_tonnes'],   'tonnes',  'Δ = ρ·V'),
            ('Waterplane Area',        hydro['waterplane_area_m2'],    'm²',      'Aw = 2∫ y(x,T) dx'),
            ('LCB (from AP)',          results['centers']['lcb_m'],    'm',       'LCB = ∫A(x)·x dx / V'),
            ('LCF (from AP)',          results['centers']['lcf_m'],    'm',       'LCF = ∫y(x)·x dx / ∫y(x) dx'),
            ('KB',                     results['centers']['kb_m'],     'm',       'KB = ∫Aw(z)·z dz / V'),
            ('BM (transverse)',        results['stability']['bm_m'],   'm',       'BM = IT / V'),
            ('BML (longitudinal)',     results['stability']['bml_m'],  'm',       'BML = IL / V'),
            ('KM',                     results['stability']['km_m'],   'm',       'KM = KB + BM'),
            ('GM (transverse)',        results['stability']['gm_m'],   'm',       'GM = KM - KG'),
            ('GML (longitudinal)',     results['stability']['gml_m'],  'm',       'GML = KB + BML - KG'),
            ('Block Coeff. (Cb)',      hydro['cb'],                    '-',       'Cb = V / (L·B·T)'),
            ('Waterplane Coeff. (Cwp)',hydro['cwp'],                   '-',       'Cwp = Aw / (L·B)'),
            ('Midship Coeff. (Cm)',    hydro['cm'],                    '-',       'Cm = Am / (B·T)'),
            ('Prismatic Coeff. (Cp)', hydro['cp'],                    '-',       'Cp = V / (Am·L)'),
            ('TPC',                    hydro['tpc'],                   't/cm',    'TPC = Aw·ρ / 100'),
            ('MCT',                    hydro['mct'],                   't·m/cm',  'MCT = Δ·GML / (100·L)'),
        ]
        pd.DataFrame(summary_rows,
                     columns=['Parameter', 'Value', 'Unit', 'Formula / Method']
                     ).to_excel(writer, sheet_name='Hydrostatics Summary', index=False)

        # ---- Sheet 3: GZ Curve ----
        gz = results['gz_curve']
        gz_df = pd.DataFrame({
            'Heel Angle (deg)': gz['heel_angles_deg'],
            'KN (m)':           gz.get('kn_m', [0]*len(gz['heel_angles_deg'])),
            'GZ (m)':           gz['gz_m'],
        })
        gz_df.to_excel(writer, sheet_name='GZ Curve', index=False)

        # ---- Sheet 4: KN Cross Curves ----
        kn = results['kn_curve']
        pd.DataFrame({
            'Heel Angle (deg)': kn['heel_angles_deg'],
            'KN (m)':           kn['kn_m'],
        }).to_excel(writer, sheet_name='KN Cross Curves', index=False)

        # ---- Sheet 5: Sectional Areas ----
        pd.DataFrame({
            'Station x (m)':     results['input']['stations'],
            'Sectional Area (m²)': results['sectional_areas'],
        }).to_excel(writer, sheet_name='Sectional Areas', index=False)

        # ---- Sheet 6: Offset Table (if stations/waterlines available) ----
        try:
            stns = results['input']['stations']
            wls  = results['input']['waterlines']
            if stns and wls:
                pd.DataFrame(
                    index=[f'STN {s:.2f}m' for s in stns],
                    columns=[f'WL {w:.3f}m' for w in wls],
                ).to_excel(writer, sheet_name='Offset Table')
        except Exception:
            pass   # Non-critical if offset raw data unavailable

    return os.path.abspath(output_path)
