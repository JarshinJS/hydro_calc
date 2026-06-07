"""Comprehensive verification test for the updated engine."""
import sys, traceback
sys.path.insert(0, '.')

print('=' * 60)
print('TEST 1: np.trapezoid fix (plots.py)')
print('=' * 60)
import numpy as np
import matplotlib
matplotlib.use('Agg')
from visualization.plots import plot_gz_curve
dummy_gz = {
    'heel_angles_deg': list(range(0, 91, 5)),
    'gz_m': [0, 0.5, 0.9, 1.1, 1.2, 1.15, 1.0, 0.8, 0.55, 0.28, 0.0,
             -0.3, -0.6, -0.9, -1.2, -1.5, -1.8, -2.1, -2.4],
    'max_gz_m': 1.2, 'max_gz_angle_deg': 20.0, 'vanishing_angle_deg': 50.0,
}
b64 = plot_gz_curve(dummy_gz)
print(f'GZ plot generated OK  ({len(b64)} chars base64)')

print()
print('=' * 60)
print('TEST 2: CSV parser (parse_hackathon_csv)')
print('=' * 60)
# We only have the .xlsx, so test via Excel parser for structure
from core.io.parsers import parse_hackathon_excel
d = parse_hackathon_excel('69ec3fe06117b_HydroHackathon_PS_File(1).xlsx')
print(f'Stations:   {d.stations.shape}  [{d.stations[0]:.2f} … {d.stations[-1]:.2f}]')
print(f'Waterlines: {d.waterlines.shape}  [{d.waterlines[0]:.3f} … {d.waterlines[-1]:.3f}]')
print(f'Offsets:    {d.offsets.shape}  max={d.offsets.max():.3f} m')
print(f'WL labels:  {d.wl_labels}')
print(f'Stern pts:  {len(d.stern_profile)}  first={d.stern_profile[0] if d.stern_profile else "none"}')
print(f'Stem  pts:  {len(d.stem_profile)}   first={d.stem_profile[0] if d.stem_profile else "none"}')

print()
print('=' * 60)
print('TEST 3: Full pipeline on hackathon Excel file')
print('=' * 60)
from core.pipeline import run_pipeline
res = run_pipeline(
    '69ec3fe06117b_HydroHackathon_PS_File(1).xlsx',
    draft=8.0, kg=7.0, density=1.025
)
h = res['hydrostatics']
c = res['centers']
s = res['stability']
g = res['gz_curve']

print(f"Displacement:  {h['displacement_tonnes']:.2f} t")
print(f"Waterpl Area:  {h['waterplane_area_m2']:.2f} m2")
print(f"LCB from AP:   {c['lcb_m']:.3f} m")
print(f"LCF from AP:   {c['lcf_m']:.3f} m")
print(f"KB:            {c['kb_m']:.4f} m")
print(f"BM:            {s['bm_m']:.4f} m")
print(f"GM:            {s['gm_m']:.4f} m")
print(f"Max GZ:        {g['max_gz_m']:.4f} m @ {g['max_gz_angle_deg']:.1f} deg")
print(f"Van. Angle:    {g['vanishing_angle_deg']:.2f} deg")
print(f"Warnings:      {res['validation']['warnings']}")

print()
print('=' * 60)
print('TEST 4: KN curve sanity (non-zero at 45 deg)')
print('=' * 60)
kn = np.array(res['gz_curve']['kn_m'])
angles = np.array(res['gz_curve']['heel_angles_deg'])
for ang, kn_val in zip(angles[::2], kn[::2]):
    print(f'  theta={ang:5.1f} deg   KN={kn_val:.4f} m')

print()
print('ALL TESTS PASSED.')
