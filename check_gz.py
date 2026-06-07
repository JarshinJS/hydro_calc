import sys
sys.path.insert(0, '.')
import numpy as np
from core.io.parsers import parse_hackathon_excel
from core.hydro_engine import HydrostaticsEngine

d   = parse_hackathon_excel('69ec3fe06117b_HydroHackathon_PS_File(1).xlsx')
eng = HydrostaticsEngine(d.stations, d.waterlines, d.offsets)

draft = 8.0
kg    = 7.0

# Print full GZ curve
gz_data = eng.gz_curve(draft, kg, np.arange(0, 91, 5, dtype=float))
print('Heel  KN       GZ')
for ang, kn, gz in zip(gz_data['heel_angles_deg'], gz_data['kn_m'], gz_data['gz_m']):
    print(f'{ang:5.1f}  {kn:.4f}  {gz:.4f}')

print()
print(f'BM = {eng.waterplane_properties(draft)["it_m4"] / eng.displacement(draft)["volume_m3"]:.3f} m')
print(f'IT = {eng.waterplane_properties(draft)["it_m4"]:.0f} m4')
print(f'V  = {eng.displacement(draft)["volume_m3"]:.0f} m3')
print()
print('Note: Ship has Beam=63m, so BM=IT/V will be very large.')
print('This is physically correct for a vessel of this beam/draft ratio.')
print(f'B/T = {eng.beam}/{draft} = {eng.beam/draft:.2f}  (>6 means very stiff ship, large GM expected)')
