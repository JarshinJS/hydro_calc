import os
import json
import numpy as np
import pandas as pd

# Extracted from images
stations = [0, 9.98225, 19.9645, 29.9468, 39.929, 59.8935, 79.858, 99.8225, 119.787, 139.752, 159.716, 199.645, 239.574, 259.539, 279.503, 299.468, 319.432, 339.397, 359.361, 369.343, 379.326, 389.308, 399.29]
waterlines = [0, 2.192, 4.383, 6.578, 10.961, 15.347, 19.731, 24.117, 28.5, 32.883, 37.269]

data = [
    [0, 0, 0, 0, 0, 0, 4.232, 9.535, 13.83, 17.277, 20.58, 22.728, 22.86, 22.86, 22.8, 21.704, 16.982, 9.638, 3.671, 1.851, 0.8, 0.23, 0],
    [0, 0.96, 1.84, 3.38, 5.57, 10.47, 16.16, 21.5, 25.55, 27.75, 28.87, 30.24, 30.24, 30.24, 29.61, 28.665, 25.83, 20.79, 14.175, 10.71, 7.56, 5.04, 3.465],
    [0, 1.229, 2.95, 4.801, 7.403, 13.283, 19.052, 24.296, 28.35, 30.05, 30.438, 31.043, 31.124, 31.124, 30.664, 29.783, 27.704, 23.032, 16.668, 13.026, 9.351, 6.514, 4.54],
    [0, 1.31, 3.18, 5.716, 8.82, 15.345, 21.117, 26.189, 29.61, 30.96, 31.258, 31.409, 31.409, 31.409, 31.14, 30.465, 28.884, 24.48, 18.225, 14.469, 10.348, 7.243, 4.813],
    [0, 1.368, 4.05, 7.637, 11.34, 18.48, 23.633, 28.245, 31.015, 31.368, 31.5, 31.5, 31.5, 31.5, 31.447, 31.132, 30.222, 26.302, 20.265, 16.17, 11.287, 7.77, 4.095],
    [0, 1.748, 5.34, 9.87, 13.913, 21.053, 25.53, 29.393, 31.48, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.448, 30.87, 27.405, 21.42, 17.01, 11.655, 7.56, 2.918],
    [0, 3.469, 7.84, 12.547, 16.744, 23.257, 27.095, 30.178, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.185, 28.035, 22.312, 17.64, 12.127, 7.245, 1.628],
    [4.1, 7.719, 12.14, 16.275, 19.86, 25.2, 28.348, 30.709, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.448, 28.625, 23.048, 18.35, 12.851, 7.088, 0.472],
    [6.95, 11.651, 15.91, 19.526, 22.56, 26.962, 29.354, 31.142, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 29.184, 23.94, 19.4, 13.873, 7.458, 0.319],
    [9.08, 14.34, 18.31, 21.717, 24.5, 28.343, 30.19, 31.417, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 29.722, 25.016, 20.94, 15.258, 8.39, 1.409],
    [10.65, 16.38, 20.31, 23.71, 26.46, 29.61, 30.87, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 31.5, 30.25, 26.46, 22.76, 17.01, 9.765, 3.15]
]

# Create standard offset table DataFrame
# Rows (index) are stations, columns are waterlines
# The current 'data' has rows = waterlines, columns = stations
df = pd.DataFrame(data, index=waterlines, columns=stations).T

# Note: hydro pipeline uses Station Name as index and Column names as floats.
# Our stations array is already float, but we should make sure the format matches
df.index.name = 'Station'

csv_path = 'd:/IIT_Hydro/hydro_project/user_ship.csv'
df.to_csv(csv_path)
print(f"Created CSV at {csv_path}")

# Run pipeline
import sys
sys.path.insert(0, 'd:/IIT_Hydro/hydro_project')

from core.pipeline import run_pipeline

try:
    results = run_pipeline(csv_path, draft=28.5)
    
    # Save the textual results natively
    out_results = {
        'hydrostatics': results['hydrostatics'],
        'centers': results['centers'],
        'stability': results['stability']
    }
    
    with open('d:/IIT_Hydro/hydro_project/user_ship_results.json', 'w') as f:
        json.dump(out_results, f, indent=4)
        
    print("Pipeline executed successfully.")
except Exception as e:
    import traceback
    traceback.print_exc()

