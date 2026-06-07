"""Read 3D scattered hull data (x, y, z) from Excel/CSV files."""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from numpy.typing import NDArray

def load_xyz(file_path: str) -> Dict[str, NDArray[np.float64]]:
    """Parse raw (x, y, z) scatter points from unstructured files.
    
    Extracts strictly the 3 most robust numeric columns representing X, Y, Z coordinates.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext in ('.xlsx', '.xls'):
        df = pd.read_excel(file_path, header=None, engine='openpyxl')
    elif ext == '.csv':
        df = pd.read_csv(file_path, header=None)
        if len(df.columns) < 3:
            df = pd.read_csv(file_path, header=None, sep=';')
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    num_df = df.apply(pd.to_numeric, errors='coerce')
    num_df = num_df.dropna(how='all', axis=0).dropna(how='all', axis=1)

    # Identifiers for exactly 3 columns
    # We find columns that have the highest count of valid float entries
    col_counts = num_df.notna().sum()
    valid_cols = col_counts[col_counts > 2].sort_values(ascending=False).index.tolist()
    
    if len(valid_cols) < 3:
        raise ValueError("Could not find three distinct numeric columns for X, Y, Z.")
        
    # Isolate top 3 columns, assuming standard format X, Y, Z sequentially
    valid_cols = sorted(valid_cols[:3])
    
    # We drop any rows containing NaNs across these 3 specific columns
    clean_df = num_df[valid_cols].dropna()

    x_arr = clean_df.iloc[:, 0].values.astype(np.float64)
    y_arr = clean_df.iloc[:, 1].values.astype(np.float64)
    z_arr = clean_df.iloc[:, 2].values.astype(np.float64)

    return {
        "x": x_arr,
        "y": y_arr,
        "z": z_arr
    }

def group_by_station(points: Dict[str, NDArray[np.float64]]) -> Dict[float, List[Tuple[float, float]]]:
    """Group independent (y, z) hull envelope coordinates by discrete x stations.
    
    Sorts internally by vertical height z iteratively.
    Handles duplicate coordinates smoothly.
    """
    x = points['x']
    y = points['y']
    z = points['z']
    
    sections = {}
    
    for i in range(len(x)):
        # Apply gentle rounding to avoid station precision fragmentation
        stn = round(float(x[i]), 5)
        
        if stn not in sections:
            sections[stn] = []
        sections[stn].append((float(y[i]), float(z[i])))
        
    # Sort and remove pure identical overlaps
    for stn in sections:
        # Sort by Z
        sections[stn].sort(key=lambda pt: pt[1])
        
        # Strip exact duplicates safely ensuring structural mesh doesn't self-intersect
        unique_pts = []
        for pt in sections[stn]:
            if not unique_pts or (abs(pt[0] - unique_pts[-1][0]) > 1e-9 or abs(pt[1] - unique_pts[-1][1]) > 1e-9):
                unique_pts.append(pt)
                
        # Handle duplicate vertical Z points with different Y (e.g. at deck overlap).
        # We will average the Y coordinate perfectly if two points share identical Z to ensure single-valued functions.
        filtered_pts = []
        j = 0
        while j < len(unique_pts):
            same_z_pts = [unique_pts[j]]
            k = j + 1
            while k < len(unique_pts) and abs(unique_pts[k][1] - unique_pts[j][1]) < 1e-9:
                same_z_pts.append(unique_pts[k])
                k += 1
            
            avg_y = sum(p[0] for p in same_z_pts) / len(same_z_pts)
            filtered_pts.append((avg_y, same_z_pts[0][1]))
            j = k

        sections[stn] = filtered_pts

    # Return globally ordered dict based on X iteration
    return dict(sorted(sections.items()))
