"""Matplotlib plotting for hydrostatic analysis results — upgraded.

All plots:
  - Professional academic style suitable for submission reports.
  - DPI=200 for high-resolution output.
  - IMO IS Code 2008 reference lines on GZ plot.
  - Comprehensive annotations and legends.
  - Return base64-encoded PNG for inline HTML embedding.
"""

import io
import base64
from typing import Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Consistent color palette
C_BLUE   = '#1d6fa5'
C_GREEN  = '#2a9d5c'
C_RED    = '#c0392b'
C_ORANGE = '#e67e22'
C_PURPLE = '#7f4fbf'
C_GREY   = '#7f8c8d'
C_LIGHT  = '#ecf0f1'


def _apply_style(ax, title: str, xlabel: str, ylabel: str):
    """Apply consistent academic plot style."""
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.35, color=C_GREY)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=9)


def _fig_to_base64(fig: plt.Figure) -> str:
    """Render a matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=200, bbox_inches='tight',
                facecolor='white')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded


def plot_gz_curve(gz_data: Dict, save_path: Optional[str] = None) -> str:
    """Plot the GZ (righting lever) curve with IMO IS Code 2008 criteria lines.

    IMO IS Code 2008 minimum criteria for general cargo ships:
      - GZ ≥ 0.20 m at 30° heel
      - GZ max ≥ 0.20 m at angle ≥ 30°
      - Range of positive stability ≥ 40°
      - Area under GZ curve from 0-30° ≥ 0.055 m·rad
      - Area under GZ curve from 0-40° ≥ 0.090 m·rad
      - Area under GZ curve from 30-40° ≥ 0.030 m·rad
      - Initial GM ≥ 0.15 m
    """
    angles = np.asarray(gz_data['heel_angles_deg'], dtype=np.float64)
    gz     = np.asarray(gz_data['gz_m'],            dtype=np.float64)

    fig, ax = plt.subplots(figsize=(11, 6.5))

    # GZ curve fill + line
    ax.fill_between(angles, gz, 0, where=gz > 0,
                    alpha=0.12, color=C_BLUE, label='_nolegend_')
    ax.fill_between(angles, gz, 0, where=gz < 0,
                    alpha=0.12, color=C_RED,  label='_nolegend_')
    ax.plot(angles, gz, color=C_BLUE, linewidth=2.2, marker='o',
            markersize=3.5, label='GZ (m)', zorder=5)
    ax.axhline(0, color='black', linewidth=0.8, linestyle='-')

    # IMO reference lines
    ax.axhline(0.20, color=C_RED, linewidth=1.0, linestyle='--',
               label='IMO min GZ = 0.20 m')
    ax.axvline(30, color=C_ORANGE, linewidth=1.0, linestyle=':',
               label='IMO criteria angle 30°')
    ax.axvline(40, color=C_ORANGE, linewidth=1.0, linestyle='-.',
               label='IMO criteria angle 40°')

    # Area annotations
    idx30 = np.searchsorted(angles, 30)
    idx40 = np.searchsorted(angles, 40)
    if idx30 > 0 and idx30 < len(angles):
        area_030 = float(np.trapezoid(np.clip(gz[:idx30+1], 0, None),
                                      np.deg2rad(angles[:idx30+1])))
        ax.text(15, max(gz) * 0.7,
                f'Area 0→30°\n{area_030:.4f} m·rad\n(IMO ≥ 0.055)',
                fontsize=8, color=C_BLUE,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          alpha=0.8, edgecolor=C_BLUE))

    # Max GZ annotation
    max_gz    = gz_data.get('max_gz_m',         float(np.max(gz)))
    max_angle = gz_data.get('max_gz_angle_deg', float(angles[np.argmax(gz)]))
    ax.annotate(
        f'Max GZ = {max_gz:.3f} m\n@ {max_angle:.1f}°',
        xy=(max_angle, max_gz),
        xytext=(max_angle + 8, max_gz * 0.80),
        arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.3),
        fontsize=9, color=C_RED, fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  alpha=0.9, edgecolor=C_RED),
    )

    # Vanishing angle marker
    vanishing = gz_data.get('vanishing_angle_deg')
    if vanishing and vanishing > 0:
        ax.axvline(vanishing, color=C_PURPLE, linewidth=1.2, linestyle='--',
                   label=f'Vanishing angle ≈ {vanishing:.1f}°')

    _apply_style(ax, 'Righting Lever (GZ) Curve', 'Heel Angle θ (degrees)', 'GZ (metres)')
    ax.set_xlim(0, float(angles[-1]))
    ax.legend(fontsize=9, loc='upper right')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return _fig_to_base64(fig)


def plot_kn_curve(kn_data: Dict, save_path: Optional[str] = None) -> str:
    """Plot the KN cross-curve of stability."""
    angles = np.asarray(kn_data['heel_angles_deg'], dtype=np.float64)
    kn     = np.asarray(kn_data['kn_m'],            dtype=np.float64)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.fill_between(angles, kn, alpha=0.12, color=C_RED)
    ax.plot(angles, kn, color=C_RED, linewidth=2.2, marker='s',
            markersize=4, label='KN (m)')
    for i, (ang, kn_val) in enumerate(zip(angles, kn)):
        if i % 2 == 0:
            ax.annotate(f'{kn_val:.2f}', (ang, kn_val),
                        textcoords='offset points', xytext=(0, 6),
                        fontsize=7, ha='center', color=C_GREY)

    _apply_style(ax, 'KN Cross-Curves of Stability', 'Heel Angle θ (degrees)', 'KN (metres)')
    ax.set_xlim(0, float(angles[-1]))
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return _fig_to_base64(fig)


def plot_sectional_area_curve(
    stations: List[float],
    areas:    List[float],
    save_path: Optional[str] = None,
) -> str:
    """Plot the sectional area (Bonjean) curve."""
    x = np.asarray(stations, dtype=np.float64)
    a = np.asarray(areas,    dtype=np.float64)

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.fill_between(x, a, alpha=0.15, color=C_GREEN)
    ax.plot(x, a, color=C_GREEN, linewidth=2.2, marker='o',
            markersize=3.5, label='Sectional Area (m²)')
    max_i = int(np.argmax(a))
    ax.annotate(
        f'Max = {a[max_i]:.2f} m²\n@ x={x[max_i]:.1f} m',
        xy=(x[max_i], a[max_i]),
        xytext=(x[max_i] + 10, a[max_i] * 0.85),
        arrowprops=dict(arrowstyle='->', color=C_GREEN),
        fontsize=9, color=C_GREEN,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  alpha=0.9, edgecolor=C_GREEN),
    )

    _apply_style(ax, 'Sectional Area Curve', 'Station Position x (m)', 'Sectional Area (m²)')
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.legend(fontsize=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return _fig_to_base64(fig)


def plot_offset_table_heatmap(
    stations:   np.ndarray,
    waterlines: np.ndarray,
    offsets:    np.ndarray,
    save_path:  Optional[str] = None,
) -> str:
    """Heatmap visualisation of the raw offset table (half-breadths).

    Useful for visually verifying the parsed data and including in report.
    Colour intensity ∝ half-breadth at that (station, waterline) cell.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    img = ax.imshow(
        offsets.T,         # transpose: rows = waterlines, cols = stations
        aspect='auto',
        origin='lower',
        extent=[stations[0], stations[-1], waterlines[0], waterlines[-1]],
        cmap='Blues',
    )
    cbar = fig.colorbar(img, ax=ax, pad=0.01)
    cbar.set_label('Half-breadth (m)', fontsize=10)
    _apply_style(ax, 'Ship Offset Table — Half-Breadth Heatmap',
                 'Station Position x (m)', 'Waterline Height z (m)')
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return _fig_to_base64(fig)


def plot_bonjean_curves(
    stations:   np.ndarray,
    waterlines: np.ndarray,
    offsets:    np.ndarray,
    draft:      float,
    save_path:  Optional[str] = None,
) -> str:
    """Plot Bonjean curves — sectional area at each waterline across all stations.

    Each curve shows how A(x) varies for a given waterline height.
    The bold blue curve highlights the design draft waterline.
    """
    from core.numerics.integration import simpsons_composite

    fig, ax = plt.subplots(figsize=(13, 7))
    cmap = plt.cm.get_cmap('viridis', len(waterlines))

    for j, wl in enumerate(waterlines):
        sec_areas = np.array([
            2.0 * simpsons_composite(
                np.array([float(np.interp(z, waterlines, offsets[i, :]))
                          for z in waterlines[:j+1]]),
                waterlines[:j+1]
            )
            for i in range(len(stations))
        ])
        lw  = 2.5 if abs(wl - draft) < 0.5 else 0.9
        lbl = f'WL {wl:.2f} m (design)' if abs(wl - draft) < 0.5 else f'WL {wl:.2f} m'
        ax.plot(stations, sec_areas, color=cmap(j / len(waterlines)),
                linewidth=lw, label=lbl if abs(wl - draft) < 0.5 else '_nolegend_')

    _apply_style(ax, 'Bonjean Curves (Sectional Area at Each Waterline)',
                 'Station Position x (m)', 'Sectional Area A(x) (m²)')
    ax.set_xlim(float(stations[0]), float(stations[-1]))
    ax.legend(fontsize=9)

    # Colour bar as proxy for waterline height
    sm = plt.cm.ScalarMappable(
        cmap='viridis',
        norm=plt.Normalize(vmin=waterlines[0], vmax=waterlines[-1])
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.01)
    cbar.set_label('Waterline Height (m)', fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return _fig_to_base64(fig)
