"""Small matplotlib helpers so every figure in the repo looks the same."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order — a given method always keeps its colour.
COLORS = {
    "music": "#257de0",      # blue
    "bartlett": "#f47230",   # orange
    "root": "#00b894",       # aqua
    "crb": "#191919",        # ink (reference curve)
    "truth": "#666666",      # secondary ink
    "smooth": "#6a4ce2",     # violet
    "esprit": "#d6336c",     # magenta
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (8, 4.2),
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "lines.linewidth": 2.0,
        "lines.markersize": 7,
        "legend.frameon": False,
        "legend.labelcolor": INK2,
    })


def plot_spectrum(ax, scan_deg, spectra: dict, truth=None, floor_db: float = -50):
    """Plot one or more spatial spectra (linear power) normalised to 0 dB peak."""
    for key, (label, P) in spectra.items():
        P_db = 10 * np.log10(np.maximum(P / P.max(), 10 ** (floor_db / 10)))
        ax.plot(scan_deg, P_db, color=COLORS.get(key, INK), label=label)
    if truth is not None:
        for i, t in enumerate(np.atleast_1d(truth)):
            ax.axvline(t, color=COLORS["truth"], ls=":", lw=1.2,
                       label="True DOA" if i == 0 else None)
    ax.set_xlabel("Angle θ (deg)")
    ax.set_ylabel("Normalised power (dB)")
    ax.set_ylim(floor_db, 3)
    ax.set_xlim(np.min(scan_deg), np.max(scan_deg))
    if len(spectra) > 1 or truth is not None:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    return ax
