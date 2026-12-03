import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler

# ============================================================
# PLOTTING STYLE
# Every figure is drawn at its printed size: TEXT_WIDTH is the text width of the manuscript (revtex4-1, preprint),
# and each figure script states the fraction of the text width with which the figure is included. Labels are then
# printed at 9-10 pt in a Times-like font that matches the text set with mathptmx. Importing this module applies
# the style.
# ============================================================

TEXT_WIDTH = 6.5                                   # [in]

INK, MUTED, GRID = "#222222", "#767676", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CATEGORICAL = [BLUE, ORANGE, AQUA, "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # fixed order
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]                       # light to dark

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": 0.6, "axes.titlelocation": "left", "axes.titlepad": 4,
    "axes.prop_cycle": cycler(color=CATEGORICAL),
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.frameon": False, "legend.handlelength": 2.2, "legend.borderaxespad": 0.3,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
    "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def figure(width_fraction, height, **kwargs):
    """Figure with constrained layout, width_fraction * TEXT_WIDTH wide and height inches high."""
    return plt.subplots(figsize=(width_fraction * TEXT_WIDTH, height), layout="constrained", **kwargs)


def colorbar(fig, mappable, ax, label, **kwargs):
    """Colorbar with outward ticks on its right side only."""
    cbar = fig.colorbar(mappable, ax=ax, pad=0.02, **kwargs)
    cbar.set_label(label)
    cbar.ax.tick_params(direction="out", left=False, right=True, which="both")
    cbar.outline.set_linewidth(0.6)
    return cbar


def savefig(fig, filename, folder="figures", ext="pdf"):
    """Save at the exact figure size, without trimming, so that the figure is printed at its design size."""
    fig.savefig(f"{folder}/{filename}.{ext}")
