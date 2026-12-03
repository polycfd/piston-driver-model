import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.cases import example_solution
from src import plotting

# ============================================================
# GENERATION OF THE FIGURE OF APPENDIX A (two subfigures, each included with width = 0.49\textwidth)
# Pressures of the lower and upper gas volumes, mass-spring model and CFD (ECOGEN), water, 5 MPa, M = 0.90.
# CFD data: data/cfd/, column 0 time [s], column 3 pressure [Pa].
# ============================================================

CFD_DIR = "data/cfd"
sol = example_solution()   # water, 5 MPa, M = 0.90
t_cfd, p_lower_cfd = np.loadtxt(f"{CFD_DIR}/gasbot_5MPa_water_M089.csv", delimiter=",", usecols=(0, 3)).T
p_upper_cfd = np.loadtxt(f"{CFD_DIR}/gastop_5MPa_water_M089.csv", delimiter=",", usecols=(3,))

for p_ms, p_cfd, ylabel, filename, log, legend_kw in (
        (sol.p_g_lower, p_lower_cfd, r"$p_\mathrm{g}^\mathrm{lower}$ [MPa]", "p_p_water_5MPa_M089_CFD_vs_ms", False, dict(loc="upper center")),
        (sol.p_g_upper, p_upper_cfd, r"$p_\mathrm{g}^\mathrm{upper}$ [MPa]", "p_t_water_5MPa_M089_CFD_vs_ms", True, dict(loc="center right"))):
    fig, ax = plotting.figure(0.49, 2.2)
    ax.plot(t_cfd * 1e3, p_cfd / 1e6, lw=1.4, color=plotting.INK, label="CFD")
    ax.plot(sol.t * 1e3, p_ms / 1e6, lw=1.1, ls="--", color=plotting.BLUE, label="MS")
    if log:
        ax.set_yscale("log")
    ax.set_xlim(0, 8)
    ax.set_xlabel(r"$t$ [ms]")
    ax.set_ylabel(ylabel)
    ax.legend(handlelength=1.6, **legend_kw)
    plotting.savefig(fig, filename)
    plt.close(fig)
