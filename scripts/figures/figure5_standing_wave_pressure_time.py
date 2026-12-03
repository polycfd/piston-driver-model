import matplotlib.pyplot as plt

from scripts.figures.cases import example_solution
from src import plotting

# ============================================================
# GENERATION OF FIGURE 5(a) (subfigure, included with width = 0.49\textwidth)
# Pressure histories at three positions in the liquid column, water, 5 MPa, M = 0.90.
# ============================================================

sol = example_solution()   # water, 5 MPa, M = 0.90

fig, ax = plotting.figure(0.49, 2.3)
for j, label, ls in ((0, r"$\xi/L=0$", "-"), (49, r"$\xi/L=0.5$", "-"), (99, r"$\xi/L=1$", "-")):
    ax.plot(sol.t * 1e3, sol.p[j] / 1e6, lw=0.9, ls=ls, label=label)
ax.set_xlim(5, 10)
ax.set_ylim(-45, 58)
ax.set_xlabel(r"$t$ [ms]")
ax.set_ylabel(r"$p$ [MPa]")
ax.legend(loc="upper center", ncol=3, handlelength=1.5, columnspacing=1.0)
plotting.savefig(fig, "figure5_standing_wave_pressure_time")
plt.close(fig)
