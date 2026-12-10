import matplotlib.pyplot as plt

from scripts.figures.cases import example_solution
from src import plotting

# ============================================================
# PRESSURE HISTORIES AT THREE POSITIONS IN THE LIQUID COLUMN (half the text width)
# Water, 5 MPa, M = 0.90, at xi/L = 0, 0.5 and 1.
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
plotting.savefig(fig, "pressure_histories")
plt.close(fig)
