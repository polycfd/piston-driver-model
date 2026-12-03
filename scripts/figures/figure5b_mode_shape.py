import matplotlib.pyplot as plt
import numpy as np

from src import plotting
from src.modal_analysis import fundamental_mode
from scripts.figures.cases import solution, P_EXAMPLE, M_EXAMPLE

# ============================================================
# GENERATION OF FIGURE 5(b) (subfigure, included with width = 0.49\textwidth)
# Normalized pressure amplitude of the fundamental mode along the column for the case of Fig. 5(a) (water, 5 MPa,
# M = 0.90): projection of the simulated pressure onto the fundamental frequency over the free oscillation after
# the first rebound (symbols), analytical mode shape |sin(X (1 - xi/L))| (solid line), and the limits of a
# massless piston, sin(pi xi/L), and of an immovable piston, cos(pi xi/(2 L)) (dashed and dotted lines).
# ============================================================

m = fundamental_mode(solution(P_EXAMPLE, M_EXAMPLE))
xi_fine = np.linspace(0.0, 1.0, 401)

fig, ax = plotting.figure(0.49, 2.3)
ax.plot(xi_fine, np.sin(np.pi * xi_fine), ls="--", lw=0.9, color=plotting.MUTED, label=r"$M=0$")
ax.plot(xi_fine, np.cos(np.pi * xi_fine / 2), ls=":", lw=1.1, color=plotting.MUTED, label=r"$M\to\infty$")
ax.plot(xi_fine, np.abs(np.sin(m["X1"] * (1 - xi_fine))), color=plotting.INK, lw=1.0,
        label=rf"$M={M_EXAMPLE:.2f}$, analytical")
ax.plot(m["xi"][::4], m["amplitude"][::4], "o", ms=3.5, mfc="none", mew=0.9, color=plotting.BLUE,
        label=rf"$M={M_EXAMPLE:.2f}$, simulation")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.36)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_xlabel(r"$\xi/L$")
ax.set_ylabel("Normalized amplitude")
ax.legend(loc="upper center", ncol=2, handlelength=1.8, columnspacing=1.0)
plotting.savefig(fig, "figure5b_mode_shape")
plt.close(fig)
