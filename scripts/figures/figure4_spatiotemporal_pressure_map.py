import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from scripts.figures.cases import example_solution, analysis, P_EXAMPLE, M_EXAMPLE
from src import plotting
from src.energy_balance import cycle_times, settling_time
from src.parameters import L, LIQUIDS

# ============================================================
# GENERATION OF FIGURE 4 (included with width = \linewidth)
# Pressure in the liquid in the laboratory frame, x/L with the origin at the lower end of the tube, versus the
# time tau - tau_1 = (t - t_1) c/L, where t_1 is the first reversal of the bulk motion at the top.
# Dashed line: t_1. Dotted line: instant from which the wave energy remains within 10 % of its value at t_m,
# i.e., from which the standing wave is established.
# ============================================================

c = LIQUIDS["water"][1]
sol = example_solution()                     # water, 5 MPa, M = 0.90
an = analysis(P_EXAMPLE, M_EXAMPLE)          # same case over one cycle of the bulk motion
t1, tm, _ = cycle_times(an.U, an.t)
tau = (sol.t - t1) * c / L
tau_established = (settling_time(an.e_w, an.t, t1, tm, tol=0.1) - t1) * c / L
print(f"standing wave established at tau - tau_1 = {tau_established:.2f}")

window = np.where((tau >= -5.5) & (tau <= 20.5))[0][::2]       # every second time step suffices for the map
x_spring = 0.5 * (sol.x[:-1] + sol.x[1:])[:, window] / L        # centres of springs 1..n
T = np.broadcast_to(tau[window], x_spring.shape)

cmap = mcolors.LinearSegmentedColormap.from_list(
    "pressure", [(0.0, "midnightblue"), (0.2, "dodgerblue"), (0.5, "white"), (0.7, "lightsalmon"), (1.0, "darkred")])
norm = mcolors.TwoSlopeNorm(vmin=-35, vcenter=0, vmax=125)

fig, ax = plotting.figure(1.0, 2.9)
mesh = ax.pcolormesh(T, x_spring, sol.p[:, window] / 1e6, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
ax.plot(tau, sol.x[-1] / L, color=plotting.INK, lw=0.8)
ax.plot(tau, sol.x[0] / L, color=plotting.INK, lw=0.8)
ax.axvline(0.0, color=plotting.INK, ls="--", lw=0.8)
ax.axvline(tau_established, color=plotting.INK, ls=":", lw=1.0)
plotting.colorbar(fig, mesh, ax, r"$p$ [MPa]", ticks=[-30, -15, 0, 25, 50, 75, 100, 125])

in_window = (tau >= -5) & (tau <= 20)
ax.set_xlim(-5, 20)
ax.set_ylim(np.floor(10 * sol.x[0][in_window].min() / L) / 10 - 0.1, sol.model.H / L)
ax.set_xlabel(r"$\tau - \tau_1$")
ax.set_ylabel(r"$x/L$")
plotting.savefig(fig, "figure4_spatiotemporal_pressure_map")
plt.close(fig)
