import matplotlib.pyplot as plt
import numpy as np

from scripts.run_parametric_study import load_results
from src import plotting

# ============================================================
# WAVE ENERGY AFTER THE FIRST REBOUND VERSUS MASS RATIO (0.8 of the text width)
# Wave energy after the first rebound, E*_w,1 = A e_w(t_m) / E_tot, as a function of M (water).
# Requires results/base.jsonl from:  python -m scripts.run_parametric_study base
# ============================================================

PRESSURES_SHOWN = [1e6, 2e6, 3e6, 5e6, 10e6]

base = load_results("base")

fig, ax = plotting.figure(0.8, 2.9)
for p, color in zip(PRESSURES_SHOWN, plotting.BLUE_RAMP):   # one hue, light (1 MPa) to dark (10 MPa)
    rows = sorted([r for r in base if r["p_g0_lower"] == p], key=lambda r: r["M"])
    ax.semilogy([r["M"] for r in rows], [r["E_w1"] for r in rows], "-o", lw=1.1, ms=3, color=color,
                label=f"{p / 1e6:g} MPa")
ax.set_xlim(-0.05, 2.05)
ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
ax.set_xlabel(r"$M$")
ax.set_ylabel(r"$E^*_{\mathrm{w},1}$ [%]")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), title=r"$p_{\mathrm{g},0}^\mathrm{lower}$", alignment="left")
plotting.savefig(fig, "wave_energy_vs_mass_ratio")
plt.close(fig)
