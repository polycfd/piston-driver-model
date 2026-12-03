import matplotlib.pyplot as plt
import numpy as np

from src import plotting
from scripts.run_parametric_study import load_results

# ============================================================
# GENERATION OF FIGURE 10 (included with width = \linewidth)
# Ratio eta of the wave energy after the first rebound to the maximum kinetic energy of the bulk motion as a
# function of M at p_g0_lower = 10 MPa for (a) upper gas volumes
# of half and twice the reference length, (b) lower gas volumes of half and twice the reference length and
# (c) lithium instead of water. Requires results/base.jsonl, gas.jsonl and lithium.jsonl from
#     python -m scripts.run_parametric_study base gas lithium
# ============================================================

P_DRIVING, M_MAX = 10e6, 2.0


def series(rows, key, **sel):
    rr = sorted([r for r in rows if np.isclose(r["p_g0_lower"], P_DRIVING) and r["M"] <= M_MAX + 1e-9
                 and all(np.isclose(r[k], v) if isinstance(v, float) else r[k] == v for k, v in sel.items())],
                key=lambda r: r["M"])
    return np.array([r["M"] for r in rr]), np.array([r[key] for r in rr])


base, gas, lithium = load_results("base"), load_results("gas"), load_results("lithium")
panels = [
    ("(a) Upper gas volume", [(base, dict(), "0.10 m (ref.)"), (gas, dict(L_g_upper=0.05), "0.05 m"),
                              (gas, dict(L_g_upper=0.2), "0.20 m")]),
    ("(b) Lower gas volume", [(base, dict(), "0.20 m (ref.)"), (gas, dict(L_g_lower=0.1), "0.10 m"),
                              (gas, dict(L_g_lower=0.4), "0.40 m")]),
    ("(c) Liquid", [(base, dict(), "water (ref.)"), (lithium, dict(), "lithium")]),
]

fig, axes = plotting.figure(1.0, 2.5, ncols=3, sharey=True)
for ax, (title, sets) in zip(axes, panels):
    for (rows, sel, label), color, marker in zip(sets, (plotting.INK, plotting.BLUE, plotting.ORANGE), ("o", "s", "^")):
        M, y = series(rows, "eta", **sel)
        ax.semilogy(M, y, "-" + marker, lw=1.0, ms=3, color=color, label=label)
    ax.set_title(title)
    ax.set_xlabel(r"$M$")
    ax.set_xlim(-0.05, 2.05)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.legend(loc="lower center")
axes[0].set_ylabel(r"$\eta$ [%]")
plotting.savefig(fig, "figure10_sensitivity")
plt.close(fig)
