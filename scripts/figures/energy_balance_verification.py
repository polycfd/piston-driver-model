import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from scripts.figures.cases import analysis
from src import plotting

# ============================================================
# VERIFICATION OF THE ENERGY BALANCES (full text width)
# Verification of the energy balances over one cycle of the bulk motion, 0 <= t <= t_2:
# internal energy e_int from its definition and from the time-integrated work of the gas pressures,
# wave energy e_w from its definition and from the time-integrated sources Pi_upper + Pi_lower
# (src.energy_balance.EnergyAnalysis).
# ============================================================

panels = [
    dict(p=1e6, M=0.0, title=r"(a) 1 MPa, $M=0$"),
    dict(p=1e6, M=0.9, title=r"(b) 1 MPa, $M=0.90$"),
    dict(p=10e6, M=0.0, title=r"(c) 10 MPa, $M=0$"),
    dict(p=10e6, M=0.9, title=r"(d) 10 MPa, $M=0.90$"),
]

fig, axes = plotting.figure(1.0, 4.4, nrows=2, ncols=2, sharey=True)
for ax, panel in zip(axes.flat, panels):
    an = analysis(panel["p"], panel["M"])
    sel = an.t <= an.t2
    t_ms = an.t[sel] * 1e3
    positive = lambda y: np.where(y > 0, y, np.nan)    # logarithmic axis

    ax.semilogy(t_ms, positive(an.percent(an.e_int[sel])), lw=1.6, color=plotting.BLUE,
                label=r"$e_\mathrm{int}$, definition")
    ax.semilogy(t_ms, positive(an.percent(an.e_int_from_work[sel])), lw=0.8, ls="--", color=plotting.INK,
                label=r"$e_\mathrm{int}$, boundary work")
    ax.semilogy(t_ms, positive(an.percent(an.e_w[sel])), lw=1.6, color=plotting.ORANGE,
                label=r"$e_\mathrm{w}$, definition")
    ax.semilogy(t_ms, positive(an.percent(an.e_w_from_sources[sel])), lw=0.9, ls=":", color=plotting.INK,
                label=r"$e_\mathrm{w}$, sources")
    ax.set_xlim(0, t_ms[-1])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylim(1e-5, 30)
    ax.set_title(panel["title"])
for ax in axes[1]:
    ax.set_xlabel(r"$t$ [ms]")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$A\,e/E_\mathrm{tot}$ [%]")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside upper center", ncol=4)
plotting.savefig(fig, "energy_balance_verification")
plt.close(fig)
