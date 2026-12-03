import matplotlib.pyplot as plt

from scripts.figures.cases import analysis
from src import plotting

# ============================================================
# GENERATION OF FIGURE 8 (included with width = 0.8\linewidth)
# Energy transfer during the first rebound, water, M = 0.90, p_g0_lower = 10 MPa.
# Top: pressure of the upper gas. Bottom: K_b*, E*_int, E*_w and the cumulative source int_0^t Pi_upper dt'.
# ============================================================

P, M, T_MAX_MS = 10e6, 0.9, 7.5     # the second rebound starts at about 7.8 ms

an = analysis(P, M)
sel = an.t * 1e3 <= T_MAX_MS
t_ms = an.t[sel] * 1e3

fig, (ax1, ax2) = plotting.figure(0.8, 4.0, nrows=2, sharex=True, gridspec_kw={"height_ratios": [1, 1.6]})
ax1.semilogy(t_ms, an.sol.p_g_upper[sel] / 1e6, lw=1.0, color=plotting.INK)
ax1.set_ylabel(r"$p_\mathrm{g}^\mathrm{upper}$ [MPa]")

ax2.plot(t_ms, 100 * an.K_b[sel] / an.E_tot, lw=1.1, ls=":", color=plotting.INK, label=r"$K_\mathrm{b}^*$")
ax2.plot(t_ms, an.percent(an.e_int[sel]), lw=1.2, color=plotting.BLUE, label=r"$E^*_\mathrm{int}$")
ax2.plot(t_ms, an.percent(an.e_w[sel]), lw=1.8, color=plotting.ORANGE, label=r"$E^*_\mathrm{w}$")
ax2.plot(t_ms, an.percent(an.S_upper[sel]), lw=1.0, ls="--", color=plotting.AQUA,
         label=r"$\int_0^t\Pi_\mathrm{upper}\,\mathrm{d}t^\prime$")
ax2.set_xlabel(r"$t$ [ms]")
ax2.set_ylabel(r"Energy [% of $E_\mathrm{tot}$]")
ax2.set_xlim(0, T_MAX_MS)
ax2.set_ylim(-0.3, 1.12 * max(100 * an.K_b[sel].max() / an.E_tot, an.percent(an.e_int[sel]).max()))

for ax in (ax1, ax2):
    for t_mark in (an.t1, an.tm):
        ax.axvline(t_mark * 1e3, color=plotting.MUTED, lw=0.7, ls="-.")
for t_mark, label in ((an.t1, r"$t_1$"), (an.tm, r"$t_m$")):
    ax1.annotate(label, xy=(t_mark * 1e3, 1), xycoords=("data", "axes fraction"), xytext=(0, 2),
                 textcoords="offset points", ha="center", va="bottom")
ax2.legend(loc="upper right", bbox_to_anchor=(0.97, 1.0), ncol=2, columnspacing=3.0)   # t_m line in the gap between the columns
plotting.savefig(fig, "figure8_energy_time_history")
plt.close(fig)
