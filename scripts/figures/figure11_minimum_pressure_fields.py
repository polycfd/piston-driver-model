import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one BLAS thread per worker process

from multiprocessing import Pool  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator  # noqa: E402

from src import plotting  # noqa: E402
from scripts.figures.cases import minimum_pressure_profile  # noqa: E402

# ============================================================
# GENERATION OF FIGURE 11 (three subfigures, each included with width = 0.49\textwidth)
# Minimum pressure at each position after the first rebound, p_min(xi) = min over t_1 <= t <= t_m of p(xi, t),
# for water with the default geometry, 0 <= M <= 2 in steps of 0.02 and three driving pressures.
# t_1 and t_m are the sign changes of the center-of-mass velocity U (src.energy_balance.cycle_times).
# The profiles are cached in results/ so that the figure can be redrawn without repeating the simulations.
# ============================================================

DRIVING_PRESSURES = np.array([1e6, 5e6, 10e6])
MASS_RATIOS = np.round(np.linspace(0.0, 2.0, 101), 2)
CACHE = "results/figure11_minimum_pressure.npz"
N_WORKERS = 4   # at most 4 simulations in parallel


def compute_minimum_pressure():
    tasks = [(p, M) for p in DRIVING_PRESSURES for M in MASS_RATIOS]
    with Pool(N_WORKERS) as pool:
        profiles = pool.map(minimum_pressure_profile, tasks, chunksize=1)
    p_min = np.array(profiles).reshape(len(DRIVING_PRESSURES), len(MASS_RATIOS), -1)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, p_min=p_min, driving_pressures=DRIVING_PRESSURES, mass_ratios=MASS_RATIOS)
    return p_min


def load_minimum_pressure():
    if os.path.exists(CACHE):
        data = np.load(CACHE)
        if (np.array_equal(data["driving_pressures"], DRIVING_PRESSURES)
                and np.array_equal(data["mass_ratios"], MASS_RATIOS)):
            return data["p_min"]
    return compute_minimum_pressure()


if __name__ == "__main__":
    p_min = load_minimum_pressure() / 1e6          # [MPa], shape (pressure, M, spring)
    n = p_min.shape[-1]
    xi = (np.arange(1, n + 1) - 0.5) / n           # centers of springs j = 1..n, xi/L

    for k, p_g0_lower in enumerate(DRIVING_PRESSURES):
        fig, ax = plotting.figure(0.49, 2.2)
        im = ax.pcolormesh(MASS_RATIOS, xi, p_min[k].T, cmap="Blues_r",
                           vmin=p_min[k].min(), vmax=0.0, shading="nearest", rasterized=True)
        cbar = plotting.colorbar(fig, im, ax, r"$p_{\min}$ [MPa]", extend="max")
        cbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel(r"$M$")
        ax.set_ylabel(r"$\xi/L$")
        ax.set_xticks(np.arange(0.0, 2.01, 0.5))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        plotting.savefig(fig, f"figure11_minimum_pressure_fields_{int(p_g0_lower / 1e5)}bar")
        plt.close(fig)
