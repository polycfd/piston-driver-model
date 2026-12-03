import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one BLAS thread per worker process

import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import plotting  # noqa: E402
from src.frequency_model import mode_X  # noqa: E402
from src.parameters import LIQUIDS  # noqa: E402
from scripts.figures.cases import fundamental_frequency_case  # noqa: E402

# ============================================================
# GENERATION OF FIGURE 6 (included with width = 0.8\linewidth)
# beta = c/(f L) of the fundamental mode from the mass-spring model (water and lithium, L = 0.15 m and 0.05 m,
# n = 100, p_g0_lower = 5 MPa) and from tan(2 pi/beta) + M 2 pi/beta = 0. The simulated frequency is the maximum
# of the Hann-windowed discrete Fourier transform of the pressure at xi/L = 0.25 over t_1 + 3 T_ac <= t <= t_m
# (src.modal_analysis). The mass ratios of the two column lengths are interleaved so that no symbols overlap.
# The frequencies are cached in results/ so that the figure can be redrawn without repeating the simulations.
# ============================================================

P_DRIVING, N_SPRINGS = 5e6, 100
MASS_RATIOS = {0.15: [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0],
               0.05: [0.25, 0.75, 1.5, 2.5, 4.0, 6.0, 8.0, 10.0]}
CASES = [(liquid, L, M, P_DRIVING, N_SPRINGS) for liquid in ("water", "lithium")
         for L, Ms in MASS_RATIOS.items() for M in Ms]
CACHE = "results/figure6_frequencies.json"
N_WORKERS = 4   # at most 4 simulations in parallel


def load_frequencies():
    rows = json.load(open(CACHE)) if os.path.exists(CACHE) else []
    done = {tuple(r["case"]) for r in rows}
    todo = [c for c in CASES if c not in done]
    if todo:
        with Pool(N_WORKERS) as pool:
            results = pool.map(fundamental_frequency_case, todo, chunksize=1)
        rows += [dict(case=list(c), f=f, f_an=f_an) for c, (f, f_an) in zip(todo, results)]
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(rows, open(CACHE, "w"), indent=1)
    return {tuple(r["case"]): (r["f"], r["f_an"]) for r in rows}


STYLE = {("water", 0.15): dict(marker="o", s=14, facecolors=plotting.BLUE, edgecolors=plotting.BLUE, zorder=4),
         ("lithium", 0.15): dict(marker="o", s=48, facecolors="none", edgecolors=plotting.ORANGE, zorder=3),
         ("water", 0.05): dict(marker="s", s=11, facecolors=plotting.BLUE, edgecolors=plotting.BLUE, zorder=4),
         ("lithium", 0.05): dict(marker="s", s=40, facecolors="none", edgecolors=plotting.ORANGE, zorder=3)}

if __name__ == "__main__":
    freq = load_frequencies()

    fig, ax = plotting.figure(0.8, 2.9)
    M_fine = np.linspace(0.0, 10.2, 512)
    ax.plot(M_fine, [2 * np.pi / mode_X(M) for M in M_fine], color=plotting.INK, lw=1.0, zorder=2,
            label=r"$\tan(2\pi/\beta) + M\,2\pi/\beta = 0$")
    for liquid in ("water", "lithium"):
        c = LIQUIDS[liquid][1]
        for L, Ms in MASS_RATIOS.items():
            beta = [c / (freq[(liquid, L, M, P_DRIVING, N_SPRINGS)][0] * L) for M in Ms]
            ax.scatter(Ms, beta, linewidths=0.9, label=f"{liquid}, $L={L:.2f}$ m", **STYLE[(liquid, L)])
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(1.9, 4.1)
    ax.set_xlabel(r"$M$")
    ax.set_ylabel(r"$\beta$")
    ax.legend(loc="lower right")
    plotting.savefig(fig, "figure6_frequency_model_validation")
    plt.close(fig)
