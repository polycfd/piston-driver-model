"""Convergence of the mass-spring model for the reference configuration at the highest driving pressure (water,
M = 0.90, p_g0_lower = 10 MPa): number of elements n = 50, 100 and 200 with the default tolerances, and n = 100
with the absolute and relative tolerances reduced from 1e-6 to 1e-10 and 1e-8. Results in results/convergence.json;
scripts/energy_numbers.py evaluates them.

Usage:  python -m scripts.run_convergence
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one BLAS thread per worker process

import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from scripts.run_parametric_study import summarize  # noqa: E402
from src import parameters as params  # noqa: E402
from src.energy_balance import EnergyAnalysis  # noqa: E402
from src.mass_spring_model import Case, simulate  # noqa: E402
from src.modal_analysis import fundamental_frequency  # noqa: E402

RESULTS = "results/convergence.json"
P_DRIVING, M_REF = 10e6, 0.9
RUNS = [dict(n=50), dict(n=100), dict(n=200), dict(n=100, atol=1e-10, rtol=1e-8)]
N_WORKERS = 4   # at most 4 simulations in parallel


def run(run_spec):
    n = run_spec["n"]
    atol, rtol = run_spec.get("atol", params.ATOL), run_spec.get("rtol", params.RTOL)
    sol = simulate(Case(P_DRIVING, M_REF, n=n), atol=atol, rtol=rtol)
    res = summarize(EnergyAnalysis(sol))
    f1, f1_an = fundamental_frequency(sol)
    return dict(n=n, atol=atol, rtol=rtol, f1=f1, f1_an=f1_an, E_w1=res["E_w1"], eta=res["eta"],
                p_min_t1_tm=res["p_min_t1_tm"], n_steps=res["n_steps"], dt_median=float(np.median(np.diff(sol.t))))


if __name__ == "__main__":
    with Pool(min(N_WORKERS, len(RUNS))) as pool:
        rows = pool.map(run, RUNS, chunksize=1)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    json.dump(rows, open(RESULTS, "w"), indent=1)
    for r in rows:
        print(r)
