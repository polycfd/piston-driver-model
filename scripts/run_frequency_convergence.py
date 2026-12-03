"""Discretization error of the frequency of the fundamental mode in the mass-spring model.

Water, p_g0_lower = 5 MPa, L = 0.15 m (M = 0, 1, 3) and L = 0.05 m (M = 0, 1, 10), with n = 33 (L = 0.05 m only),
100 and 200 elements. The frequency is determined as for Fig. 6 (src.modal_analysis.fundamental_frequency).
Results in results/frequency_convergence.json; scripts/energy_numbers.py evaluates them.

Usage:  python -m scripts.run_frequency_convergence
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # one BLAS thread per worker process

import json  # noqa: E402
from multiprocessing import Pool  # noqa: E402

from scripts.figures.cases import fundamental_frequency_case  # noqa: E402

RESULTS = "results/frequency_convergence.json"
P_DRIVING = 5e6
CASES = ([("water", 0.15, M, P_DRIVING, n) for M in (0.0, 1.0, 3.0) for n in (100, 200)]
         + [("water", 0.05, M, P_DRIVING, n) for M in (0.0, 1.0, 10.0) for n in (33, 100, 200)])
N_WORKERS = 4   # at most 4 simulations in parallel

if __name__ == "__main__":
    rows = json.load(open(RESULTS)) if os.path.exists(RESULTS) else []
    done = {tuple(r["case"]) for r in rows}
    todo = [c for c in CASES if c not in done]
    print(f"{len(todo)} cases to run, {len(done)} already in {RESULTS}")
    if todo:
        with Pool(N_WORKERS) as pool:
            results = pool.map(fundamental_frequency_case, todo, chunksize=1)
        rows += [dict(case=list(c), f=f, f_an=f_an) for c, (f, f_an) in zip(todo, results)]
        os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
        json.dump(rows, open(RESULTS, "w"), indent=1)
