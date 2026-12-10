"""Parameter study of the mass-spring model: one cycle of the bulk motion per case, energy analysis of the
piston-liquid subsystem (src.energy_balance), scalar results written as one JSON line per case to results/<set>.jsonl.

Usage (from the repository root):
    python -m scripts.run_parametric_study base [gas lithium gamma p_upper] [--workers 4]

Cases already present in the output file are skipped, so an interrupted run can be resumed.
"""
import os

# one BLAS thread per worker process, so that the study uses at most MAX_WORKERS cores
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from dataclasses import asdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

from src import parameters as params  # noqa: E402
from src.energy_balance import EnergyAnalysis, settling_time  # noqa: E402
from src.frequency_model import acoustic_period  # noqa: E402
from src.modal_analysis import fundamental_frequency  # noqa: E402
from src.mass_spring_model import Case, simulate  # noqa: E402

# ============================================================
# CASES
# ============================================================

RESULTS_DIR = "results"
MAX_WORKERS = 4


def case_set(name):
    Ms = params.MASS_RATIOS
    if name == "base":           # water, reference geometry, all driving pressures and mass ratios
        return [Case(p, M) for p in params.DRIVING_PRESSURES for M in Ms]
    if name == "gas":            # sensitivity to the lengths of the gas volumes
        return [Case(p, M, L_g_upper=Lu, L_g_lower=Ll) for p in (5e6, 10e6)
                for Lu, Ll in [(0.05, 0.2), (0.2, 0.2), (0.1, 0.1), (0.1, 0.4)] for M in Ms]
    if name == "lithium":        # sensitivity to the liquid
        return [Case(p, M, liquid="lithium") for p in (5e6, 10e6) for M in Ms]
    if name == "gamma":          # sensitivity to the ratio of specific heats
        return [Case(10e6, M, gamma=gam) for gam in (1.3, 5 / 3) for M in Ms]
    if name == "p_upper":        # sensitivity to the initial pressure of the upper gas
        return [Case(10e6, M, p_g0_upper=pu) for pu in (0.5e5, 2e5) for M in Ms]
    raise ValueError(f"unknown case set '{name}'")


# ============================================================
# SCALAR RESULTS OF ONE CASE
# ============================================================

def time_fraction(mask, t, t_a, t_b):
    """Fraction of [t_a, t_b] during which mask holds (mask evaluated at the start of each time step)."""
    sel = (t[:-1] >= t_a) & (t[:-1] < t_b)
    dt = np.diff(t)
    return float(np.sum(dt[sel & mask[:-1]]) / np.sum(dt[sel]))


def half_maximum_width(y, t, i_peak):
    """Full width of the peak of y at i_peak at half its maximum, edges interpolated linearly."""
    half = 0.5 * y[i_peak]
    lo = i_peak
    while lo > 0 and y[lo - 1] >= half:
        lo -= 1
    hi = i_peak
    while hi < len(y) - 1 and y[hi + 1] >= half:
        hi += 1
    t_lo = t[lo] if lo == 0 else np.interp(half, [y[lo - 1], y[lo]], [t[lo - 1], t[lo]])
    t_hi = t[hi] if hi == len(y) - 1 else np.interp(half, [y[hi + 1], y[hi]], [t[hi + 1], t[hi]])
    return t_hi - t_lo


def longest_tension(p, t):
    """Longest uninterrupted interval with p < 0 at any spring, p of shape (springs, time steps) [s].
    The instants at which p changes sign are interpolated linearly."""
    longest = 0.0
    for pj in p:
        neg = pj < 0
        if not neg.any():
            continue
        d = np.diff(neg.astype(np.int8))
        i_on, i_off = np.where(d == 1)[0], np.where(d == -1)[0]
        t_on = t[i_on] - pj[i_on] * (t[i_on + 1] - t[i_on]) / (pj[i_on + 1] - pj[i_on])
        t_off = t[i_off] - pj[i_off] * (t[i_off + 1] - t[i_off]) / (pj[i_off + 1] - pj[i_off])
        if neg[0]:
            t_on = np.concatenate(([t[0]], t_on))
        if neg[-1]:
            t_off = np.concatenate((t_off, [t[-1]]))
        longest = max(longest, np.max(t_off - t_on))
    return longest


def summarize(an):
    """Scalar results of one simulation; energies in % of E_tot, pressures in MPa, times in s."""
    sol, mo, case = an.sol, an.sol.model, an.sol.model.case
    t, t1, tm, t2 = an.t, an.t1, an.tm, an.t2
    pc = an.percent
    T_ac = acoustic_period(case.M, case.L, mo.c)
    cycle = an.window(0, t2)

    # bulk motion
    before_t1 = t <= t1
    i_K = np.argmax(an.K_b[before_t1])
    K_b_max, t_K_b_max = an.K_b[i_K], t[i_K]
    pc_J = lambda E: 100 * E / an.E_tot
    # upper-gas compression during the first rebound
    i_peak = np.argmax(np.where(an.window(0, tm), sol.p_g_upper, -np.inf))
    # wave energy between t_m and t_2 while the upper gas is soft
    soft = an.window(tm, t2) & (an.K_star < 1e-2)
    e_w1 = an.at(an.e_w, tm)
    # root-mean-square wave pressure over the column and t_1 + 3 T_ac <= t <= t_m
    w_rms = np.sqrt(an.time_average(an.w_sq_column_mean, t1 + 3 * T_ac, tm)) if t1 + 3 * T_ac < tm else np.nan

    out = dict(asdict(case), n_springs=mo.n, n_steps=len(t), T_ac=T_ac, t1=t1, tm=tm, t2=t2, E_tot=an.E_tot,
               # accuracy
               E_tot_drift=np.max(np.abs(an.E_tot_t[cycle] / an.E_tot - 1)),
               closure_e_int=np.max(np.abs(an.e_int_from_work - an.e_int)[cycle]) / np.max(an.e_int[cycle]),
               closure_e_int_E_tot=params.A * np.max(np.abs(an.e_int_from_work - an.e_int)[cycle]) / an.E_tot,
               closure_e_w=np.max(np.abs(an.e_w_from_sources - an.e_w)[cycle]) / np.max(an.e_w[cycle]),
               # bulk motion and internal energy
               K_b_max=pc_J(K_b_max), t_K_b_max=t_K_b_max,
               K_b_max_t1_tm=pc_J(an.K_b[an.window(t1, tm)].max()),
               E_int_t1=pc(an.at(an.e_int, t1)),
               e_int_t1_over_K_b_max=100 * params.A * an.at(an.e_int, t1) / K_b_max,
               upper_work_to_e_int_0_t1=-pc(an.at(an.W_upper, t1)),
               upper_work_to_e_int_t1_tm=-pc(an.at(an.W_upper, tm) - an.at(an.W_upper, t1)),
               lower_work_to_e_int_0_t1=pc(an.at(an.W_lower, t1)),
               E_g_upper_gain_K_b_max_t1=pc_J(an.at(an.E_g_upper, t1) - an.E_g_upper[i_K]),
               E_g_lower_loss_K_b_max_t1=pc_J(an.E_g_lower[i_K] - an.at(an.E_g_lower, t1)),
               # wave energy
               E_w_0=pc(an.e_w[0]), E_w1=pc(e_w1), eta=100 * params.A * e_w1 / K_b_max,
               S_upper_0_t1=pc(an.at(an.S_upper, t1)),
               S_upper_t1_tm=pc(an.at(an.S_upper, tm) - an.at(an.S_upper, t1)),
               S_upper_tm_t2=pc(an.at(an.S_upper, t2) - an.at(an.S_upper, tm)),
               S_lower_tm=pc(an.at(an.S_lower, tm)),
               S_lower_max_abs_0_tm=pc(np.max(np.abs(an.S_lower[an.window(0, tm)]))),
               S_lower_max_abs_0_t2=pc(np.max(np.abs(an.S_lower[cycle]))),
               E_w_dev_soft_tm_t2=pc(np.max(np.abs(an.e_w[soft] - e_w1))) if soft.any() else np.nan,
               avg_E_int=pc(an.time_average(an.e_int, t1, t2)), avg_E_w=pc(an.time_average(an.e_w, t1, t2)),
               avg_E_qs=pc(an.time_average(an.e_qs, t1, t2)), avg_E_cross=pc(an.time_average(an.e_cross, t1, t2)),
               p_rms_pred=np.sqrt(mo.rho * mo.c**2 * e_w1 / (mo.n * mo.L0)) / 1e6, p_rms_sim=w_rms / 1e6,
               # upper gas
               p_g_upper_t1=an.at(sol.p_g_upper, t1) / 1e6, p_g_upper_max=sol.p_g_upper[i_peak] / 1e6,
               t_p_g_upper_max=t[i_peak],
               fwhm_p_g_upper=half_maximum_width(sol.p_g_upper, t, i_peak),
               K_star_t1=an.at(an.K_star, t1), K_star_tm=an.at(an.K_star, tm),
               K_star_soft_fraction_tm_t2=time_fraction(an.K_star < 1e-2, t, tm, t2),
               K_star_stiff_fraction_t1_t2=time_fraction(an.K_star > 0.1, t, t1, t2),
               K_star_max_free=an.K_star[an.window(t1 + 3 * T_ac, tm)].max() if t1 + 3 * T_ac < tm else np.nan,
               K_star_lower_max=an.K_star_lower[cycle].max(),
               # liquid pressure
               p_min_t1_tm=sol.p[:, an.window(t1, tm)].min() / 1e6,
               p_min_t1_t2=sol.p[:, an.window(t1, t2)].min() / 1e6,
               p_max_0_tm=sol.p[:, an.window(0, tm)].max() / 1e6,
               p_g_lower_t1=an.at(sol.p_g_lower, t1) / 1e6,
               # velocity of the piston (node 0) relative to the mean velocity of the liquid (nodes 1..n), over one cycle
               u_piston_rel_max=np.max(np.abs(sol.u[0] - sol.u[1:].mean(axis=0))[cycle]) / np.max(np.abs(an.U[cycle])),
               # frequency of the fundamental mode (src.modal_analysis), NaN without a free-oscillation window
               f1=fundamental_frequency(sol)[0] if t1 + 3 * T_ac < tm else np.nan,
               tension_max_duration_t1_tm=longest_tension(sol.p[:, an.window(t1, tm)], t[an.window(t1, tm)]) / T_ac,
               # onset of the standing wave: time after t_1 from which e_w remains within 10 % of e_w(t_m)
               wave_settling_t1=(settling_time(an.e_w, t, t1, tm, tol=0.1) - t1) / T_ac)
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in out.items()}


def run_case(case):
    t0 = time.time()
    sol = simulate(case)
    res = summarize(EnergyAnalysis(sol))
    res["runtime"] = time.time() - t0
    return res


def case_key(d):
    return tuple(d[k] for k in ("p_g0_lower", "M", "liquid", "L", "L_g_upper", "L_g_lower", "gamma", "p_g0_upper", "n"))


def load_results(name):
    fn = os.path.join(RESULTS_DIR, f"{name}.jsonl")
    with open(fn) as fh:
        return [json.loads(line) for line in fh]


def run_set(name, workers=MAX_WORKERS):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fn = os.path.join(RESULTS_DIR, f"{name}.jsonl")
    done = set()
    if os.path.exists(fn):
        done = {case_key(r) for r in load_results(name)}
    cases = [c for c in case_set(name) if case_key(asdict(c)) not in done]
    print(f"{name}: {len(cases)} cases to run, {len(done)} already in {fn}")
    with Pool(min(workers, MAX_WORKERS)) as pool, open(fn, "a") as fh:
        for k, res in enumerate(pool.imap_unordered(run_case, cases), 1):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"  [{k}/{len(cases)}] p = {res['p_g0_lower']/1e6:g} MPa, M = {res['M']:g}: "
                  f"E*_w,1 = {res['E_w1']:.3f} % ({res['runtime']:.1f} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sets", nargs="+", choices=["base", "gas", "lithium", "gamma", "p_upper"])
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help=f"worker processes (at most {MAX_WORKERS})")
    args = parser.parse_args()
    for name in args.sets:
        run_set(name, args.workers)
