"""Numbers of the analysis of the mass-spring model: convergence, standing-wave onset and mode shape, frequency of
the fundamental mode, energy balances, generation of wave energy during the rebound, its dependence on the mass ratio,
the driving pressure and the other parameters, minimum pressures, comparison with CFD and stiffness of the gas
volumes. Computed from the parameter study, from the time histories of the example cases and from the cached results
of the figure scripts.

Requires results/<set>.jsonl from:  python -m scripts.run_parametric_study base gas lithium gamma p_upper
results/convergence.json from:  python -m scripts.run_convergence
results/frequency_convergence.json from:  python -m scripts.run_frequency_convergence
results/frequency_validation.json from:  python -m scripts.figures.frequency_model_validation
and results/minimum_pressure_fields.npz from:  python -m scripts.figures.minimum_pressure_fields
Usage:  python -m scripts.energy_numbers      (also writes results/energy_numbers.txt)
"""
import io
import json
import os
from contextlib import redirect_stdout

import numpy as np

from scripts.figures.cases import analysis, P_EXAMPLE, M_EXAMPLE
from scripts.run_parametric_study import RESULTS_DIR, load_results
from src import parameters as params
from src.mass_spring_model import Case, Model, simulate
from src.modal_analysis import fundamental_mode
from src.frequency_model import mode_X

P_EX, M_EX = 10e6, 0.9                       # example case of the energy transfer during the rebound (water)
VERIFICATION_CASES = [(1e6, 0.0), (1e6, 0.9), (10e6, 0.0), (10e6, 0.9)]   # verification of the energy balances
WAVE_ENERGY_PRESSURES = [1e6, 2e6, 3e6, 5e6, 10e6]                         # wave energy versus mass ratio
INCREMENT_MASS_RATIOS = [0.0, 0.1, 0.5, 0.7, 1.0, 1.2, 1.5, 2.0]          # wave-energy source before/after t_1
STIFFNESS_PRESSURES = [1e6, 2e6, 3e6, 5e6, 10e6]                           # stiffness ratio at t_1


def select(rows, **kw):
    out = [r for r in rows if all(np.isclose(r[k], v) if isinstance(v, float) else r[k] == v for k, v in kw.items())]
    return sorted(out, key=lambda r: r["M"])


def one(rows, **kw):
    out = select(rows, **kw)
    assert len(out) == 1, (kw, len(out))
    return out[0]


def col(rows, key):
    return np.array([r[key] for r in rows])


def rng(x, fmt):
    return f"{fmt.format(np.nanmin(x))} - {fmt.format(np.nanmax(x))}"


def section(title):
    print(f"\n=== {title} " + "=" * max(0, 100 - len(title)))


def report():
    base = load_results("base")
    sens = {name: load_results(name) for name in ("gas", "lithium", "gamma", "p_upper")
            if os.path.exists(os.path.join(RESULTS_DIR, f"{name}.jsonl"))}
    an = analysis(P_EX, M_EX)
    ex = one(base, p_g0_lower=P_EX, M=M_EX)
    MPa = lambda p: f"{p / 1e6:g} MPa"

    section("Model: initial state and parameters")
    print(f"hydrostatic pressure difference over the column, rho g L = {params.LIQUIDS['water'][0] * params.g * params.L:.0f} Pa")
    print(f"density ratio piston/liquid: water {params.rho_piston / params.LIQUIDS['water'][0]:.2f}, "
          f"lithium {params.rho_piston / params.LIQUIDS['lithium'][0]:.2f}")
    mo = Model(Case(P_EX, M_EX))
    ell0 = np.diff(mo.x0)
    print(f"relative difference between unstressed and initial density: {rng(mo.L0 / ell0 - 1, '{:.2e}')}")

    section("Convergence and time-integration tolerances (water, M = 0.90, 10 MPa)")
    fn = os.path.join(RESULTS_DIR, "convergence.json")
    if not os.path.exists(fn):
        print("convergence: run python -m scripts.run_convergence first")
    else:
        rows = json.load(open(fn))
        ref = [r for r in rows if r["atol"] == params.ATOL and r["rtol"] == params.RTOL]
        print("n | f_1 [Hz] | E*_w,1 [%] | eta [%] | p_min (t_1..t_m) [MPa] | steps | median time step [s]")
        for r in sorted(ref, key=lambda r: r["n"]):
            print(f"  {r['n']:3d} | {r['f1']:7.1f} | {r['E_w1']:.3f} | {r['eta']:.2f} | {r['p_min_t1_tm']:6.1f} | "
                  f"{r['n_steps']} | {r['dt_median']:.2e}")
        r100 = next(r for r in ref if r["n"] == 100)
        r200 = next(r for r in ref if r["n"] == 200)
        print(f"analytical f_1 = {r100['f1_an']:.1f} Hz; change from n = 100 to n = 200: "
              f"f_1 {100 * abs(r200['f1'] / r100['f1'] - 1):.2f} %, E*_w,1 {100 * abs(r200['E_w1'] / r100['E_w1'] - 1):.1f} %, "
              f"eta {100 * abs(r200['eta'] / r100['eta'] - 1):.1f} %, p_min {100 * abs(r200['p_min_t1_tm'] / r100['p_min_t1_tm'] - 1):.1f} %")
        for r in rows:
            if r not in ref:
                print(f"tolerances atol = {r['atol']:.0e}, rtol = {r['rtol']:.0e} (n = {r['n']}): "
                      f"{100 * (r['n_steps'] / r100['n_steps'] - 1):+.0f} % time steps, "
                      f"p_min changes by {100 * abs(r['p_min_t1_tm'] / r100['p_min_t1_tm'] - 1):.2f} %, "
                      f"E*_w,1 by {100 * abs(r['E_w1'] / r100['E_w1'] - 1):.2f} %, f_1 by {100 * abs(r['f1'] / r100['f1'] - 1):.2f} %")

    section("Linear elasticity of the liquid")
    rho_c2 = params.LIQUIDS["water"][0] * params.LIQUIDS["water"][1]**2
    for p, M in ((10e6, 0.9), (5e6, 0.9)):
        r = one(base, p_g0_lower=p, M=M)
        print(f"water, {MPa(p)}, M = {M}: maximum liquid pressure (0 <= t <= t_m) {r['p_max_0_tm']:.1f} MPa, strain "
              f"{100 * r['p_max_0_tm'] * 1e6 / rho_c2:.2f} %; minimum after the first rebound {r['p_min_t1_tm']:.1f} MPa, "
              f"strain {100 * r['p_min_t1_tm'] * 1e6 / rho_c2:.2f} %")
    dKdp = 7.0   # pressure derivative of the bulk modulus of water (Tait-type equation of state), input
    print(f"with dK/dp = {dKdp:g}: bulk modulus at +-80 MPa differs from rho c^2 = {rho_c2 / 1e9:.2f} GPa by "
          f"{100 * dKdp * 80e6 / rho_c2:.1f} %")

    section(f"Onset of the standing wave and mode shape (water, {MPa(P_EXAMPLE)}, M = {M_EXAMPLE})")
    print("time after t_1 from which E*_w remains within 10 % of E*_w,1, in units of T_ac:")
    for p in params.DRIVING_PRESSURES:
        print(f"  {MPa(p):>8}, 0 <= M <= 2: {rng(col(select(base, p_g0_lower=p), 'wave_settling_t1'), '{:.2f}')}")
    rows = [r for r in base if r["p_g0_lower"] >= 4e6]
    print(f"p >= 4 MPa, 0 <= M <= 2: at most {col(rows, 'wave_settling_t1').max():.2f} T_ac")
    r = one(base, p_g0_lower=P_EXAMPLE, M=M_EXAMPLE)
    beta = r["T_ac"] * params.LIQUIDS["water"][1] / params.L
    print(f"pressure map: one period of the fundamental mode corresponds to Delta tau = {beta:.2f}; the standing wave is "
          f"established at tau - tau_1 = {r['wave_settling_t1'] * beta:.2f}")
    m = fundamental_mode(analysis(P_EXAMPLE, M_EXAMPLE).sol)
    print(f"mode shape: window {m['window'][0] * 1e3:.3f} - {m['window'][1] * 1e3:.3f} ms ({m['window_periods']:.1f} T_ac); "
          f"f_1 = {m['f1']:.1f} Hz (analytical {m['f1_an']:.1f} Hz, {100 * (m['f1'] / m['f1_an'] - 1):+.2f} %)")
    print(f"  normalized amplitude vs |sin(X (1 - xi/L))|: rms deviation {m['rms_deviation']:.4f}; "
          f"phase spread along the column {np.ptp(m['phase']):.3f} deg")
    print(f"  antinode: simulation xi/L = {m['antinode']:.3f}, analytical {m['antinode_an']:.3f}")
    print(f"  second mode: f_2/f_1 = {m['f2'] / m['f1']:.3f} (analytical {m['X2'] / m['X1']:.3f}), antinode closest to the "
          f"piston at xi/L = {1 - 3 * np.pi / (2 * m['X2']):.3f}, amplitude at the piston {100 * m['second_to_first_at_piston']:.0f} % "
          f"of the fundamental mode")

    section("Frequency of the fundamental mode compared with the analytical model")
    fn = os.path.join(RESULTS_DIR, "frequency_validation.json")
    if not os.path.exists(fn):
        print("frequency validation: run python -m scripts.figures.frequency_model_validation first")
    else:
        rows = json.load(open(fn))
        dev = {}
        for r in rows:
            liquid, L = r["case"][0], r["case"][1]
            dev.setdefault((liquid, L), []).append(100 * (r["f"] / r["f_an"] - 1))
        for (liquid, L), d in sorted(dev.items()):
            print(f"  {liquid:8s} L = {L:.2f} m: deviation of f from the analytical model {rng(np.array(d), '{:+.2f}')} %")
        d = np.concatenate([np.array(v) for v in dev.values()])
        print(f"all cases of the frequency validation (n = 100): {rng(d, '{:+.2f}')} %")
    fn = os.path.join(RESULTS_DIR, "frequency_convergence.json")
    if not os.path.exists(fn):
        print("discretization error: run python -m scripts.run_frequency_convergence first")
    else:
        rows = json.load(open(fn))
        f = {(r["case"][1], r["case"][2], r["case"][4]): r["f"] for r in rows}
        f_an = {(r["case"][1], r["case"][2]): r["f_an"] for r in rows}
        print("discretization error (water, 5 MPa): L | M | f_analytical [Hz] | deviation for n = 33, 100, 200 [%] | "
              "ratio of deviations | f_inf = 2 f_200 - f_100 [Hz] | deviation of f_inf [%]")
        dev_inf = []
        for (L, M), fa in sorted(f_an.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
            d = {n: 100 * (f[(L, M, n)] / fa - 1) for n in (33, 100, 200) if (L, M, n) in f}
            f_inf = 2 * f[(L, M, 200)] - f[(L, M, 100)]
            dev_inf.append(100 * (f_inf / fa - 1))
            ratios = ", ".join(f"{d[a] / d[b]:.2f}" for a, b in ((33, 100), (100, 200)) if a in d)
            print(f"  {L:.2f} | {M:4.1f} | {fa:8.1f} | " + ", ".join(f"{d.get(n, float('nan')):+.2f}" for n in (33, 100, 200))
                  + f" | {ratios} | {f_inf:8.1f} | {dev_inf[-1]:+.3f}")
        print(f"  largest deviation of f_inf: {np.max(np.abs(dev_inf)):.3f} %")
    print("beta = c/(f_1 L) at fixed M for driving pressures of 2-10 MPa (water) and for halved and doubled gas volumes "
          "(5 and 10 MPa):")
    gas_rows = sens.get("gas", [])
    for M in (0.5, 1.0, 2.0):
        rows = [r for r in select(base, M=M) if r["p_g0_lower"] >= 2e6] + select(gas_rows, M=M)
        beta = np.array([params.LIQUIDS[r["liquid"]][1] / (r["f1"] * r["L"]) for r in rows])
        print(f"  M = {M}: {len(rows)} cases, beta = {rng(beta, '{:.4f}')}, spread {100 * (beta.max() / beta.min() - 1):.3f} %")

    section("Total energy")
    print(f"max relative change of E_tot over one cycle (all base cases): {col(base, 'E_tot_drift').max():.1e}")
    for p in params.DRIVING_PRESSURES:
        K = col(select(base, p_g0_lower=p), "K_b_max")
        print(f"  {MPa(p):>8}: K_b,max/E_tot = {rng(K, '{:.2f}')} %, spread over M: {100 * (K.max() / K.min() - 1):.2f} %")

    section("Energy balance of the piston-liquid subsystem")
    print(f"e_int(0) at the example case (hydrostatic pre-load): {an.percent(an.e_int[0]):.1e} % of E_tot")
    for p, M in VERIFICATION_CASES:
        a = analysis(p, M)
        sel = a.t <= a.t2
        d = np.max(np.abs(a.e_int_from_work - a.e_int)[sel])
        print(f"  {MPa(p)}, M = {M}: closure e_int = {d / a.e_int[sel].max():.1e} of max e_int "
              f"= {params.A * d / a.E_tot:.1e} of E_tot; closure e_w = "
              f"{np.max(np.abs(a.e_w_from_sources - a.e_w)[sel]) / a.e_w[sel].max():.1e} of max e_w")
    print(f"closure e_int, all base cases: max {col(base, 'closure_e_int').max():.2e}, "
          f"median {np.median(col(base, 'closure_e_int')):.1e} (of max e_int); max {col(base, 'closure_e_int_E_tot').max():.2e} "
          f"of E_tot")
    for p in (1e6, 10e6):
        rows = [r for r in select(base, p_g0_lower=p) if r["M"] > 0]
        print(f"  {MPa(p):>8}: |u_piston - mean liquid velocity| / max |U| over one cycle, M > 0: "
              f"{rng(100 * col(rows, 'u_piston_rel_max'), '{:.0f}')} %")

    section("Quasi-static compression and wave energy")
    print(f"example: cycle average of the cross term = {100 * ex['avg_E_cross'] / ex['avg_E_int']:.1f} % of the "
          f"cycle average of e_int")
    for p in (10e6, 1e6):
        rows = [r for r in select(base, p_g0_lower=p) if r["M"] <= 2.0]
        print(f"  {MPa(p):>8}, 0 <= M <= 2: e_qs/e_int (cycle averages) = "
              f"{rng(100 * col(rows, 'avg_E_qs') / col(rows, 'avg_E_int'), '{:.0f}')} %")
    rows = [r for p in WAVE_ENERGY_PRESSURES for r in select(base, p_g0_lower=p)]
    dev = 100 * np.abs(col(rows, "p_rms_pred") / col(rows, "p_rms_sim") - 1)
    print(f"p_rms from the wave energy vs simulation, driving pressures of 1, 2, 3, 5 and 10 MPa: max {np.nanmax(dev):.1f} %, median {np.nanmedian(dev):.1f} %"
          f" ({np.sum(np.isnan(dev))} cases without free oscillation window)")

    section(f"Generation of wave energy during the first rebound (example: water, {MPa(P_EX)}, M = {M_EX})")
    T_ac = ex["T_ac"]
    print(f"t_1 = {ex['t1'] * 1e3:.3f} ms, t_m = {ex['tm'] * 1e3:.3f} ms, t_2 = {ex['t2'] * 1e3:.3f} ms, "
          f"T_ac = {T_ac * 1e3:.3f} ms")
    print(f"maximum of p_g^upper {(ex['t_p_g_upper_max'] - ex['t1']) / T_ac:.4f} T_ac after t_1; "
          f"p_g^upper(t_1) = {ex['p_g_upper_t1']:.1f} MPa, maximum {ex['p_g_upper_max']:.1f} MPa")
    for p in (10e6, 1e6):
        rows = select(base, p_g0_lower=p)
        print(f"  {MPa(p):>8}, 0 <= M <= 2: (t_2 - t_1)/T_ac = {rng((col(rows, 't2') - col(rows, 't1')) / col(rows, 'T_ac'), '{:.2f}')}")
    print(f"K_b maximum at t = {ex['t_K_b_max'] * 1e3:.2f} ms: K*_b,max = {ex['K_b_max']:.2f} %")
    print(f"E*_w at t = 0 (step application of p_g0_lower): {ex['E_w_0']:.4f} %")
    above = (an.sol.p_g_upper > 100e6) & (an.t <= an.tm)
    t_above = np.sum(np.diff(an.t)[above[:-1]])
    print(f"first rebound: p_g^upper > 100 MPa for {t_above * 1e3:.3f} ms; T_ac = {T_ac * 1e3:.3f} ms; "
          f"full width at half maximum of p_g^upper = {ex['fwhm_p_g_upper'] * 1e3:.3f} ms")
    print(f"K*(t_1) = {ex['K_star_t1']:.1f}")
    print(f"E*_int(t_1) = {ex['E_int_t1']:.2f} %, K*_b,max = {ex['K_b_max']:.2f} %")
    print(f"between the maximum of K_b and t_1: upper gas takes up {ex['E_g_upper_gain_K_b_max_t1']:.2f} %, "
          f"lower gas supplies {ex['E_g_lower_loss_K_b_max_t1']:.2f} %")
    print(f"work of the upper gas on the internal energy: {ex['upper_work_to_e_int_0_t1']:+.2f} % (0..t_1), "
          f"{ex['upper_work_to_e_int_t1_tm']:+.2f} % (t_1..t_m)")
    print(f"int Pi_upper dt: {ex['S_upper_0_t1']:+.2f} % (0..t_1), {ex['S_upper_t1_tm']:+.2f} % (t_1..t_m)")
    print(f"maximum of K*_b between t_1 and t_m (after the rebound): {ex['K_b_max_t1_tm']:.2f} %")
    print(f"E*_w,1 = {ex['E_w1']:.3f} %; max |E*_w - E*_w,1| on [t_m, t_2] while K* < 1e-2: {ex['E_w_dev_soft_tm_t2']:.4f} %")
    print(f"int_0^t Pi_lower dt': {ex['S_lower_tm']:.1e} % at t_m; maximum magnitude {ex['S_lower_max_abs_0_tm']:.1e} % "
          f"(0 <= t <= t_m), {ex['S_lower_max_abs_0_t2']:.1e} % (0 <= t <= t_2)")
    print(f"example: p_g^lower(t_1) = {ex['p_g_lower_t1']:.2f} MPa; acceleration until the maximum of K_b at "
          f"{ex['t_K_b_max'] * 1e3:.2f} ms = {ex['t_K_b_max'] / ex['T_ac']:.1f} T_ac; Strouhal number L/(c Delta t): "
          f"acceleration {params.L / (params.LIQUIDS['water'][1] * ex['t_K_b_max']):.3f}, rebound (full width at half "
          f"maximum of p_g^upper) {params.L / (params.LIQUIDS['water'][1] * ex['fwhm_p_g_upper']):.2f}")
    print(f"all base cases: (t_2 - t_1)/T_ac = {rng((col(base, 't2') - col(base, 't1')) / col(base, 'T_ac'), '{:.2f}')}, "
          f"(t_m - t_1)/T_ac = {rng((col(base, 'tm') - col(base, 't1')) / col(base, 'T_ac'), '{:.2f}')}")
    print(f"int_0^t Pi_lower dt', all base cases: at t_m at most {np.abs(col(base, 'S_lower_tm')).max():.1e} %, "
          f"maximum magnitude over [0, t_2] {col(base, 'S_lower_max_abs_0_t2').max():.1e} % of E_tot")

    section("Dependence on mass ratio and driving pressure")
    print("maximum over M (p >= 4 MPa): max E*_w,1 [%], max eta [%], M at max E*_w,1 (M at max eta)")
    for p in [p for p in params.DRIVING_PRESSURES if p >= 4e6]:
        rows = select(base, p_g0_lower=p)
        E, eta, M = col(rows, "E_w1"), col(rows, "eta"), col(rows, "M")
        print(f"  {MPa(p):>8}: {E.max():.2f}, {eta.max():.1f}, M = {M[np.argmax(E)]:g} ({M[np.argmax(eta)]:g})")
    rows = select(base, p_g0_lower=10e6)
    E = {r["M"]: r["E_w1"] for r in rows}
    print(f"10 MPa: E*_w,1(M=1.1)/E*_w,1(M=0) = {E[1.1] / E[0.0]:.1f}, /E*_w,1(M=2) = {E[1.1] / E[2.0]:.1f}")
    print("wave-energy source of the upper gas before and after t_1 (10 MPa): M | int Pi_upper 0..t_1 | t_1..t_m | E*_w,1 | removed fraction")
    for M in INCREMENT_MASS_RATIOS:
        r = one(base, p_g0_lower=10e6, M=M)
        print(f"  {M:4.1f} | {r['S_upper_0_t1']:6.2f} | {r['S_upper_t1_tm']:+6.2f} | {r['E_w1']:5.2f} | "
              f"{-100 * r['S_upper_t1_tm'] / r['S_upper_0_t1']:6.1f} %")
    rows = [r for r in base if r["M"] <= 0.2 and r["p_g0_lower"] >= 2e6]
    print(f"M <= 0.2, p >= 2 MPa: E*_w,1 = {rng(col(rows, 'E_w1'), '{:.3f}')} %")
    rows = select(base, p_g0_lower=3e6)
    E, M = col(rows, "E_w1"), col(rows, "M")
    loc = [i for i in range(len(E)) if (i == 0 or E[i] > E[i - 1]) and (i == len(E) - 1 or E[i] > E[i + 1])]
    print("3 MPa local maxima of E*_w,1: " + ", ".join(f"M = {M[i]:g} ({E[i]:.3f} %)" for i in loc))
    rows = select(base, p_g0_lower=2e6)
    E, M = col(rows, "E_w1"), col(rows, "M")
    print(f"2 MPa: largest E*_w,1 = {E.max():.3f} % at M = {M[np.argmax(E)]:g}; max for M >= 0.5: {E[M >= 0.5].max():.3f} %")
    rows = select(base, p_g0_lower=1e6)
    print(f"1 MPa: max E*_w,1 = {col(rows, 'E_w1').max():.4f} %, max eta = {col(rows, 'eta').max():.3f} %")
    print("stiffness ratio and stored energy at t_1 (M = 0.90): p | K*(t_1) | A e_int(t_1)/K_b,max [%]")
    for p in STIFFNESS_PRESSURES:
        r = one(base, p_g0_lower=p, M=0.9)
        print(f"  {MPa(p):>8} | {r['K_star_t1']:5.1f} | {r['e_int_t1_over_K_b_max']:4.0f}")
    print("rebound duration (full width at half maximum of p_g^upper) / T_ac:")
    for p in params.DRIVING_PRESSURES:
        rows = select(base, p_g0_lower=p)
        f = col(rows, "fwhm_p_g_upper") / col(rows, "T_ac")
        M = col(rows, "M")
        sel = (M >= 0.9) & (M <= 1.4)
        print(f"  {MPa(p):>8}: 0 <= M <= 2: {rng(f, '{:.2f}')}; 0.9 <= M <= 1.4: {rng(f[sel], '{:.2f}')}")
    print(f"example: p_rms from the wave energy = {ex['p_rms_pred']:.1f} MPa, simulation {ex['p_rms_sim']:.1f} MPa")
    print("correlation of -min p (t_1 <= t <= t_m) with sqrt(E*_w,1) over M:")
    for p in params.DRIVING_PRESSURES:
        rows = select(base, p_g0_lower=p)
        r = np.corrcoef(-col(rows, "p_min_t1_tm"), np.sqrt(col(rows, "E_w1")))[0, 1]
        print(f"  {MPa(p):>8}: r = {r:.3f}")

    P_all = sorted({r["p_g0_lower"] for r in base})
    E = {(r["p_g0_lower"], r["M"]): r["E_w1"] for r in base}
    Ms = sorted({r["M"] for r in base})
    mono = [M for M in Ms if all(E[(a, M)] < E[(b, M)] for a, b in zip(P_all, P_all[1:]) if a >= 3e6)]
    print(f"E*_w,1 increases monotonically with the driving pressure from 3 MPa upward for M = {mono[0]:g} - {mono[-1]:g} "
          f"({len(mono)} mass ratios: {', '.join(f'{M:g}' for M in mono)})")
    for p in [p for p in P_all if p >= 4e6]:
        Ep = np.array([E[(p, M)] for M in Ms])
        i_max = int(np.argmax(Ep))
        i_min = int(np.argmin(Ep[:i_max + 1]))
        print(f"  {MPa(p):>8}: minimum of E*_w,1 below the main maximum at M = {Ms[i_min]:g} ({Ep[i_min]:.3f} %)")

    section("Sensitivity to the gas volumes, the gas and the liquid")
    print("mass ratio of the maximum of E*_w,1 and of eta, and the maximum of eta "
          "ordered by the rebound duration (full width at half maximum of p_g^upper at that mass ratio):")
    sens_var = [("reference", base, {}), ("L_g^upper = 0.05 m", sens.get("gas"), dict(L_g_upper=0.05)),
                ("L_g^upper = 0.20 m", sens.get("gas"), dict(L_g_upper=0.2)),
                ("L_g^lower = 0.10 m", sens.get("gas"), dict(L_g_lower=0.1)),
                ("L_g^lower = 0.40 m", sens.get("gas"), dict(L_g_lower=0.4)), ("lithium", sens.get("lithium"), {}),
                ("gamma = 1.3", sens.get("gamma"), dict(gamma=1.3)), ("gamma = 5/3", sens.get("gamma"), dict(gamma=5 / 3)),
                ("p_g0^upper = 0.05 MPa", sens.get("p_upper"), dict(p_g0_upper=0.5e5)),
                ("p_g0^upper = 0.2 MPa", sens.get("p_upper"), dict(p_g0_upper=2e5))]
    for p in (5e6, 10e6):
        pts = []
        for label, rows, kw in sens_var:
            rr = [r for r in select(rows or [], p_g0_lower=p, **kw) if r["M"] <= 2.0]
            if not rr:
                continue
            M_, E_, eta_ = col(rr, "M"), col(rr, "E_w1"), col(rr, "eta")
            j = int(np.argmax(eta_))
            pts.append((rr[j]["fwhm_p_g_upper"] / rr[j]["T_ac"], eta_[j], label, M_[np.argmax(E_)], M_[j]))
        pts.sort()
        same = all(a[3] == a[4] for a in pts)
        mono_eta = all(a[1] > b[1] for a, b in zip(pts, pts[1:]))
        print(f"  {MPa(p):>8}: M of the maximum {min(a[4] for a in pts):g} - {max(a[4] for a in pts):g}, same for E*_w,1 and "
              f"eta: {same}; maximum of eta {min(a[1] for a in pts):.1f} - {max(a[1] for a in pts):.1f} %; decreases "
              f"monotonically with the rebound duration ({pts[0][0]:.2f} - {pts[-1][0]:.2f} T_ac): {mono_eta}")
    print("maximum of E*_w,1 for each variation (0 <= M <= 2): variation | 5 MPa: M_max, eta_max [%] | 10 MPa: M_max, eta_max [%]")
    for label, rows, kw in sens_var:
        if rows is None:
            continue
        cells = []
        for p in (5e6, 10e6):
            rr = [r for r in select(rows, p_g0_lower=p, **kw) if r["M"] <= 2.0]
            if not rr:
                cells.append("   --,    --")
                continue
            E, eta, M = col(rr, "E_w1"), col(rr, "eta"), col(rr, "M")
            i = np.argmax(E)
            cells.append(f"{M[i]:5.1f}, {eta[i]:5.1f}")
        print(f"  {label:<22} | {cells[0]} | {cells[1]}")

    section("Minimum pressure after the first rebound")
    print(f"all base cases: (t_m - t_1)/T_ac = {rng((col(base, 'tm') - col(base, 't1')) / col(base, 'T_ac'), '{:.2f}')}")
    print(f"longest uninterrupted tension at any position, t_1 <= t <= t_m, all base cases: "
          f"{col(base, 'tension_max_duration_t1_tm').max():.2f} T_ac")
    print("mass ratio of the most negative pressure (t_1 <= t <= t_m) and of the maximum of E*_w,1:")
    for p in params.DRIVING_PRESSURES:
        rows = select(base, p_g0_lower=p)
        M = col(rows, "M")
        print(f"  {MPa(p):>8}: M = {M[np.argmin(col(rows, 'p_min_t1_tm'))]:g} and M = {M[np.argmax(col(rows, 'E_w1'))]:g}")
    fn = os.path.join(RESULTS_DIR, "minimum_pressure_fields.npz")
    if not os.path.exists(fn):
        print("minimum-pressure fields: run python -m scripts.figures.minimum_pressure_fields first")
    else:
        data = np.load(fn)
        p_min, Ms = data["p_min"] / 1e6, data["mass_ratios"]
        xi = (np.arange(1, p_min.shape[-1] + 1) - 0.5) / p_min.shape[-1]
        print(f"minimum-pressure fields (0 <= M <= 2 in steps of {Ms[1] - Ms[0]:g}):")
        for k, p in enumerate(data["driving_pressures"]):
            A = p_min[k]
            i, j = np.unravel_index(A.argmin(), A.shape)
            col_min = A.min(axis=1)
            strong = col_min <= 0.5 * A.min()
            lo = hi = i
            while lo > 0 and strong[lo - 1]:
                lo -= 1
            while hi < len(Ms) - 1 and strong[hi + 1]:
                hi += 1
            loc = xi[A.argmin(axis=1)]
            mid = (Ms >= 0.5) & (Ms <= 1.5)
            print(f"  {MPa(p):>8}: most negative p_min = {A.min():.1f} MPa at M = {Ms[i]:g}, xi/L = {xi[j]:.3f}; "
                  f"p_min below half of it for M = {Ms[lo]:g} - {Ms[hi]:g}; "
                  f"fraction of the column under tension at some instant: smallest {(A < 0).mean(axis=1).min():.2f}, "
                  f"smallest for M >= 0.5 {(A < 0).mean(axis=1)[Ms >= 0.5].min():.2f}")
            print(f"            location of the most negative p_min, 0.5 <= M <= 1.5: xi/L <= {loc[mid].max():.2f}, "
                  f"xi/L <= 0.1 for {100 * np.mean(loc[mid] <= 0.1):.0f} % of the mass ratios; "
                  f"for M = {Ms[lo]:g} - {Ms[hi]:g}: xi/L = {rng(loc[lo:hi + 1], '{:.2f}')}; "
                  f"max |p_min| for M >= 1: {-col_min[Ms >= 1].min():.2f} MPa")

    section("Comparison with CFD (water, 5 MPa, M = 0.90, gas pressures, 0 <= t <= 8 ms)")
    cfd_dir = "data/cfd"
    t_c, p_l_c = np.loadtxt(os.path.join(cfd_dir, "gasbot_5MPa_water_M089.csv"), delimiter=",", usecols=(0, 3)).T
    p_u_c = np.loadtxt(os.path.join(cfd_dir, "gastop_5MPa_water_M089.csv"), delimiter=",", usecols=(3,))
    rho_w = params.LIQUIDS["water"][0]
    for name, (gam, p_inf, rho) in {"water": (4.4, 6.0e8, rho_w), "lithium": (3.578, 3.18e9, params.LIQUIDS["lithium"][0])}.items():
        print(f"stiffened gas, {name}: c = sqrt(gamma (p_atm + p_inf)/rho) = {np.sqrt(gam * (1e5 + p_inf) / rho):.0f} m/s "
              f"(mass-spring model: {params.LIQUIDS[name][1]:.0f} m/s)")
    params.LIQUIDS["water, c = 1625 m/s"] = (rho_w, 1625.0)
    t_ref = np.linspace(1e-5, 8e-3, 4000)
    runs = {"CFD": (t_c, p_u_c, p_l_c)}
    for liquid in ("water", "water, c = 1625 m/s"):
        sol = simulate(Case(5e6, M_EXAMPLE, liquid=liquid), t_end=8.1e-3)
        runs[f"mass-spring, {liquid}"] = (sol.t, sol.p_g_upper, sol.p_g_lower)
    log_rms = lambda t, p, p_c: 100 * (10**np.sqrt(np.mean((np.log10(np.interp(t_ref, t, p))
                                                              - np.log10(np.interp(t_ref, t_c, p_c)))**2)) - 1)
    print("case | t_peak [ms] | p_g,max^upper [MPa] | p_g^lower(t_peak) [MPa] | rms relative deviation from CFD, "
          "upper / lower gas [%] (log scale)")
    peak = {}
    for k, (t, p_u, p_l) in runs.items():
        i = np.argmax(np.where(t < 6e-3, p_u, 0))
        peak[k] = (t[i], p_u[i])
        print(f"  {k:30s} | {t[i] * 1e3:.3f} | {p_u[i] / 1e6:.1f} | {p_l[i] / 1e6:.2f} | "
              f"{log_rms(t, p_u, p_u_c):.1f} / {log_rms(t, p_l, p_l_c):.1f}")
    for k in ("mass-spring, water", "mass-spring, water, c = 1625 m/s"):
        print(f"  {k}: peak pressure {100 * (peak[k][1] / peak['CFD'][1] - 1):+.1f} %, "
              f"instant {100 * (peak[k][0] / peak['CFD'][0] - 1):+.2f} % relative to CFD")
    k0, k1 = "mass-spring, water", "mass-spring, water, c = 1625 m/s"
    print(f"  c = 1500 -> 1625 m/s: instant of the peak changes by {100 * (peak[k1][0] / peak[k0][0] - 1):+.2f} %; "
          f"{100 * (peak[k1][1] - peak[k0][1]) / (peak['CFD'][1] - peak[k0][1]):.0f} % of the difference in peak pressure "
          f"to CFD is due to the speed of sound")

    section("Stiffness of the gas volumes and closure of the wave-energy balance")
    for M in (0.0, 0.9):
        r = one(base, p_g0_lower=10e6, M=M)
        print(f"  10 MPa, M = {M}: K*(t_m) = {r['K_star_tm']:.1e}, K* < 1e-2 for {100 * r['K_star_soft_fraction_tm_t2']:.0f} % "
              f"of [t_m, t_2], max lower-gas ratio = {r['K_star_lower_max']:.2e}")
    c = col(base, "closure_e_w")
    print(f"closure e_w, all base cases: median {np.median(c):.1e}, max {c.max():.1e} (of max e_w)")
    print("lower gas in the initial state, where its stiffness gamma p A/L_g^lower is largest: ratio to the inertia of "
          "the piston, m_piston omega^2 (M > 0), and to the stiffness of the liquid column, rho c^2 A/L (M = 0):")
    for label, rows in [("base", base)] + list(sens.items()):
        r_in, r_col = [], []
        for r in rows:
            rho, c = params.LIQUIDS[r["liquid"]]
            k_gas = r["gamma"] * r["p_g0_lower"] * params.A / r["L_g_lower"]
            if r["M"] > 0:
                r_in.append(k_gas / (r["M"] * rho * params.A * r["L"] * (c * mode_X(r["M"]) / r["L"])**2))
            else:
                r_col.append(k_gas / (rho * c**2 * params.A / r["L"]))
        print(f"  {label:8s}: piston inertia {max(r_in):.2e}, liquid column {max(r_col):.2e}")
    for label, rows in [("base", base)] + list(sens.items()):
        k2 = [r["K_star_max_free"] for r in rows if r["p_g0_lower"] >= 2e6]
        k1 = [r["K_star_max_free"] for r in rows if r["p_g0_lower"] < 2e6]
        print(f"  {label:8s}: max K* during the free oscillation [t_1 + 3 T_ac, t_m]: {np.nanmax(k2):.1e} (p >= 2 MPa)"
              + (f", {np.nanmax(k1):.1e} (1 MPa)" if k1 else ""))
    for label, rows in (("base cases", base), ("gas-volume cases", sens.get("gas", []))):
        if not rows:
            continue
        print(f"{label}: K* > 0.1 during {rng(100 * col(rows, 'K_star_stiff_fraction_t1_t2'), '{:.1f}')} % of [t_1, t_2]")
        for p_min in (1e6, 2e6):
            rr = [r for r in rows if r["p_g0_lower"] >= p_min]
            print(f"  max K* during the free oscillation [t_1 + 3 T_ac, t_m], p >= {MPa(p_min)}: "
                  f"{np.nanmax(col(rr, 'K_star_max_free')):.1e}")
    all_rows = base + [r for rows in sens.values() for r in rows]
    print(f"all case sets: K* > 0.1 during {rng(100 * col(all_rows, 'K_star_stiff_fraction_t1_t2'), '{:.1f}')} % of [t_1, t_2]")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        report()
    text = buf.getvalue()
    print(text)
    with open(os.path.join(RESULTS_DIR, "energy_numbers.txt"), "w") as fh:
        fh.write(text)
