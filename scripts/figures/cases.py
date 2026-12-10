from functools import lru_cache

from src import parameters as params
from src.energy_balance import EnergyAnalysis, cycle_times
from src.modal_analysis import fundamental_frequency
from src.mass_spring_model import Case, simulate

# ============================================================
# SIMULATIONS SHARED BY SEVERAL FIGURES (cached within one Python process)
# ============================================================

# Example case, water, p_g0_lower = 5 MPa, M = 0.90: pressure map, pressure histories, mode shape and CFD comparison
P_EXAMPLE, M_EXAMPLE, T_END_EXAMPLE = 5e6, 0.9, 0.012


@lru_cache(maxsize=None)
def solution(p_g0_lower, M, t_end=None, max_step=params.MAX_STEP):
    """Simulation of water with the default geometry; t_end=None stops after one cycle of the bulk motion."""
    return simulate(Case(p_g0_lower, M), t_end=t_end, max_step=max_step)


@lru_cache(maxsize=None)
def analysis(p_g0_lower, M):
    """Energy analysis over one cycle of the bulk motion."""
    return EnergyAnalysis(solution(p_g0_lower, M))


def example_solution():
    return solution(P_EXAMPLE, M_EXAMPLE, T_END_EXAMPLE)


def minimum_pressure_profile(args):
    """Minimum liquid pressure of each spring after the first rebound, t_1 <= t <= t_m [Pa]
    (water, default geometry). Defined here, in an importable module, so that it can run in worker processes."""
    p_g0_lower, M = args
    sol = simulate(Case(p_g0_lower, M))
    t1, tm, _ = cycle_times(sol.U, sol.t)
    window = (sol.t >= t1) & (sol.t <= tm)
    return sol.p[:, window].min(axis=1)


def fundamental_frequency_case(args):
    """Simulated and analytical frequency of the fundamental mode [Hz] for (liquid, L, M, p_g0_lower, n).
    Defined here, in an importable module, so that it can run in worker processes."""
    liquid, L, M, p_g0_lower, n = args
    return fundamental_frequency(simulate(Case(p_g0_lower, M, liquid=liquid, L=L, n=n)))
