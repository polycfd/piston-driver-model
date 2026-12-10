from dataclasses import dataclass
from functools import cached_property
from typing import Optional

import numpy as np
from scipy.integrate import RK45

from src import parameters as params

# ============================================================
# MASS-SPRING MODEL OF THE PISTON-LIQUID COLUMN
#
# Node 0 is the piston (for M = 0, the lowest liquid element) and nodes 1..n are the liquid elements.
# Spring j = 1..n connects nodes j-1 and j and carries the absolute pressure p_j = k_s (L0 - l_j) / A.
# Both gas volumes are isentropic. At t = 0, the springs are pre-loaded to the hydrostatic equilibrium
# under the initial pressure of the upper gas and the lower-gas pressure is stepped to p_g0_lower.
# ============================================================


@dataclass(frozen=True)
class Case:
    """One configuration of the piston driver."""
    p_g0_lower: float                       # [Pa] driving pressure (initial pressure of the lower gas)
    M: float                                # [-] mass ratio m_piston / (rho A L)
    liquid: str = "water"
    L: float = params.L                     # [m] length of the liquid column
    L_g_upper: float = params.L_g_upper     # [m] initial length of the upper gas volume
    L_g_lower: float = params.L_g_lower     # [m] initial length of the lower gas volume
    gamma: float = params.gamma
    p_g0_upper: float = params.p_g0_upper   # [Pa] initial pressure of the upper gas
    n: Optional[int] = None                 # number of springs; default: L / dx_target


class Model:
    """Derived quantities, initial state and equations of motion of one case."""

    def __init__(self, case: Case):
        self.case = case
        A, g = params.A, params.g
        self.rho, self.c = params.LIQUIDS[case.liquid]
        self.n = n = case.n if case.n is not None else max(1, int(round(case.L / params.dx_target)))
        self.L0 = case.L / n                                    # unstressed spring length
        self.m_liquid = case.L * A * self.rho                   # nominal liquid mass, defines M
        self.m_e = self.m_liquid / n                            # mass of one liquid element
        self.k_s = self.m_e * self.c**2 / self.L0**2            # spring stiffness, rho c^2 = k_s L0 / A
        self.m_piston = case.M * self.m_liquid
        self.L_piston = self.m_piston / (A * params.rho_piston) # piston thickness
        self.H = case.L + self.L_piston + case.L_g_upper + case.L_g_lower   # tube length
        # node masses: node 0 is the piston, or for M = 0 the lowest liquid element
        self.m = np.full(n + 1, self.m_e)
        if case.M > 0:
            self.m[0] = self.m_piston
        self.m0 = self.m[0]
        # hydrostatic pre-load: spring j carries p_g0_upper plus the weight per unit area of nodes j..n
        n_above = np.arange(n, 0, -1)
        self.p0 = case.p_g0_upper + n_above * self.m_e * g / A  # initial spring pressures, j = 1..n
        ell0 = self.L0 - A * self.p0 / self.k_s
        x_bottom = case.L_g_lower + self.L_piston               # node 0 (upper face of the piston)
        self.x0 = np.concatenate(([x_bottom], x_bottom + np.cumsum(ell0)))
        self.V_g0_lower = A * (self.x0[0] - self.L_piston)
        self.V_g0_upper = A * (self.H - self.x0[n])

    # --- state-dependent quantities (x may be a 1-D state or a 2-D time history) -----------------------
    def p_g_lower(self, x):
        return self.case.p_g0_lower * (self.V_g0_lower / (params.A * (x[0] - self.L_piston)))**self.case.gamma

    def p_g_upper(self, x):
        return self.case.p_g0_upper * (self.V_g0_upper / (params.A * (self.H - x[self.n])))**self.case.gamma

    def spring_pressure(self, x):
        """Absolute pressure of springs j = 1..n, p_j = k_s (L0 - l_j) / A."""
        return self.k_s * (self.L0 - np.diff(x, axis=0)) / params.A

    def rhs(self, t, y):
        n, k_s, L0, A, g = self.n, self.k_s, self.L0, params.A, params.g
        x, u = y[:n + 1], y[n + 1:]
        T = k_s * (np.diff(x) - L0)                             # spring tension = -A p_j
        p_l, p_u = self.p_g_lower(x), self.p_g_upper(x)
        a = np.empty(n + 1)
        a[0] = (p_l * A + T[0] - self.m0 * g) / self.m0
        a[1:n] = (-T[:-1] + T[1:] - self.m_e * g) / self.m_e
        a[n] = (-p_u * A - T[-1] - self.m_e * g) / self.m_e
        return np.concatenate((u, a))


class Solution:
    """Time history of one simulation. Arrays have shape (n + 1, number of time steps) for nodes
    and (n, number of time steps) for springs."""

    def __init__(self, model: Model, t, x, u):
        self.model, self.t, self.x, self.u = model, t, x, u

    @cached_property
    def p_g_lower(self):
        return self.model.p_g_lower(self.x)

    @cached_property
    def p_g_upper(self):
        return self.model.p_g_upper(self.x)

    @cached_property
    def p(self):
        """Absolute liquid pressure in springs j = 1..n."""
        return self.model.spring_pressure(self.x)

    @cached_property
    def L_g_lower(self):
        return self.x[0] - self.model.L_piston

    @cached_property
    def L_g_upper(self):
        return self.model.H - self.x[self.model.n]

    @cached_property
    def U(self):
        """Velocity of the center of mass of the piston-liquid subsystem."""
        m = self.model.m
        return m @ self.u / m.sum()

    @cached_property
    def a_piston(self):
        """Acceleration of node 0."""
        mo = self.model
        return (params.A * (self.p_g_lower - self.p[0]) - mo.m0 * params.g) / mo.m0


def simulate(case: Case, t_end=None, max_step=params.MAX_STEP, rtol=params.RTOL, atol=params.ATOL, t_max=1.0):
    """Integrate the mass-spring model with RK45 and return every accepted step.

    With t_end=None, the integration stops at the first step after t_2, the second instant at which the
    center-of-mass velocity U changes sign from positive to negative (one cycle of the bulk motion).
    The steps are those of scipy.integrate.solve_ivp(method='RK45') with the same tolerances.
    """
    model = Model(case)
    n = model.n
    y0 = np.concatenate((model.x0, np.zeros(n + 1)))
    solver = RK45(model.rhs, 0.0, y0, t_end if t_end is not None else t_max,
                  max_step=max_step, rtol=rtol, atol=atol)
    m, m_tot = model.m, model.m.sum()
    ts, ys = [0.0], [y0]
    U_prev, n_down = 0.0, 0
    while solver.status == "running":
        message = solver.step()
        if solver.status == "failed":
            raise RuntimeError(f"RK45 failed for {case}: {message}")
        ts.append(solver.t)
        ys.append(solver.y.copy())
        if t_end is None:
            U = m @ solver.y[n + 1:] / m_tot
            if U_prev > 0.0 >= U:
                n_down += 1
                if n_down == 2:
                    break
            U_prev = U
    if t_end is None and n_down < 2:
        raise RuntimeError(f"t_2 not reached before t_max = {t_max} s for {case}")
    Y = np.array(ys).T
    return Solution(model, np.array(ts), Y[:n + 1], Y[n + 1:])
