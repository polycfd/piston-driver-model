import numpy as np

from src import parameters as params

# ============================================================
# ENERGY ANALYSIS OF THE PISTON-LIQUID SUBSYSTEM
#
# The subsystem consists of the piston (node 0) and the liquid column (nodes 1..n). Its motion is split into the
# bulk motion with the center-of-mass velocity U and the motion relative to U. Energies per unit cross-sectional
# area [J/m^2] are lower case (e_int, e_w, ...), energies of the whole system [J] are upper case (K_b, E_tot).
# Normalized energies (marked * in the output) are A e / E_tot, see EnergyAnalysis.percent.
# ============================================================


def cumulative_trapezoid(y, t):
    """Cumulative time integral of y with the trapezoidal rule, starting at zero."""
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))
    return out


def zero_crossings(y, t, direction):
    """Instants at which y changes sign, from linear interpolation between time steps.
    direction = -1: from positive to negative; +1: from negative to positive."""
    if direction < 0:
        idx = np.where((y[:-1] > 0) & (y[1:] <= 0))[0]
    else:
        idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])


def cycle_times(U, t):
    """t_1, t_2: first two sign changes of U from positive to negative; t_m: sign change from negative to
    positive in between."""
    down = zero_crossings(U, t, -1)
    if len(down) < 2:
        raise ValueError("fewer than two sign changes of U from positive to negative")
    t1, t2 = down[0], down[1]
    up = zero_crossings(U, t, +1)
    tm = up[(up > t1) & (up < t2)][0]
    return t1, tm, t2



def settling_time(y, t, t_start, t_end, tol=0.1):
    """Instant in [t_start, t_end] from which y remains within tol * |y(t_end)| of y(t_end), i.e., the last time
    step at which it deviates by more (t_start if it never does)."""
    y_end = np.interp(t_end, t, y)
    window = (t >= t_start) & (t <= t_end)
    outside = np.where(window & (np.abs(y - y_end) > tol * abs(y_end)))[0]
    return t[outside[-1]] if len(outside) else t_start


class EnergyAnalysis:
    """Energies, boundary work and wave-energy sources of one simulation (src.mass_spring_model.Solution)."""

    def __init__(self, sol, p_ref=None):
        mo, case = sol.model, sol.model.case
        A, g = params.A, params.g
        self.sol, self.t = sol, sol.t
        self.p_ref = case.p_g0_upper if p_ref is None else p_ref
        rho_c2 = mo.rho * mo.c**2
        m, m_tot, L0 = mo.m, mo.m.sum(), mo.L0
        p, p_l, p_u = sol.p, sol.p_g_lower, sol.p_g_upper

        # center-of-mass velocity U = sum_i m_i u_i / sum_i m_i and kinetic energy of the bulk motion
        self.U = sol.U
        u_rel = sol.u - self.U                                  # relative velocities of nodes 0..n
        self.K_b = 0.5 * m_tot * self.U**2                      # [J]
        ke_rel = 0.5 * (m[:, None] * u_rel**2).sum(axis=0) / A  # relative kinetic energy per unit area

        # total energy of the closed system [J]: internal energy of the two gases, kinetic energy, elastic energy of
        # the springs and gravitational potential energy relative to the initial positions
        self.E_tot_t = ((p_l * A * sol.L_g_lower + p_u * A * sol.L_g_upper) / (case.gamma - 1)
                        + 0.5 * (m[:, None] * sol.u**2).sum(axis=0)
                        + 0.5 * mo.k_s * ((np.diff(sol.x, axis=0) - L0)**2).sum(axis=0)
                        + g * (m[:, None] * (sol.x - mo.x0[:, None])).sum(axis=0))
        self.E_tot = self.E_tot_t[0]

        # internal energy, e_int = sum_i m_i (u_i - U)^2 / (2 A) + L0 sum_j (p_j - p_ref)^2 / (2 rho c^2), and its
        # balance, de_int/dt = (p_g^lower - p_ref)(u_0 - U) - (p_g^upper - p_ref)(u_n - U), integrated in time
        self.e_int = ke_rel + L0 * ((p - self.p_ref)**2).sum(axis=0) / (2 * rho_c2)
        self.P_lower = (p_l - self.p_ref) * u_rel[0]            # rate of work of the lower gas
        self.P_upper = (p_u - self.p_ref) * u_rel[-1]           # rate of work on the upper gas
        self.W_lower = cumulative_trapezoid(self.P_lower, self.t)
        self.W_upper = cumulative_trapezoid(self.P_upper, self.t)
        self.e_int_from_work = self.e_int[0] + self.W_lower - self.W_upper

        # quasi-static pressure of a rigid column, q_j = p_g^upper + phi_j (p_g^lower - p_g^upper), wave pressure
        # w = p - q, wave energy e_w (e_int with w in place of p - p_ref), and the quasi-static energy e_qs and the
        # cross term e_cross, with e_int = e_w + e_qs + e_cross
        self.phi = np.cumsum(m[::-1])[::-1][1:] / m_tot          # phi_j = sum_{i=j}^n m_i / sum_{i=0}^n m_i
        q = p_u[None, :] + self.phi[:, None] * (p_l - p_u)[None, :]
        w = p - q
        self.e_w = ke_rel + L0 * (w**2).sum(axis=0) / (2 * rho_c2)
        self.e_qs = L0 * ((q - self.p_ref)**2).sum(axis=0) / (2 * rho_c2)
        self.e_cross = L0 * (w * (q - self.p_ref)).sum(axis=0) / rho_c2
        self.w_sq_column_mean = (w**2).mean(axis=0)             # mean of w^2 over the springs
        self.w_min = w.min(axis=0)

        # wave-energy sources, de_w/dt = Pi_upper + Pi_lower, with the rates of change of the isentropic gas
        # pressures, dp_g/dt = -gamma p_g (dV_g/dt) / V_g
        self.p_dot_upper = case.gamma * p_u * sol.u[-1] / sol.L_g_upper
        self.p_dot_lower = -case.gamma * p_l * sol.u[0] / sol.L_g_lower
        self.Pi_upper = -self.p_dot_upper * L0 * (w * (1 - self.phi)[:, None]).sum(axis=0) / rho_c2
        self.Pi_lower = -self.p_dot_lower * L0 * (w * self.phi[:, None]).sum(axis=0) / rho_c2
        self.S_upper = cumulative_trapezoid(self.Pi_upper, self.t)
        self.S_lower = cumulative_trapezoid(self.Pi_lower, self.t)
        self.e_w_from_sources = self.e_w[0] + self.S_upper + self.S_lower

        # stiffness of the gas volumes relative to that of the liquid column, K* = gamma p_g L / (rho c^2 L_g)
        L = mo.n * L0
        self.K_star = case.gamma * p_u * L / (rho_c2 * sol.L_g_upper)
        self.K_star_lower = case.gamma * p_l * L / (rho_c2 * sol.L_g_lower)

        # gas energies [J]
        self.E_g_upper = p_u * A * sol.L_g_upper / (case.gamma - 1)
        self.E_g_lower = p_l * A * sol.L_g_lower / (case.gamma - 1)

        self.t1, self.tm, self.t2 = cycle_times(self.U, self.t)

    # --- helpers --------------------------------------------------------------------------------------
    def at(self, y, t):
        """Value of the time series y at time t (linear interpolation)."""
        return np.interp(t, self.t, y)

    def percent(self, e):
        """Energy per unit area [J/m^2] as a percentage of E_tot."""
        return 100 * params.A * e / self.E_tot

    def window(self, t_a, t_b):
        """Boolean mask of the time steps with t_a <= t <= t_b."""
        return (self.t >= t_a) & (self.t <= t_b)

    def time_average(self, y, t_a, t_b):
        """Time average of y over [t_a, t_b] (trapezoidal rule, end points interpolated)."""
        sel = self.window(t_a, t_b)
        tt = np.concatenate(([t_a], self.t[sel], [t_b]))
        yy = np.concatenate(([self.at(y, t_a)], y[sel], [self.at(y, t_b)]))
        return np.sum(0.5 * (yy[1:] + yy[:-1]) * np.diff(tt)) / (t_b - t_a)
