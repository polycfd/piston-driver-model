import numpy as np

from src.energy_balance import cycle_times
from src.frequency_model import mode_X

# ============================================================
# FREQUENCY AND SPATIAL STRUCTURE OF THE OSCILLATION
# Hann-windowed discrete Fourier transform of the liquid pressure over the free oscillation after the first
# rebound, t_1 + 3 T_ac <= t <= t_m, evaluated at single frequencies. The frequency of a mode is the maximum of the
# transform on a grid with a spacing of 0.5 Hz. Projecting the pressure of every spring onto this frequency gives
# the complex amplitude, i.e., the amplitude and the phase, of the mode along the column.
# ============================================================


def analytical_frequencies(sol):
    """Roots X_1, X_2 of tan X + M X = 0 and the corresponding frequencies f_1, f_2 [Hz]."""
    mo = sol.model
    M, L, c = mo.case.M, mo.case.L, mo.c
    X1, X2 = mode_X(M, 1), mode_X(M, 2)
    return X1, X2, c * X1 / (2 * np.pi * L), c * X2 / (2 * np.pi * L)


def free_oscillation(sol, offset_periods=3.0, dt=1e-6):
    """Liquid pressure of all springs on a uniform time grid over t_1 + offset_periods T_ac <= t < t_m, with its
    mean over this window removed."""
    _, _, f1_an, _ = analytical_frequencies(sol)
    t1, tm, _ = cycle_times(sol.U, sol.t)
    t = np.arange(t1 + offset_periods / f1_an, tm, dt)
    p = np.array([np.interp(t, sol.t, pj) for pj in sol.p])
    return t, p - p.mean(axis=1, keepdims=True)


def windowed_dft(t, y, f, chunk=200):
    """Hann-windowed discrete Fourier transform of y (time along the last axis) at the frequencies f."""
    yw = y * np.hanning(len(t))
    f = np.atleast_1d(f)
    return np.concatenate([yw @ np.exp(-2j * np.pi * np.outer(t, f[k:k + chunk])) for k in range(0, len(f), chunk)],
                          axis=-1)


def dominant_frequency(t, y, f_min, f_max, df=0.5, n_coarse=2000):
    """Frequency of the maximum of |windowed_dft(t, y)| on the grid f_min + k df in [f_min, f_max). The maximum is
    located on a coarse subset of this grid first and then refined on the full grid around it."""
    grid = np.arange(f_min, f_max, df)
    step = max(1, len(grid) // n_coarse)
    k = np.argmax(np.abs(windowed_dft(t, y, grid[::step]))) * step
    fine = grid[max(0, k - 2 * step):k + 2 * step + 1]
    return fine[np.argmax(np.abs(windowed_dft(t, y, fine)))]


def fundamental_frequency(sol, offset_periods=3.0, xi_frequency=0.25):
    """Simulated frequency of the fundamental mode from the pressure at xi/L = xi_frequency, searched within
    +-30 % of the analytical value; returns (simulated, analytical) [Hz]."""
    _, _, f1_an, _ = analytical_frequencies(sol)
    t, p = free_oscillation(sol, offset_periods)
    j = int(round(xi_frequency * sol.model.n))
    return dominant_frequency(t, p[j], 0.7 * f1_an, 1.3 * f1_an), f1_an


def fundamental_mode(sol, offset_periods=3.0, xi_frequency=0.25):
    """Fundamental and second mode of the free oscillation after the first rebound. The frequency of the second mode
    is the maximum of the transform of the pressure at the piston within +-20 % of its analytical value."""
    n = sol.model.n
    X1, X2, f1_an, f2_an = analytical_frequencies(sol)
    t, p = free_oscillation(sol, offset_periods)
    xi = (np.arange(1, n + 1) - 0.5) / n                       # centres of springs j = 1..n, xi/L
    f1 = dominant_frequency(t, p[int(round(xi_frequency * n))], 0.7 * f1_an, 1.3 * f1_an)
    f2 = dominant_frequency(t, p[0], 0.8 * f2_an, 1.2 * f2_an)
    A1, A2 = windowed_dft(t, p, f1)[:, 0], windowed_dft(t, p, f2)[:, 0]
    amp = np.abs(A1) / np.abs(A1).max()
    shape = np.abs(np.sin(X1 * (1 - xi)))
    shape /= shape.max()
    phase = np.angle(A1 * np.exp(-1j * np.angle(A1[np.argmax(np.abs(A1))])), deg=True)
    return dict(xi=xi, amplitude=amp, shape=shape, phase=phase, X1=X1, X2=X2,
                f1=f1, f1_an=f1_an, f2=f2, f2_an=f2_an, window=(t[0], t[-1]), window_periods=(t[-1] - t[0]) * f1_an,
                rms_deviation=np.sqrt(np.mean((amp - shape)**2)),
                antinode=xi[np.argmax(amp)], antinode_an=max(0.0, 1 - np.pi / (2 * X1)),
                second_to_first_at_piston=np.abs(A2[0]) / np.abs(A1[0]))
