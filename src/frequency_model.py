import numpy as np
from scipy.optimize import brentq

# ============================================================
# ANALYTICAL FREQUENCY MODEL
# ============================================================


def fundamental_X(M):
    """Smallest positive root X = 2 pi f L / c of tan X + M X = 0; X = pi for M = 0."""
    if M == 0:
        return np.pi
    return brentq(lambda X: np.tan(X) + M * X, np.pi / 2 + 1e-12, np.pi - 1e-12)


def mode_X(M, k=1):
    """k-th positive root X = 2 pi f L / c of tan X + M X = 0, i.e., of the k-th mode; X = k pi for M = 0."""
    if M == 0:
        return k * np.pi
    return brentq(lambda X: np.tan(X) + M * X, (2 * k - 1) * np.pi / 2 + 1e-12, k * np.pi - 1e-12)


def acoustic_period(M, L, c):
    """Period T_ac of the fundamental mode of the liquid column with mass ratio M."""
    return 2 * np.pi * L / (c * fundamental_X(M))
