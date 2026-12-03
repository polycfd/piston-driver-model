from math import pi

# ============================================================
# SYSTEM PARAMETERS (notation of the manuscript)
# ============================================================

# Physical constants
g = 9.81                    # [m/s^2] gravitational acceleration
gamma = 1.4                 # [-] ratio of specific heats of both gas volumes

# Liquids: density [kg/m^3] and speed of sound [m/s]
LIQUIDS = {
    "water":   (1000.0, 1500.0),
    "lithium": (531.0, 4544.0),
}

# Piston (aluminium)
rho_piston = 2698.0         # [kg/m^3]

# Geometry
L = 0.15                    # [m] length of the liquid column
dx_target = 0.0015          # [m] target unstressed length of one spring, gives n = 100 for L = 0.15 m
d_tube = 0.0381             # [m] tube diameter
A = pi * (d_tube / 2)**2    # [m^2] tube cross-sectional area
L_g_upper = 0.1             # [m] initial length of the upper gas volume
L_g_lower = 0.2             # [m] initial length of the lower gas volume

# Initial pressures
p_g0_upper = 1e5            # [Pa] initial pressure of the upper gas (also the reference pressure p_ref)

# Parameter study
DRIVING_PRESSURES = [1e6, 2e6, 3e6, 4e6, 5e6, 6e6, 7.5e6, 10e6]                      # p_g0_lower [Pa]
MASS_RATIOS = [round(0.1 * i, 1) for i in range(21)]                                # M = 0, 0.1, ..., 2.0

# Time integration (RK45 of scipy.integrate)
RTOL = 1e-6
ATOL = 1e-6
MAX_STEP = 1e-6             # [s]
