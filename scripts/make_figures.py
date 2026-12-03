import runpy

# ============================================================
# GENERATION OF ALL FIGURES
# ============================================================

figure_modules = [
    "scripts.figures.spatiotemporal_pressure_map",
    "scripts.figures.pressure_histories",
    "scripts.figures.mode_shape",
    "scripts.figures.frequency_model_validation",
    "scripts.figures.energy_balance_verification",
    "scripts.figures.energy_time_history",
    "scripts.figures.wave_energy_vs_mass_ratio",
    "scripts.figures.sensitivity",
    "scripts.figures.minimum_pressure_fields",
    "scripts.figures.cfd_comparison",
]

if __name__ == "__main__":
    for module_name in figure_modules:
        print(f"--- Generating {module_name} ---")
        runpy.run_module(module_name, run_name="__main__")
    print("All figures generated in figures/")