# Piston Driver Mass-Spring Model

## Overview

This repository contains a mass-spring (MS) model of pressure oscillations in a confined liquid column subjected to impulsive gas loading. The model represents the liquid column as coupled mass-spring elements and is compared with selected CFD results produced with the [ECOGEN](https://github.com/code-mphi/ECOGEN) solver.

## Capabilities

- Simulate the response of water and lithium columns for given driving pressures, piston mass ratios, gas-volume lengths, ratios of specific heats and initial pressures of the upper gas.
- Compare mass-spring frequencies with an analytical frequency model.
- Analyze the energy of the piston-liquid subsystem in the frame of reference moving with its center of mass: internal energy and its balance with the work of the gas volumes, and the energy of the standing wave (wave energy) and its sources.
- Compare predicted upper and lower gas pressures with the included ECOGEN CFD traces.
- Regenerate the figures and the numbers of the analysis.

## Requirements and installation

Run the commands below from the repository root. This repository is not packaged for installation; use a Python environment with the direct dependencies installed:

```bash
python -m pip install numpy scipy matplotlib
```

## Quick start

Generate the analytical-frequency comparison figure:

```bash
python -m scripts.figures.frequency_model_validation
```

The result is written to `figures/frequency_model_validation.pdf`.

## Generating the figures and numbers

The figures of the wave energy and its sensitivity and the numbers of the energy analysis use the results of the parameter study. Run it first:

```bash
python -m scripts.run_parametric_study base gas lithium gamma p_upper
```

Each case is simulated over one cycle of the bulk motion. The scalar results are written to `results/<set>.jsonl`, one line per case; cases already present are skipped, so an interrupted run can be resumed. The study uses at most four worker processes (`--workers`). The set `base` (water, eight driving pressures, 21 mass ratios) is required for the figures; the other sets are the sensitivity studies.

Then generate the complete figure set:

```bash
python -m scripts.make_figures
```

and the numbers of the analysis:

```bash
python -m scripts.energy_numbers
```

Generated figures are written to `figures/`, the numbers to `results/energy_numbers.txt`. Individual figures can be generated as modules, for example:

```bash
python -m scripts.figures.cfd_comparison
```

## Model inputs and outputs

The geometry, material properties, initial pressures, driving pressures, mass ratios and solver settings are defined in `src/parameters.py`.

- `src/mass_spring_model.py`: one configuration (`Case`), its initial state and equations of motion (`Model`), and the time integration (`simulate`), which by default stops after one cycle of the bulk motion.
- `src/energy_balance.py`: energy analysis of one simulation (`EnergyAnalysis`), including the instants `t1`, `tm` and `t2` at which the center-of-mass velocity changes sign.
- `src/frequency_model.py`: analytical frequency model and period of the fundamental mode.
- `scripts/run_parametric_study.py`: parameter study and scalar results per case.
- `scripts/energy_numbers.py`: numbers of the analysis (convergence, frequencies, energy balances, sensitivity, minimum pressures and comparison with CFD).
- `scripts/figures/`: one script per figure, named after its content.

The included validation datasets are inputs to `scripts/figures/cfd_comparison.py`. Details of their contents and use are in [data/README.md](data/README.md).

## CFD validation data

`data/cfd/` contains upper- and lower-gas pressure traces for the water validation case at a 5 MPa driving pressure and mass ratio `M = 0.89`. They are used to compare the mass-spring results with ECOGEN CFD results. See [data/README.md](data/README.md) for filenames, columns, units, and workflow usage.

## Repository structure

```text
.
├── src/                  # Core model, analysis, and plotting modules
├── scripts/              # Parameter study, numbers of the energy analysis, and figure workflows
│   └── figures/          # One script per figure
├── data/
│   └── cfd/              # ECOGEN validation traces
├── results/              # Generated results of the parameter study
├── figures/              # Generated figure outputs
├── README.md
└── LICENSE
```

## Authors

- Tiphaine Bloch
- [Fabian Denner](https://www.polymtl.ca/expertises/en/denner-fabian)

## License

The code in this repository is released under the [MIT License](LICENSE).
