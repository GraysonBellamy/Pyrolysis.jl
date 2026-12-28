# Pyrolysis.jl examples

The catalogue of these scripts — what each one models and how to run it — is
the documentation's [Examples page](../docs/src/examples.md).

Run any script from the repository root in the examples environment:

```sh
julia --project=examples examples/06_cone_calorimeter.jl
```

Scripts that write files write them into gitignored locations: the repository
root (`cone_calorimeter_*.png`, `douglas_fir_*`, `ptw_*`), `output/`, and the
`results/` and `*_results/` directories beside the scripts.

## Smoke runs

Every simulation script and the optimizer script take the environment variable
`PYROLYSIS_SMOKE=1`: a short run that checks the script works. It shortens the
time horizon to 10–20 s with a handful of output times, and where a script
loops over many cases it runs a subset. Without the variable a script runs in
full. A smoke run writes the same files as the full run, so it replaces the
outputs of an earlier full run of the same script (the figures of the two
`plot_*` scripts excepted, which take a `_smoke` suffix).

```sh
PYROLYSIS_SMOKE=1 julia --project=examples examples/06_cone_calorimeter.jl
```

## Simulation scripts

- **`06_cone_calorimeter.jl`** — PMMA, 5.8 mm, in the cone calorimeter at
  25 kW/m² on a moving (ALE) mesh with cell deactivation; plots MLR,
  temperatures, mass and thickness. Fixtures: none. It overlays ThermaKin
  outputs from `docs/thermakin_output/` when that directory exists (it is not in
  the repository, so the overlay is skipped). Smoke: 20 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/06_cone_calorimeter.jl`
- **`07_douglas_fir_cone.jl`** — Douglas fir, 12 mm, at 75 kW/m²: five-step
  pyrolysis; the moisture and its vapour exchange two ways toward sorption
  equilibrium on the CAST spruce isotherm (`PhaseChange`), the vapour starting in
  equilibrium with the water and the ambient air at the humidity in equilibrium with
  it; lumped wall and Darcy gas transport with background pore air, surface
  absorption, ALE mesh; reports the water evaporated and condensed
  (`extras.evaporation_rate`, `condensation_rate`) and writes figures and the
  `douglas_fir_results_<q>kWm2_fit.csv` / `douglas_fir_spatial_<q>kWm2_fit.csv`
  tables to the working directory (`mlr_gen_water` is the net water-vapour
  production, `phase_change_rate_front` the net exchange at the drying front). Fixtures: none. Smoke: 20 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/07_douglas_fir_cone.jl`
- **`08_gas_transport.jl`** — a charring wood-like slab at 75 kW/m² with
  pressure-driven (Darcy) and diffusive gas transport; prints MLR, surface
  temperature and the mass budget. Fixtures: none. Smoke: 20 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/08_gas_transport.jl`
- **`08_pressure_treated_wood_cone.jl`** — pressure-treated wood, 12 mm, at
  50 kW/m² with lumped wall and Darcy gas transport, transcribed from ThermaKin's
  `PTW.cmp` with its one-way water step; writes figures and
  `ptw_results_50kWm2.csv` / `ptw_spatial_50kWm2.csv` to the working directory.
  Fixtures: none. Smoke: 20 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/08_pressure_treated_wood_cone.jl`
- **`convergence_douglas_fir.jl`** — grid convergence of the Douglas fir cone
  case, with the phase change of its moisture, at 50 kW/m² on 480, 240, 120, 60,
  30 and 15 cells (finest is the reference); writes
  tables and figures to `examples/convergence_results/`. Runs in parallel under
  `julia -p N`. Fixtures: none. Smoke: the two coarsest grids over 10 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/convergence_douglas_fir.jl`
- **`macfp/macfp_gasification.jl`** — the MaCFP-4 idealized white-pine
  gasification targets: 10, 30 and 60 kW/m² on 6 and 18 mm samples, with the
  calibrated white-pine model of `inverse_analysis/wp_forward.jl`; writes CSVs
  and figures to `examples/macfp/results/macfp_<timestamp>/`. Runs the cases on
  threads under `julia -t N`. Fixtures: none. Smoke: every case over 10 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/macfp/macfp_gasification.jl`
- **`inverse_analysis/validate_thickness.jl`** — the calibrated white-pine
  model with variable cross section at 30, 50 and 70 kW/m²: final thickness,
  area and mass ratios against the CAPA measurements. Fixtures: the UMD CAPA
  and MaCFP data in `examples/inverse_analysis/data/` (committed). Smoke: every
  scenario over 20 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/inverse_analysis/validate_thickness.jl`
- **`inverse_analysis/plot_stage2_theta.jl`** — forward-solves the fit and
  validation scenarios at a given Stage-2 conductivity vector and plots them
  against the experiments (`results/fit_plots_stage2_manual.png`). Fixtures:
  `examples/inverse_analysis/data/` (committed). Smoke: every scenario over 20 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/inverse_analysis/plot_stage2_theta.jl`
- **`inverse_analysis/plot_diagnostics.jl`** — forward-solves each flux at a
  given Stage-2 conductivity vector and plots back and front temperature, mass,
  MLR and thickness against the experiments
  (`results/diagnostics_stage2_manual.png`). Fixtures:
  `examples/inverse_analysis/data/` (committed). Smoke: every scenario over 20 s.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/inverse_analysis/plot_diagnostics.jl`

The Douglas fir deck of `convergence_douglas_fir.jl` lives in
`douglas_fir_deck.jl`, which loads with Pyrolysis alone and defines no run of
its own: `douglas_fir_material(; grain)`, the fourteen-component wood with the
phase change of its moisture; `douglas_fir_line(n_cells)`, the 12 mm line at
50 kW/m²; `douglas_fir_section(nx, ny; sides, grain, fixed)`, the same deck on a
planar section 5 cm wide and 12 mm deep, its sides open to the ambient
air (convective and re-radiating, exchanging gas through the analogy film) or
sealed, the wood isotropic or with its grain along the section
(`grain_along(1; radial = 2)`; along the grain the six solids' gas transfer
coefficient is ten times and their permeability a thousand times what they
carry across it), its mesh fixed or, with `fixed = false`, built to move with
the solid, its bottom pinned and its columns the lines of nodes through its
depth; and `DOUGLAS_FIR_SOLVE`, the solve keywords beside `use_ale`.
The test suite builds its Douglas fir section from it.

```julia
include("examples/douglas_fir_deck.jl")
solution = solve(douglas_fir_section(20, 10; grain = true); DOUGLAS_FIR_SOLVE..., use_ale = false)
```

The moving section names no closure and so takes the column closure; the call
gives it the pressure tolerance of 10 Pa that the runs of `scripts/timing`
give the section:

```julia
problem = douglas_fir_section(20, 10; grain = true, fixed = false)
solution = solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = true, pressure_tolerance = 10.0)
```

## Optimizer script

- **`inverse_analysis/inverse_white_pine.jl`** — recovers white-pine component
  conductivities by fitting CAPA back-surface temperatures at several cone heat
  fluxes, with an optional HFM/LFA conductivity prior and Hessian or bootstrap
  covariance (`--stage`, `--fit`, `--val`, `--prior-weight`, `--bootstrap`; see
  the script's docstring); writes `trace.csv`, `best.json` and figures to
  `examples/inverse_analysis/results/run_<timestamp>_s<stage>_pw<weight>/`.
  Runs the scenarios on threads under `julia -t N`. Fixtures: the FSRI, UMD and
  MaCFP CAPA and gasification series, `hfm_dry_summary.csv` and
  `lfa_summary.csv` in `examples/inverse_analysis/data/` (committed). Smoke: one
  objective evaluation at the initial θ, the fit scenarios over 20 s, then exit.
  `PYROLYSIS_SMOKE=1 julia --project=examples examples/inverse_analysis/inverse_white_pine.jl`

The white-pine model lives in three included files: `wp_properties.jl`
(properties, kinetics and constants), `wp_forward.jl` (the forward model) and
`wp_objective.jl` (data loading and the loss). The Python helpers
`derive_cone_view_factor.py`, `derive_shrinkage.py` and
`derive_surface_emissivity.py` derive constants of `wp_properties.jl` from the
data in `examples/inverse_analysis/data/`.

## Analysis scripts

Analysis scripts read result files and have no smoke mode.

- **`ptw_comparison.jl`** — pressure-treated wood at 50 kW/m²: Pyrolysis.jl
  against ThermaKin; writes figures to `output/`. Fixtures:
  `examples/thermakin/PTW_Cone_output.txt` (committed) and `ptw_results_50kWm2.csv` in the
  repository root, generated by `08_pressure_treated_wood_cone.jl`.

## Excluded scripts

- `ptw_comparison.jl` needs `ptw_results_50kWm2.csv`, which is not in the
  repository; a full run of `08_pressure_treated_wood_cone.jl` writes it.
