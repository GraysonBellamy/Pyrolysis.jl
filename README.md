# Pyrolysis.jl

[![Documentation](https://img.shields.io/badge/docs-pyrolysis.graysonbellamy.dev-blue)](https://pyrolysis.graysonbellamy.dev)

A Julia package for simulating thermal decomposition (pyrolysis) of
materials under high heat flux. Uses a finite-volume discretisation on a mesh
that moves with the solid (Arbitrary Lagrangian–Eulerian), with cell
deactivation at burnout, Arrhenius kinetics, radiative transfer through the solid,
and conservative lumped or dusty-gas transport.

## Features

- Multi-component materials with temperature-dependent properties
- Single-step and multi-step Arrhenius decomposition kinetics
- Moisture that evaporates, condenses and is resorbed toward sorption equilibrium
  with its vapour, on measured wood isotherms
- Gas generation, pore pressure and conservative lumped or dusty-gas transport
- Radiative transfer through the solid, absorbed and emitted in depth (or absorption at the surface)
- Material volume changes — shrinkage, swelling, intumescence
- Mesh motion with the solid, surface regression and internal interface
  tracking; component masses as the states, so mass is conserved exactly
- Surface burnout by cell deactivation in located events, with an
  equidistribution mesh correction that lets a layer vanish in one event
- Colored sparse automatic-differentiation Jacobian on a pattern built from
  the mesh connectivity, a stiff Rosenbrock integrator by default, and a
  conservation recorder and audit
- Planar and axisymmetric (r–z) two-dimensional conduction and reactions, on a
  fixed mesh or a moving one (along the columns the mesh declares, under the
  column closure; between slip walls, under the potential closure; or under a
  prescribed mesh velocity), with symmetry planes and slip walls at any angle,
  polar cross-sections (annuli and sectors), and snapshots, probes, profiles
  and contours
- Gas transport on meshes of two and three dimensions: the lumped or
  dusty-gas law of the line through every face, each cell's coefficients taken
  along the face's normal, gas exchange through any boundary tag, and a mesh
  refused where its faces carry the gas more than 1° off the line between their
  cell centres; on a fixed mesh, and on a mesh of two dimensions that moves
  with the solid under the column closure, where a solve ends once the
  two-point flux leaves out too much of a face's conductance or the rows of
  the mesh zigzag too steeply from one column to the next
- Conduction and gas transport along a material's axes on meshes of two
  and three dimensions: one conductivity, permeability and gas transfer
  coefficient per axis (`PerAxis`), mixed axis by axis, in a frame the problem
  gives, uniform, a function of position or growth rings about a pith
  (`grain_along`, `rings_about`); the frame stays as given on a fixed mesh and
  is convected with the solid on a mesh of two dimensions under the column
  closure
- Package extensions for Plots recipes and for VTK files read by ParaView

## Quick start

```julia
using Pyrolysis

pmma = Material(
    name = :porous_polymer,
    gas_transport = LumpedTransfer(endpoint=LumpedEndpoint(
        λ=1e-6, κ=0., max_skeletal_occupancy=.001)),
    components = (
        SolidComponent(:virgin, ρ = 1190, φ = .3, c = 1420, k = 0.21, ε = 0.86, λ = 1e-6),
        GaseousComponent(:MMA, M = 0.100, c = 1500, k = 0.02),
    ),
    reactions = (
        Reaction(:decomposition, :virgin => :MMA;
                 A = 8.5e12, E = 188e3, h = 870e3),
    ),
)

mesh = uniform_mesh(0.01, 100)
bcs  = BoundaryConditionSet(
    thermal = (top = HeatFluxBC(50e3), bottom = AdiabaticBC()),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)

problem = PyrolysisProblem(
    mesh = mesh, material = pmma, bc_set = bcs,
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1190.0, z -> 0.0],
    tspan = (0.0, 100.0),
)

# A mesh that moves with the solid; the cells the surface burns away deactivate
sol = solve(problem; use_ale = true, deactivation = true)

# Plot recipes (load `Plots` first)
using Plots
plot(sol)                     # surface temperature trace
plot(sol; kind = :heatmap)    # T(z, t) heatmap
plot(sol; kind = :mlr)        # mass-loss rate
```

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/GraysonBellamy/Pyrolysis.jl")
```

`Pyrolysis` requires Julia 1.10+.

## Public API

The top-level surface exports the problem-building and solver names.
Everything else is reachable as `Pyrolysis.<Submodule>.X` or via the
`Pyrolysis.Internal` umbrella module (`using Pyrolysis.Internal`) for
advanced users. Highlights:

| Group | Names |
|-------|-------|
| Materials | `Material`, `SolidComponent`, `GaseousComponent`, `LiquidComponent`, `Reaction`, `MaterialMixing`, `MixingSpec`, `PARALLEL`, `SERIES`, `WEIGHTED`, `BRUGGEMAN` |
| Properties | `ConstantProperty`, `LinearProperty`, `PolynomialProperty`, `ArrheniusProperty`, `TableProperty`, `CallableProperty`, `SutherlandProperty`, `StateDependentProperty`, `PerAxis`, `along_axis` |
| Boundary conditions | `HeatFluxBC`, `ConvectiveBC`, `RadiativeBC`, `RadiativeFluxBC`, `CombinedThermalBC`, `DirichletThermalBC`, `AdiabaticBC`, `ImpermeableBC`, `MassFluxBC`, `GasReservoir`, `AmbientGasBC`, `MassTransferFilm`, `NeumannPressureBC`, `ConvectivePressureBC`, `BoundaryConditionSet` |
| Phase changes | `PhaseChange`, `CASTIsotherm`, `CAST_SPRUCE`, `CAST_BEECH`, `FreeLiquid`, `ActivityFunction`, `WATER_SATURATION`, `equilibrium_vapour_pressure`, `equilibrium_vapour_concentration` |
| Gas model | `LumpedTransfer`, `DustyGas`, `LumpedEndpoint`, `DustyEndpoint` |
| Radiation | `RadiationModel`, `SURFACE_ABSORPTION`, `RADIATIVE_TRANSFER`, `Diffuse`, `Collimated`, `Cone` |
| Mesh | `uniform_mesh`, `stretched_mesh`, `line_mesh`, `box_mesh`, `cell_mesh`, `annulus_mesh`, `sector_mesh`, `Planar`, `Cylindrical`, `Spherical` |
| Problem & solve | `PyrolysisProblem`, `grain_along`, `rings_about`, `validate_problem`, `solve`, `setup`, `integrate`, `PreparedProblem`, `parameter_sweep` |
| Solver configuration | `default_policy`, `rodas5p_policy`, `fbdf_policy`, `kencarp4_policy`, `StructuredKLU`, `StructuredUMFPACK`, `SplitUMFPACK`, `EquidistributionCorrection`, `ActivationTime`, `NoCorrection`, `PrescribedCorrection` |
| Solution | `PyrolysisSolution`, `get_gas_composition`, `get_boundary_exchange`, `get_profile`, `succeeded`, `completed`, `interior_events`, `ConservationRecorder`, `conservation_audit` |
| Fields in two or three dimensions | `SnapshotStore`, `snapshot`, `snapshot_times`, `open_snapshots`, `probe`, `line_profile`, `boundary_distribution`, `contour`, `write_vtk` |

## Package extensions

Loaded automatically when the corresponding optional dependency is
present in the user's environment:

| Extension | Trigger | Provides |
|-----------|---------|----------|
| `PyrolysisPlotsExt` | `using RecipesBase` (or `Plots`) | Plot recipes for `PyrolysisSolution` |
| `PyrolysisVTKExt` | `using WriteVTK` | `write_vtk`: VTK files of a solution on a mesh of two or three dimensions, for ParaView |

## Parameter sweeps

```julia
using Distributed
addprocs(4)
@everywhere using Pyrolysis

grid = [(A = a, E = e) for a in (1e12, 1e13, 1e14), e in (1.5e5, 2.0e5)]

@everywhere function modify(prob, p)
    m = prob.material
    material = Material(
        name = m.name,
        components = m.components,
        reactions = (Reaction(:decomp, :virgin => :MMA; A = p.A, E = p.E, h = 870e3),),
        mixing = m.mixing,
        gas_transport = m.gas_transport,
    )
    # A solve never changes the problem, so the points share its mesh.
    return PyrolysisProblem(
        mesh = prob.mesh,
        material = material,
        bc_set = prob.bc_set,
        T_initial = prob.T_initial,
        ξ_initial = prob.ξ_initial,
        tspan = prob.tspan,
        output_times = prob.output_times,
    )
end

@everywhere extract(sol) = (peak_T = maximum(sol.surface_T),
                            final_thickness = sol.extras.thickness_history[end])

results = parameter_sweep(problem, grid; modify, extract, use_ale = true)
```

## Examples

End-to-end studies under [`examples/`](examples/) cover:

- PMMA cone calorimeter
- Douglas fir cone calorimeter, with the two-way phase change of its moisture
- Pressure-treated wood, transcribed from ThermaKin
- Lumped and dusty-gas transport demonstration
- Inverse analysis of white-pine kinetics
- Grid convergence of the Douglas fir case
- The MaCFP gasification targets

## Benchmarks

`benchmark/benchmarks.jl` is a [PkgBenchmark.jl](https://github.com/JuliaCI/PkgBenchmark.jl)
suite covering the canonical configurations (PMMA cone, white-pine,
charring polymer) for run-over-run regression detection. See
[`benchmark/README.md`](benchmark/README.md).

## Documentation

The full documentation — user guide, technical reference, examples, and API
reference — is hosted at
**[pyrolysis.graysonbellamy.dev](https://pyrolysis.graysonbellamy.dev)**.

The canonical sources live under [`docs/`](docs/):

- [`docs/User_Guide.md`](docs/User_Guide.md) and
  [`docs/Technical_Reference_Guide.md`](docs/Technical_Reference_Guide.md) —
  the hand-edited monolithic guides (browse per-chapter under
  [`docs/guide/`](docs/guide/))
- [`docs/make.jl`](docs/make.jl) — the Documenter.jl site build (see the
  site's Development page for build instructions)
