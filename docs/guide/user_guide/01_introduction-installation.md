# 1. Introduction and Installation

Pyrolysis.jl is a Julia package for simulating the thermal decomposition
(pyrolysis) of condensed-phase materials exposed to high heat flux. This chapter
explains what the package is, when to reach for it, how it is organized relative
to the companion Technical Reference Guide, how to install it and its optional
extension, and how to verify the install with a complete "hello pyrolysis" run.
By the end you will have a working environment and a mental model for the rest
of the User Guide.

This is a *User Guide*: it teaches you how to *use* the package — defining inputs,
running simulations, and post-processing results. Wherever the physics or
numerical method behind a feature matters, this guide points you to the
**Technical Reference** (cited as "see Technical Reference §N"), which derives and
justifies the mathematics.

---

## 1.1 What Pyrolysis.jl is

Pyrolysis.jl solves the coupled heat-transfer, reaction-kinetics, and
gas-transport equations governing a one-dimensional (through-thickness) slab of
decomposing material; on meshes of two dimensions (a planar section, the
meridian section of an axisymmetric body, or a polar cross-section) and of
hexahedra the same `solve` runs conduction, reactions and gas transport, on a
fixed mesh or on one that moves with the solid (gas transport on a moving mesh
of two dimensions whose nodes keep to its columns; §6.8). You
describe the composition by the per-component mass
concentrations `ξ_j` (kg/m³) and the temperature `T` (K); the integrator carries,
per cell, the component masses and an energy state (the temperature by default,
or the cell's enthalpy inventory), and integrates them forward in time with stiff
solvers from the SciML ecosystem (OrdinaryDiffEq.jl). Because the masses
themselves are the states, the discretization conserves mass exactly.

The model is built on a cell-centered **finite-volume** discretization (see
Technical Reference §13) on a mesh that can move with the solid, the
**Arbitrary Lagrangian–Eulerian (ALE)** framework (see Technical Reference §11),
which tracks surface recession, swelling, and intumescence. Reactions are
**Arrhenius** rate laws with smooth temperature gates (see Technical Reference
§6); heat transfer is Fourier conduction plus the enthalpy the gas carries across
the cell faces (see Technical Reference §7); radiation, in-depth gas transport,
the variable cross-section, and burnout by cell deactivation are all optional,
opt-in physics.

The design philosophy is **"a generalized model with optional physics."** A
minimal run needs only a mesh, a material (one solid plus one gas), one reaction,
and boundary conditions. From there you turn on exactly the extra physics your
problem needs — radiation absorption, pressure-driven Darcy flow, mesh motion,
lateral shrinkage, burnout — by setting the corresponding component fields or
`solve` keywords. Nothing you do not ask for is computed.

Pyrolysis.jl is intended for the same class of problems as **ThermaKin2Ds**,
**Gpyro V2**, and the **FDS** solid-phase pyrolysis model: cone-calorimeter
simulations, TGA/DSC/MCC idealizations, charring and non-charring solids,
intumescent coatings, pressure-treated wood, and moisture transport. The energy
balance is that of a one-temperature porous medium: every component, the pore
gas included, stores sensible heat at the cell temperature, and the gas fluxes
carry their sensible enthalpy across the faces, leaving the exposed surface at
the surface temperature (see Technical Reference §3 and §7).

Solver versions and source scope are pinned in Technical Reference §1.6.5;
Gpyro comparisons use **V2**. This guide gives practical porting checks,
while the Technical Reference explains equation mappings, assumptions and
differences between manuals and active implementations. ThermaKin2Ds
comparisons describe its documented formulation; its source is not available
in this checkout.

The counts, times, memory peaks and results this guide quotes for Pyrolysis.jl were
measured up to December 2026 on Julia 1.13.0 with ForwardDiff 1.4.6,
OrdinaryDiffEqCore 4.18.0, OrdinaryDiffEqRosenbrock 2.7.4, OrdinaryDiffEqSDIRK
2.9.6, LinearSolve 5.18.1 and SciMLBase 3.56.1; other versions change the step
counts and the last digits of the results.

When transferring an existing model, work through the checks in this order:

| Check | User Guide setup | Technical Reference comparison |
|:---|:---|:---|
| Composition, material density properties and mixing | §§1.3, 3.2–3.5 | §§2, 4.8 and 5.15 |
| Reaction rate, yields and heat basis | §§4.4–4.9 | §6.10 |
| Thermal boundaries and radiation | §§5.2–5.6 | §§7.8, 8.9, 12.11 |
| Gas transport, storage and carried energy | §§7.5–7.7 | §9.12 |
| Deformation and burnout criteria | Chapters 6 and 10 | §§10.11, 11.9, 14.8 |
| Numerical controls and reported observables | §§9.5, 9.7–9.8, 12.6 | §§13.11, 15.13, 16.9 |

Matching a parameter name or an initial value is only a starting point.
Check the resulting laws over the temperature and composition range of the
run, then compare the same physical observable.

### What is not modeled

To set expectations up front, the model does **not** support:

- In-depth radiation and burnout in two or three dimensions. A mesh of more
  than one dimension runs conduction, reactions and gas transport, on a fixed
  mesh or on one that moves in one of three ways: under the column closure,
  every node keeping to its column; under the potential closure, between slip
  walls; or, for verification, with a prescribed velocity over a solid that does
  not react (§6.8.4). Planar and axisymmetric (r–z) sections are verified, fixed
  and moving; meshes of hexahedra run on the same code, their steady conduction
  alone verified by a case (V-HC-13; §6.8). An axisymmetric solve holds a body,
  a material and loads that are symmetric about the axis: nothing that varies
  around it, and a material conducting or passing gas along its axes only in a
  frame that keeps the azimuth a principal direction (§6.8.5).
- Gas transport, conduction along a material's axes and lateral shrinkage on a
  moving mesh of two or three dimensions, other than on two dimensions under
  the column closure (§6.8.4); a pooling film on any such mesh that moves
  (§5.3.3).
- A body of two or three dimensions that shrinks freely on several sides, with
  no wall and no held end: the potential closure without walls runs, and its
  velocities of least norm are not the body's mechanics (§6.8.4).
- The part of a gas flux that runs along a face of a mesh of more than one
  dimension: a mesh whose faces at the start carry the gas more than 1° off the
  line between the cell centres is refused, and on a moving mesh, whose rows can
  tilt further, a solve ends where they tilt or zigzag too far, which does not
  bound the error of one that runs on (§6.8.4).
- A layered material whose axes change from one layer to the next on a mesh of
  more than one dimension (§6.8.5).
- An interface with a contact resistance or a seal on a mesh of more than one
  dimension (§6.8.4), and so there a region that holds gas meeting one that
  holds none (§7.1.4).
- A full two-temperature gas phase (the pore gas shares the matrix temperature
  and stores sensible heat at it — see Technical Reference §3).
- Multi-reactant reactions — each reaction has one reactant by construction;
  multi-step schemes are built as *sequences* of single-reactant reactions (see
  Technical Reference §6).
- Temperature- or pressure-dependent pre-exponential factors, and distributed
  activation-energy tooling.
- Scattering, spectral bands and a refractive index: radiative transfer in the
  solid is gray, non-scattering, with the interface's transmissivity its cell's
  emissivity (see Technical Reference §8.10).
- Capillary flow of free water and sorption hysteresis: water above fibre
  saturation moves only as vapour, and one isotherm serves both sorption and
  desorption (see §4.14 and Technical Reference §6.7.7).

---

## 1.2 Capabilities at a glance

| Capability | How it is enabled | Reference |
|---|---|---|
| 1D condensed-phase heat conduction | Always on | TR §7 |
| Multi-component materials (solid / liquid / gas) | `SolidComponent`, `LiquidComponent`, `GaseousComponent` | TR §4 |
| Temperature-dependent properties | `LinearProperty`, `PolynomialProperty`, `TableProperty`, … | TR §4 |
| Conductivity, permeability and transfer per material axis (one wood along or across the grain); on a fixed mesh of two or three dimensions, and on one of two dimensions that moves under the column closure, conduction and gas transport along the material's axes in a frame that may turn from face to face (growth rings about a pith) and turns with the moving solid | `PerAxis` on `k`, `κ`, `λ`; `line_mesh(...; material_axis)`; `PyrolysisProblem(...; orientation)` with `grain_along`, `rings_about`, a 3 × 3 frame or a function of position | UG 3.3.4, UG 6.8.5, TR §4.4.11, TR §7.1.3 |
| Multi-step Arrhenius kinetics | A tuple of `Reaction`s on the `Material` | TR §6 |
| Moisture: two-way evaporation, condensation and sorption toward equilibrium | A tuple of `PhaseChange`s on the `Material`, with `CAST_SPRUCE`, `CAST_BEECH`, `FreeLiquid` or `ActivityFunction` | UG 4.14, TR §6.7 |
| Effective (mixture) properties, mixing rules | `MixingSpec`, `MaterialMixing` | TR §5 |
| Surface absorption / radiative transfer in the solid | `solve(...; radiation_model = …)` + `RadiativeFluxBC`, `RadiativeBC` | TR §8 |
| Pressure-driven gas transport, on a line, on a fixed mesh of two or three dimensions and on a mesh of two dimensions that moves under the column closure | Set `κ > 0` on a solid/liquid component | TR §9, UG 6.8.4 |
| Volume change, swelling, intumescence | Bulk density `ρ` of the condensed components (a light product swells) | TR §10 |
| Lateral shrinkage / variable cross-section, on a line and on a mesh of quadrilaterals under the column closure | `lateral_shrinkage_law` on the `Material` (with `use_ale = true`) | UG 7.6, TR §10 |
| Mesh moving with the solid (surface recession) | `solve(...; use_ale = true)` | TR §11 |
| Planar, cylindrical, or spherical geometry on a line; planar or axisymmetric (r–z) on a mesh of two dimensions | `coordinates` and `cross_section` keywords of the mesh constructors | UG 6.4, UG 6.8 |
| Planar and axisymmetric sections of two dimensions: conduction, reactions and gas transport, isotropic or along a material's axes under an orientation, on a fixed mesh or on one that moves under the column closure; conduction and reactions on a mesh that moves under the potential closure; polar cross-sections; symmetry planes and slip walls at any angle; gas exchange through any boundary tag | `box_mesh`, `cell_mesh` (`coordinates = Cylindrical()` for r–z), `annulus_mesh`, `sector_mesh`; `BoundaryConditionSet(...; symmetry)`; `PyrolysisProblem(...; orientation)`; `solve(...; closure, slip)` | UG 6.8, UG 5.1.1, UG 5.11.6, TR §1.2.2 |
| Fields of a 2D solve: snapshots, probes, profiles, boundary distributions, contours, VTK files | `solve(...; snapshots, snapshot_file, probes)`; `snapshot`, `probe`, `line_profile`, `boundary_distribution`, `contour`; `write_vtk` with `WriteVTK` | UG 9.4, UG 11.6 |
| Burnout by cell deactivation | `solve(...; deactivation = true)` | UG 10, TR §14 |
| Layered samples: regions, contact conductance, gas seals, components held per region | `regions` and `interfaces` of `PyrolysisProblem` (`Region`, `Contact`) | UG 7.1.4, TR §12.8.4 |
| Boundary parameters of position and time | `AtFace((x, t) -> …)` in place of a number | UG 5.9, TR §12.7.5 |
| Any boundary tags; a line heated at both ends | `line_mesh`'s `bottom`/`top`; `solve(...; surface, back)` | UG 5.1, UG 9.2, TR §12.9.1 |
| Temperature or enthalpy as the energy state | `solve(...; energy_state = :enthalpy)` | UG 8, TR §3 |
| Integrator and linear solver | `solve(...; integrator_policy = …)`, the linear solver being the policy's argument | UG 11, TR §15 |
| Mass and energy conservation audit | `callback = ConservationRecorder()`, `conservation_audit` | UG 9, TR §16 |
| Sensitivity analysis (local finite differences, global Sobol) | finite differences of `solve`; `parameter_sweep` | UG 13 |
| Parameter sweeps (serial or `Distributed`) | `parameter_sweep` | UG 12 |

A few features carry caveats; this guide flags them plainly wherever they
appear:

- The radiation models you can pass to `solve` are `SURFACE_ABSORPTION`, the
  default, and `RADIATIVE_TRANSFER`. `RADIATIVE_TRANSFER` needs a planar line and
  a radiative condition on an end of the line, where the radiation enters, and
  refuses some inputs that surface absorption takes (§5.6; Technical Reference
  §8.4.4).
- **Burnout** (`deactivation = true`, on a line) removes cells whose reactive
  inventory, the mass of the reactions' condensed reactants, falls below a
  fraction of what they started with, in events located inside the step.
  The state keeps its size; an event is a discrete change of the
  state, so a derivative of an output with respect to a parameter is taken by
  finite differences of whole solves (UG 10, UG 13, Technical Reference §14 and
  §17). Its verified envelope is stated in UG 10.
- Sensitivities are finite differences of whole solves; the package takes no
  derivative through the solve (UG 13).

---

## 1.3 Coordinate and unit conventions

Pyrolysis.jl uses SI units throughout, and the geometric conventions below are
binding across both guides (see Technical Reference §1 and §2 for the full
nomenclature).

- The spatial coordinate is **`z`** (axial, through-thickness), in metres.
- **`z = 0` is the bottom / substrate** (boundary tag `:bottom` by default).
- **`z = L` is the top / exposed surface** (boundary tag `:top` by default).
- Heat enters from the **top**; charring materials shrink **downward**.
- Cell 1 is at `z ≈ 0` (bottom); cell `n` is at `z ≈ L` (top).
- Positive flux means transport in the **+z** direction (bottom → top).
- On a mesh of two dimensions a node's position is `(x, y)` in planar
  coordinates and `(r, z)` on the meridian section of an axisymmetric mesh,
  with `r ≥ 0` and the faces on `r = 0` tagged `:axis` (§6.8).

Key state and input units:

| Quantity | Symbol | Units |
|---|---|---|
| Temperature | `T` | K |
| Mass concentration (input and output composition) | `ξ_j` | kg·m⁻³ |
| Component mass per cell (the integrator's state) | `m_ij` | kg |
| Domain thickness | `L` | m |
| Heat flux | `q` | W·m⁻² |
| Material density property (bulk) | `ρ_j` | kg·m⁻³ |
| Heat capacity | `c_p` | J·kg⁻¹·K⁻¹ |
| Thermal conductivity | `k` | W·m⁻¹·K⁻¹ |
| Pre-exponential factor | `A_i` | s⁻¹ |
| Activation energy | `E_i` | J·mol⁻¹ |
| Heat of reaction | `h` | J·kg⁻¹ of reactant |
| Permeability | `κ` | m² |
| Cross-section measure | `A` | m² on a planar line; m on a cylindrical line, sr on a spherical one; on a mesh of two dimensions m (the depth) or rad (the wedge angle) (§6.4.1) |

> **Sign convention for the heat of reaction.** Internally Pyrolysis.jl uses
> **`h > 0` = endothermic** (the reaction absorbs heat and cools the material) and
> **`h < 0` = exothermic**. Note this is the *opposite* of the ThermaKin
> publishing convention (`h > 0` = exothermic); Gpyro V2 and FDS use this one. The volumetric heat source is
> `Q_rxn = −Σ h_r r_r`, so an endothermic reaction (`h > 0`) produces
> `Q_rxn < 0`. See Technical Reference §6 (overload note H1 in §2).

The composition you specify and read is the **mass concentration `ξ_j`**
(kg/m³): component mass divided by the whole current cell volume,
`ξ_j = m_j/V = Y_j ρ`. Here `Y_j` is its mass fraction and `ρ = Σ_j ξ_j`
includes every component, including retained gas. A pure component filling
the cell at its bulk density `ρ_j` has `ξ_j(0) = ρ_j`. This is why the default
initial condition places the first solid component at its reference density
(see §1.8).
At the start of a solve the concentrations are evaluated at the cell centres
`z_i` and turned into the component masses `m_ij = ξ_j(z_i) V_i` the integrator
carries; the solution reports both.

ThermaKin2Ds uses the same mass-concentration convention. FDS calls this
quantity a **component density**: `ρ_{s,j} = ξ_j` for a condensed component.
Its total condensed density is `ρ_s = Σ_condensed ξ_j`, summed over solids
and liquids and excluding retained gas.
These concentrations are distinct from the material density property `ρ_j`
specified in a component constructor (§3.2). Technical Reference §§2 and 4.8
give the notation and source definitions.

---

## 1.4 How this guide relates to the Technical Reference

Pyrolysis.jl ships two companion documents that share one unified nomenclature
(Technical Reference §2):

- The **Technical Reference Guide** derives the continuum equations, the
  constitutive laws, the discretization, the Jacobian, and the conservation
  ledgers. Read it when you need to know *why* a result is what it is, or what
  approximation a feature rests on.
- The **User Guide** (this document) teaches the *workflow*: how to define
  materials, reactions, and boundary conditions; how to build and solve a problem;
  how to post-process; and how to troubleshoot.

The two are cross-referenced. Throughout the User Guide you will see "see
Technical Reference §N"; the Technical Reference chapters are numbered:
1 Introduction & Scope; 2 Nomenclature; 3 Governing Equations; 4 Materials &
Property Functions; 5 Effective Properties & Mixing Rules; 6 Reaction Kinetics;
7 Heat Conduction, Convection & Energy Assembly; 8 Thermal Radiation; 9 Gas-Phase
Mass Transport & Pressure; 10 Volume Change & Lateral Shrinkage; 11 The ALE
Framework; 12 Boundary & Initial Conditions; 13 Finite-Volume Discretization;
14 Cell Deactivation and Burnout; 15 Temporal Integration, the DAE, and the
Jacobian; 16 Conservation Ledgers and the Audit; 17 Sensitivity Analysis;
18 Verification & Validation.

### Roadmap of the rest of the User Guide

| Chapter | Topic |
|---|---|
| UG 2 | Quick-start tutorial: your first cone-calorimeter run |
| UG 3 | Defining materials, components, and properties |
| UG 4 | Defining reactions |
| UG 5 | Boundary and initial conditions |
| UG 6 | Meshes and geometry |
| UG 7 | Building a problem: simulation modes |
| UG 8 | Running the solver |
| UG 9 | The solution object and plotting |
| UG 10 | Burnout and the correction |
| UG 11 | Solver and Jacobian configuration; extensions |
| UG 12 | Parameter sweeps |
| UG 13 | Sensitivity analysis |
| UG 14 | Worked examples and tutorials |
| UG 15 | Troubleshooting and performance |
| UG 16 | API and parameter reference |

If you are new to the package, work through UG 1 (this chapter) and UG 2 first,
then dip into UG 3–8 as you build your own model.

---

## 1.5 Installation

### 1.5.1 Julia version requirements

Pyrolysis.jl requires **Julia 1.10 or newer** (this is the `julia` compat bound
declared in `Project.toml`). The package uses Julia's weak-dependency *package
extension* mechanism for its plotting recipes, so a current Julia release is
required. Download Julia from <https://julialang.org/downloads/> or install it
via [`juliaup`](https://github.com/JuliaLang/juliaup), the official version
manager:

```bash
# Install juliaup, then the latest stable Julia
curl -fsSL https://install.julialang.org | sh
juliaup add release
```

Verify your Julia version:

```julia
julia> VERSION
v"1.10.0"     # or newer
```

### 1.5.2 Installing the package

Pyrolysis.jl is a standard Julia package. The recommended practice is to install
it into a **project environment** so its dependency versions are pinned in a
`Project.toml`/`Manifest.toml` pair that travels with your work.

Create or activate a project, then add the package from its Git repository:

```julia
using Pkg
Pkg.activate("my_pyrolysis_study")   # create/activate a local environment
Pkg.add(url = "https://github.com/GraysonBellamy/Pyrolysis.jl")
```

or from a local clone:

```julia
using Pkg
Pkg.activate("my_pyrolysis_study")
Pkg.add(path = "/path/to/Pyrolysis.jl")
```

You can do the same from the Pkg REPL mode (press `]` at the `julia>` prompt):

```
(my_pyrolysis_study) pkg> add /path/to/Pyrolysis.jl
```

### 1.5.3 Developing the package

If you intend to modify the source — fix a bug, add physics, or run the test
suite — use `Pkg.develop` (`dev` in the Pkg REPL) instead of `add`. This places
an editable, tracked checkout under your Julia depot (or at a path you choose):

```julia
using Pkg
Pkg.develop(path = "/path/to/Pyrolysis.jl")
```

```
(@v1.10) pkg> dev /path/to/Pyrolysis.jl
```

A `dev`-ed package picks up your local edits on the next `using Pyrolysis` (with
[`Revise.jl`](https://github.com/timholy/Revise.jl) loaded first, edits are
reflected without restarting Julia).

### 1.5.4 Project.toml and Manifest.toml

A project environment is described by two files:

- **`Project.toml`** lists the *direct* dependencies and version compatibility
  bounds (`[compat]`).
- **`Manifest.toml`** records the *exact* resolved versions of every direct and
  transitive dependency — it is the reproducibility lockfile.

To reproduce someone else's environment, place their `Project.toml` and
`Manifest.toml` in a directory and instantiate it:

```julia
using Pkg
Pkg.activate("path/to/their/environment")
Pkg.instantiate()    # downloads and resolves the exact pinned versions
```

Commit both files to version control for any study you want to be reproducible.

---

## 1.6 Optional extensions (load-on-demand)

Pyrolysis.jl keeps its core lightweight by declaring its plotting recipes and its
VTK writer as **package extensions**. Each extension is wired to a *weak
dependency* and activates automatically the moment you `using` its trigger package
alongside `Pyrolysis` — you never call the extension explicitly. The relevant
entries from the package's `Project.toml` are:

```toml
[weakdeps]
RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
WriteVTK = "64499a7a-5c06-52f2-abe2-ccb03c286192"

[extensions]
PyrolysisPlotsExt = "RecipesBase"
PyrolysisVTKExt = "WriteVTK"
```

| Extension | Trigger package(s) | What it provides |
|---|---|---|
| `PyrolysisPlotsExt` | `Plots` (or `RecipesBase`) | Plot recipes for `PyrolysisSolution` (`plot(sol; kind = …)`) |
| `PyrolysisVTKExt` | `WriteVTK` | The method of `write_vtk(sol, path)`: VTK files of the snapshots of a solve on a mesh of two or three dimensions, for ParaView |

Neither is required for a basic solve. Install the trigger package into the same
environment, then load it:

```julia
using Pkg
Pkg.add("Plots")

using Pyrolysis
using Plots                      # activates PyrolysisPlotsExt → plot(sol; kind = …)
```

Without `Plots` loaded there is no `plot` function to call; the recipes are
covered in UG 9. Without `WriteVTK` loaded, `write_vtk` raises an error naming
the package to load (UG 11.6).

The linear solvers need no extension: the three structured solvers,
`StructuredKLU()` (the default on a line), `StructuredUMFPACK()` (the default on
a fixed mesh of two or three dimensions) and `SplitUMFPACK()` (the default on
one that moves with the solid), are exported, and a LinearSolve
factorization such as `UMFPACKFactorization()` is passed as a policy's argument
after `Pkg.add("LinearSolve")` and `using LinearSolve` (UG 8, UG 11).
Sensitivity analysis needs none either: it takes finite differences of ordinary
`solve` calls (UG 13).

---

## 1.7 Verifying the install

The fastest correctness check is to load the package and confirm the public
surface is present:

```julia
using Pyrolysis

@assert isdefined(Pyrolysis, :Material)
@assert isdefined(Pyrolysis, :solve)
@assert isdefined(Pyrolysis, :uniform_mesh)
println("Pyrolysis.jl loaded successfully.")
```

If you `dev`-ed the package and want to run its test suite:

```julia
using Pkg
Pkg.test("Pyrolysis")
```

The test environment needs Julia 1.12 or newer: its type analysis loads JET, and
the versions of JET the environment admits run on no earlier Julia. The whole
suite takes a while. The environment variable `PYROLYSIS_TEST_GROUP` runs one
part of it (`jacobian`, `multid`, `solves`, `moving`, `kernels`, `burnout`,
`policies`, `outputs`, `other`, `domains`, `domains_multid`, or `all`, the
default), and `PYROLYSIS_TEST_FAST=1` skips the verification cases' convergence
spot checks and the module suites' longest solves (the Development page of the
documentation).

For a real end-to-end check, run the minimal example in §1.8 — completing it
with `retcode == :Success` is the strongest confirmation that conduction,
kinetics, gas transport, the boundary solve, and the integrator are all working
together.

---

## 1.8 A minimal gas-producing slab

This illustrative porous matrix decomposes into a gas and exchanges with
an explicit vacuum at the exposed face. Its physical porosity is 0.3 and
its lumped superficial coefficient is declared on the condensed component.
The finite endpoint covers complete loss of matrix support.

```julia
using Pyrolysis
material = Material(name=:porous_polymer,
    components=(
        SolidComponent(:virgin; ρ=1190., φ=.3, c=1420., k=.21, λ=1e-6),
        GaseousComponent(:MMA; M=.100, c=1500., k=.02)),
    reactions=(Reaction(:decomposition, :virgin=>:MMA;
                        A=8.5e12, E=188e3, h=870e3),),
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(
        λ=1e-6, κ=0., max_skeletal_occupancy=.001)))
bcs = BoundaryConditionSet(
    thermal=(top=HeatFluxBC(50e3), bottom=AdiabaticBC()),
    mass=(top=AmbientGasBC(GasReservoir(P=0., T=300.)), bottom=ImpermeableBC()))
problem = PyrolysisProblem(mesh=uniform_mesh(.01,40), material=material,
    bc_set=bcs, T_initial=z->300., tspan=(0.,60.))
solution = solve(problem; pressure_tolerance=1.)
@assert completed(solution)
println(solution.surface_T[end])
println(maximum(solution.gas.pressure))
```

The default initial concentration fills the first solid at its bulk density;
other species start empty. For a positive-pressure reservoir, declare its
composition and initialize pore gas consistently when equilibrium is intended.
`pressure_tolerance` is an absolute local pressure-error budget in Pa. The
solver also controls the mass, thermal and geometry rows and checks physical
pore-volume admissibility throughout the evolution.

Gas properties are specified by `GaseousComponent(;M,c,k,...)`; transport data
belong to the matrix and its declared `LumpedTransfer` or `DustyGas` model.
The default mass boundary is impermeable and the default thermal boundary is
adiabatic. An open face exchanges gas through a mass film, by default the twin
of its convective condition (`AnalogyFilm`), or an explicit
`MassTransferFilm(g)` with conductance in kg/(m² s). See Chapters 3, 5 and 7
for the complete inputs.

---

## 1.9 Public API surface and the `Internal` escape hatch

`using Pyrolysis` brings a deliberately curated set of names into scope — the
stable, user-facing API. The top-level exports cover:

- **Materials:** `Material`, `SolidComponent`, `GaseousComponent`,
  `LiquidComponent`, `Reaction`, `DepletionLimiter`, `VapourPressureLimit`, the gas-transport models
  (`LumpedTransfer`, `DustyGas`, `LumpedEndpoint`, `DustyEndpoint`), the mixing rules
  (`MixingRule`, `PARALLEL`, `SERIES`, `WEIGHTED`, `BRUGGEMAN`, `CARMAN_KOZENY`),
  `MixingSpec`, `MaterialMixing`, and the phase predicates (`is_solid`, `is_gas`,
  `is_liquid`, `phase`, `molar_mass`).
- **Property functions:** `ConstantProperty`, `LinearProperty`,
  `PolynomialProperty`, `ArrheniusProperty`, `TableProperty`, `CallableProperty`,
  `SutherlandProperty`, `StateDependentProperty`.
- **Phase changes:** `PhaseChange`, the activity laws (`CASTIsotherm`,
  `CAST_SPRUCE`, `CAST_BEECH`, `FreeLiquid`, `ActivityFunction`), the saturation
  curve `WATER_SATURATION`, and the equilibrium start
  (`equilibrium_vapour_pressure`, `equilibrium_vapour_concentration`).
- **Boundary conditions:** the thermal conditions (`HeatFluxBC`, `ConvectiveBC`,
  `RadiativeBC`, `RadiativeFluxBC`, `CombinedThermalBC`, `DirichletThermalBC`,
  `AdiabaticBC`), the mass conditions (`ImpermeableBC`, `MassFluxBC`,
  `AmbientGasBC`, `GasReservoir`, `MassTransferFilm`, `AnalogyFilm`), the
  pressure conditions (`NeumannPressureBC`, `ConvectivePressureBC`),
  the container `BoundaryConditionSet` with `thermal_condition` and
  `mass_condition`, which read the condition of any tag, and `AtFace`, a
  parameter of the face position and time; the blowing models of `ConvectiveBC`
  (`AbstractBlowingModel`, `NoBlowing`, `CouetteFilm`, `PropertyRatioFilm`,
  `PoolingFilm`, `FunctionBlowing`) with the gas data and helpers they read
  (`GasSpecies`, `NITROGEN`, `AIR`, `OXYGEN`, `ARGON`, `CARBON_DIOXIDE`,
  `WATER_VAPOUR`, `nasa7_heat_capacity`, `eucken_viscosity`,
  `fuller_diffusivity`, `BlowingFace`, `blowing_state`, `blowing_ratio`,
  `blowing_factor`); and `background_gas_concentration` for pore-air
  initialization in lumped gas transport problems.
- **Properties per material axis:** `PerAxis` and `along_axis` (§3.3.4), and
  the orientations of a material's axes on a mesh of two or three dimensions,
  `grain_along` and `rings_about` (§6.8.5).
- **Radiation models:** `RadiationModel`, `SURFACE_ABSORPTION`, `RADIATIVE_TRANSFER`; the
  heater distributions `AngularDistribution`, `Diffuse`, `Collimated`, `Cone`.
- **The mesh:** `uniform_mesh`, `stretched_mesh`, `line_mesh`, `box_mesh`,
  `cell_mesh`, `annulus_mesh`, `sector_mesh`, the coordinate systems `Planar`,
  `Cylindrical`, `Spherical`, and the mesh's parts `MeshTopology`,
  `MeshGeometry`.
- **Problem and solve:** `PyrolysisProblem`, its `Region`s and the `Contact`s
  between them, `PyrolysisSolution`,
  `SolverStatistics`, `validate_problem`, `solve`, `setup`, `integrate`,
  `PreparedProblem` (the set-up problem `setup` returns and `integrate` runs, for
  custom loops, UG 11), and `parameter_sweep`; the snapshots a solve on a mesh of
  two or three dimensions keeps, `SnapshotStore`, `snapshot`, `snapshot_times` and
  `open_snapshots` (UG 8.12, UG 9.4).
- **The mesh correction and the integrator:** `NoCorrection`,
  `EquidistributionCorrection`, `ActivationTime`, `PrescribedCorrection` (UG 8,
  UG 10); the integrator policies `default_policy`, `rodas5p_policy`,
  `fbdf_policy`, `kencarp4_policy`, and the linear solvers `StructuredKLU`,
  `StructuredUMFPACK` and `SplitUMFPACK` (UG 11).
- **The solution's accessors and the conservation audit:** `succeeded`,
  `completed`, `get_profile`, `interior_events`, `displaced_residue`,
  `GasDiagnostics`, `get_gas_composition`, `get_boundary_exchange`,
  `ConservationRecorder`, `conservation_audit`, `gas_species_audit`; on a mesh of
  two or three dimensions `probe`, `line_profile`, `boundary_distribution`,
  `contour`, and `write_vtk`, whose method the VTK extension supplies (UG 9).

Anything not exported at the top level remains reachable in one of two ways:

```julia
using Pyrolysis.Internal     # re-exports every submodule's public surface in one namespace
# e.g. residual!, dense_jacobian, initial_fields, effective_conductivity, … all become available

# Or reach a specific submodule directly:
Pyrolysis.Properties.effective_conductivity
Pyrolysis.Problem.initial_fields
```

The submodules, in load order, are: `Materials`, `Properties`,
`BoundaryConditions`, `Physics` (the shared physics layers), `Meshes`, `States`,
`Kernels`, `Closures`, `Assembly`, `Deactivation`, `ColoredJacobian` (the
discretization), `Problem`, `Outputs`, and `Integration`. `Internal` re-exports
the union of their exports: among them the residual (`residual!`), the colored
Jacobian (`jacobian!`, and `dense_jacobian`, the dense forward-mode reference the
tests compare it with), the state layout and its indices, the kernels and
closures of a set-up problem, and the deactivation events.
A name that two submodules export as different objects is not re-exported;
reach it through its submodule.

A couple of practical notes you will encounter later in the guide:

- The simulation modes — a fixed or moving mesh, the radiation rows, lumped or
  dusty-gas transport, the energy state, the variable cross-section — are
  not types you pick. `setup` decides them from the material (a permeable
  component selects gas transport, a `lateral_shrinkage_law` the
  cross-section rows), from the problem (on a mesh of two or three dimensions
  its `orientation`, on a fixed one whether its faces are aligned with the
  transport, and on a moving one of two dimensions whether it declares its
  columns, §6.8.4) and from the `solve` keywords (`use_ale`,
  `radiation_model`, `energy_state`, `deactivation`, and on a mesh of two or
  three dimensions `closure` and `slip`) (UG 7).
- Symbols reached through `Internal` or a submodule are **not** part of the stable
  public API and may change between minor releases. Prefer the top-level exports
  in production code; treat `Internal` as an escape hatch.

> **Caveat — API stability.** Top-level `using Pyrolysis` exports are stable.
> Submodule / `Internal` symbols can move between minor releases.

---

## 1.10 Where the examples live

The repository ships a set of runnable example scripts under the `examples/`
directory, with their own project environment (it adds `Plots` and other
post-processing packages). These are the best starting points for real
configurations, and UG 14 walks through them in detail. The most useful to start
with:

| File | What it demonstrates |
|---|---|
| `examples/06_cone_calorimeter.jl` | PMMA, 5.8 mm, at 25 kW/m²: single-step kinetics, temperature-dependent properties, combined thermal conditions, a mesh moving with the solid and cell deactivation; overlays ThermaKin outputs when present |
| `examples/07_douglas_fir_cone.jl` | Douglas fir, 12 mm, at 75 kW/m²: five-step kinetics, the two-way phase change of the moisture on the CAST spruce isotherm with its vapour starting in equilibrium and a humid ambient, gas transport with background pore air, surface absorption, a moving mesh |
| `examples/08_gas_transport.jl` | Lumped and dusty-gas transport with a finite reservoir film |
| `examples/08_pressure_treated_wood_cone.jl` | Pressure-treated wood with multi-step Arrhenius kinetics, transcribed from ThermaKin with its one-way drying step |
| `examples/convergence_douglas_fir.jl` | Grid-convergence study of the Douglas fir line at 50 kW/m² (uses `Distributed`); it includes the deck `examples/douglas_fir_deck.jl`, which defines the Douglas fir material and the problems built on it (`douglas_fir_line`, the planar section `douglas_fir_section` of §5.11.6, the solve keywords `DOUGLAS_FIR_SOLVE`) and runs nothing itself |
| `examples/export_results_csv.jl` | Writes a solution's series and profiles to CSV files |

The subdirectories hold larger studies: `inverse_analysis/` (fitting white-pine
properties to cone data) and `macfp/` (the MaCFP gasification targets).

To run an example, start Julia in the examples environment from the repository
root:

```bash
julia --project=examples examples/06_cone_calorimeter.jl
```

or, from a running session:

```julia
using Pkg
Pkg.activate("examples")     # the examples directory has its own Project.toml
Pkg.instantiate()            # first time only: resolve the example dependencies
include("examples/06_cone_calorimeter.jl")
```

Every simulation script runs a short check of itself with the environment
variable `PYROLYSIS_SMOKE=1` (a 10–20 s horizon). The **Examples** page of the
documentation site (source `docs/src/examples.md`) is the authoritative
catalogue of what each script covers. With the install verified and the minimal
example running, you are ready for UG 2, which builds a full cone-calorimeter
simulation step by step.
