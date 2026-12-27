# Pyrolysis.jl — User Guide

A practical guide to using Pyrolysis.jl: installation, materials, reactions, boundary conditions, meshes, building and running simulations, post-processing, burnout and the correction, solver and Jacobian configuration, parameter sweeps, sensitivity analysis, worked examples, troubleshooting, and a complete API reference. Companion to the **Technical Reference Guide**.

_This document is the canonical source; the per-chapter views in `docs/guide/user_guide` are regenerated from it with `julia scripts/split_guides.jl`._

---

## Contents

- [1. Introduction and Installation](#1-introduction-and-installation)
- [2. Quick-Start Tutorial: Your First Cone-Calorimeter Run](#2-quick-start-tutorial-your-first-cone-calorimeter-run)
- [3. Defining Materials, Components, and Properties](#3-defining-materials-components-and-properties)
- [4. Defining Reactions](#4-defining-reactions)
- [5. Boundary and Initial Conditions](#5-boundary-and-initial-conditions)
- [6. Meshes and Geometry](#6-meshes-and-geometry)
- [7. Building a Problem: Simulation Modes](#7-building-a-problem-simulation-modes)
- [8. Running the Solver](#8-running-the-solver)
- [9. The Solution Object and Plotting](#9-the-solution-object-and-plotting)
- [10. Burnout and the Correction](#10-burnout-and-the-correction)
- [11. Solver and Jacobian Configuration; Extensions](#11-solver-and-jacobian-configuration-extensions)
- [12. Parameter Sweeps](#12-parameter-sweeps)
- [13. Sensitivity Analysis](#13-sensitivity-analysis)
- [14. Worked Examples and Tutorials](#14-worked-examples-and-tutorials)
- [15. Troubleshooting and Performance](#15-troubleshooting-and-performance)
- [16. API and Parameter Reference](#16-api-and-parameter-reference)

---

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

The test environment needs Julia 1.12 or newer: its type analysis loads JET 0.12,
which no earlier Julia admits. The whole suite takes a while. The environment
variable `PYROLYSIS_TEST_GROUP` runs one part of it (`jacobian`, `multid`,
`solves`, `moving`, `kernels`, `burnout`, `policies`, `outputs`, `other`,
`domains`, `domains_multid`, or `all`, the default), and
`PYROLYSIS_TEST_FAST=1` skips the verification cases' convergence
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

---

# 2. Quick-Start Tutorial: Your First Cone-Calorimeter Run

This chapter walks you through a complete, runnable cone-calorimeter simulation
from an empty Julia session to plotted results. We model a slab of PMMA
(poly(methyl methacrylate)) heated from above by a radiant cone, decomposing
into a monomer gas plus a small char residue. By the end you will have built a
material, defined boundary conditions, created a mesh, assembled a problem,
solved it, and extracted surface temperature and mass-loss rate. Every code
snippet uses the public API and can be pasted into the REPL as-is. The deeper
"why" of each physics choice is deferred to the Technical Reference; the goal
here is to get you to a working run and a mental model you can reuse.

The mental model is a pipeline that this chapter follows in order:

> **material → boundary conditions → mesh → problem → solve → solution**

You define *what* decomposes (the `Material`), *how* energy and mass cross the
edges (the `BoundaryConditionSet`), *where* the domain lives (the mesh), bundle
them into a `PyrolysisProblem`, hand that to `solve`, and read results off the
returned `PyrolysisSolution`.

The deck uses the material, atmospheric pore gas and boundary conditions of
`examples/06_cone_calorimeter.jl`.

---

## 2.1 Before you begin: coordinates, units, and conventions

Two conventions are worth fixing in your head before writing any code, because
they govern how every boundary condition and result is interpreted.

**Coordinate axis.** The single spatial coordinate is `z`, running through the
thickness of the sample:

- `z = 0` is the **bottom / substrate** (boundary tag `:bottom` by default).
- `z = L` is the **top / exposed surface** (boundary tag `:top` by default).

Heat enters from the top; the material recedes toward the bottom as it
decomposes. Positive flux is in the `+z` direction (bottom → top). See
Technical Reference §13 for the finite-volume layout and §12 for the boundary
conditions on the tagged faces.

**Units.** Pyrolysis.jl is strict SI throughout — metres, kilograms, seconds,
kelvin, joules, watts, pascals. There are no implicit "kW" or "mm". A 25 kW/m²
cone flux is written `25e3`; a 5.8 mm sample is `5.8e-3`. The composition is
given and reported as the **mass concentration** `ξⱼ` in kg/m³ (not a mass
fraction). For the full symbol table see Technical Reference §2.

**One import.** Everything in this tutorial comes from a single package, plus
`Plots` for the figures:

```julia
using Pyrolysis
using Plots          # optional; enables plot(sol) recipes
```

`using Pyrolysis` brings in the curated public surface: the material and
component constructors, the boundary-condition types, the mesh constructors,
`PyrolysisProblem`, `PyrolysisSolution`, `solve`, and the solution's accessors.
Loading `Plots` activates the plotting recipes described in §2.9.

---

## 2.2 Step 1 — Define the material

A `Material` is a tuple of **components** (the chemical species, each a phase
with its own thermophysical properties) plus a tuple of **reactions** (the
Arrhenius kinetics that convert one species into others), plus the
**mixing rules** used to blend per-component properties into effective
mixture properties. This atmospheric PMMA model tracks four components:

1. **Virgin PMMA** — the solid that decomposes.
2. **Char** — a small solid residue left behind.
3. **MMA gas** — the monomer that escapes through the matrix.
4. **Air** — the initial pore gas and external reservoir species.

### 2.2.1 Temperature-dependent properties

PMMA's heat capacity and conductivity vary with temperature. The most general
way to encode an arbitrary `f(T)` is a `CallableProperty`, which wraps any
single-argument function:

```julia
# Heat capacity [J/(kg·K)], piecewise about 378 K, held constant below 300 K
pmma_cp = CallableProperty(
    T -> T < 378.0 ? (-2290.0 + 11.2 * max(T, 300.0)) : (1040.0 + 3.08 * T),
)

# Thermal conductivity [W/(m·K)], piecewise about 378 K, held constant above 700 K
pmma_k = CallableProperty(T -> T < 378.0 ? 0.15 : (0.34 - 3.9e-4 * min(T, 700.0)))
```

The fits are measured on about 300–700 K and are held constant outside that
range. This is required, not cosmetic: property laws are evaluated on the bracket
200–3000 K (their argument is clamped to it), and the component constructors
sample every law over that bracket and refuse one that leaves its admissible
range. The unclamped low-temperature heat-capacity line is negative below 204 K
and the unclamped conductivity line crosses zero at 872 K, so either would be
refused with an `ArgumentError` naming the temperature.

`CallableProperty` is one of several property-function types. You can also pass
a bare number (auto-converted to a `ConstantProperty`), a `LinearProperty(a, b)`
for `a + b·T`, a `PolynomialProperty`, an `ArrheniusProperty`, a
`TableProperty` for tabulated data, or a `SutherlandProperty(μ_ref, T_ref, S)`
for the gas-viscosity correlation μ_ref·(T/T_ref)^{3/2}·(T_ref+S)/(T+S).
Property types and their derivatives are covered in full in UG 3 and Technical
Reference §4.

### 2.2.2 Component constructors

```julia
virgin = SolidComponent(:virgin; ρ=1210., φ=.01, c=pmma_cp, k=pmma_k,
                        ε=.96, λ=1e-5)
char = SolidComponent(:char; ρ=1210., φ=.01, c=pmma_cp, k=pmma_k,
                      ε=.96, λ=1e-5)
mma = GaseousComponent(:MMA; M=.10012, c=1500., k=.02)
air = GaseousComponent(:AIR; M=.02897, c=1006., k=.026)
```

The nominal pore fraction and superficial transfer coefficient are explicit
material inputs. Gas has no matrix transfer coefficient. Here `κ` defaults
to zero, so gas moves through the lumped wall channel. An open atmospheric
problem includes a background gas and complete reservoir composition. The
initial air loading is computed from the pore volume and reservoir pressure.
The cone deck uses the nominal pore fraction φ=0.01 qualified over
φ=0.01–0.03 with joint mesh and pressure-tolerance refinement (TR §9.10).
For the complete component options see §16.2.1.

---

### 2.2.3 The decomposition reaction

PMMA depolymerises in a single endothermic step: virgin PMMA becomes a tiny
char fraction plus MMA gas. Reactions reference components by **index** into the
components tuple (1 = virgin, 2 = char, 3 = MMA). The `1 => (2, 3)` syntax means
"reactant 1 produces products 2 and 3", and `yields` gives the per-product mass
fractions, which **must sum to 1.0**:

```julia
decomp = Reaction(
    :decomposition,
    1 => (2, 3),         # virgin → char + MMA
    A = 1.5e14,          # pre-exponential factor [s⁻¹]
    E = 2.03e5,          # activation energy [J/mol]
    h = 820e3,           # heat of reaction [J/kg]; h > 0 = endothermic
    n = 1.0,             # reaction order (default 1.0)
    yields = (0.002, 0.998),  # 0.2 % char, 99.8 % gas
)
```

Two conventions to internalise:

- **Heat-of-reaction sign:** `h > 0` is **endothermic** (the reaction absorbs
  heat and cools the material); `h < 0` is **exothermic**. PMMA pyrolysis is
  endothermic, so `h = 820e3` is positive. (Note: ThermaKin publishes
  the opposite sign convention — see Technical Reference §6 and the §2
  nomenclature note H1.)
- **Single-reactant only:** each reaction consumes exactly one reactant species
  (with mass stoichiometry 1.0). Multi-reactant reactions are not supported.
  Multi-step schemes are modelled as a *tuple of single-reactant reactions* (see
  UG 4).

For a one-product reaction the simpler form `Reaction(:name, 1 => 2; A, E, h)`
omits `yields` (the single product then has stoichiometry 1.0). Temperature
gates `T_min`/`T_max` default to `0.0` and `Inf` (always active); their smooth
tanh ramp width is `gate_width` (default `1.0` K, UG §4.6). See Technical
Reference §6 for the full rate law, the smooth `tanh` temperature gates, and the
depletion limiter.

### 2.2.4 Assemble the `Material`

Finally bundle components, reactions, and mixing rules. `MaterialMixing` selects
how per-component thermal conductivity (`k`), gas-transfer (`λ`), and
permeability (`κ`) are averaged into effective mixture properties:

```julia
pmma = Material(
    name = :PMMA,
    components = (virgin, char, mma, air),
    reactions  = (decomp,),
    mixing = MaterialMixing(
        k = MixingSpec(WEIGHTED, 0.5),  # k = 0.5·k_parallel + 0.5·k_series
        λ = MixingSpec(PARALLEL),       # condensed bulk-occupancy-weighted transfer
    ),
)
```

`MaterialMixing` defaults are `k = MixingSpec(WEIGHTED, 0.5)`,
`λ = MixingSpec(PARALLEL, 0.5)`, and `κ = MixingSpec(WEIGHTED, 0.5)`, so you
only need to pass the channels you want to change. The weight `β` (the second
argument of `MixingSpec`) is **only used by the `WEIGHTED` rule**; for `PARALLEL`
(and the other non-`WEIGHTED` rules) it is carried but ignored, so
`MixingSpec(PARALLEL)` and `MixingSpec(PARALLEL, 0.5)` are equivalent — that is
why the example above writes `λ = MixingSpec(PARALLEL)` with no weight. The
available rules are `PARALLEL`, `SERIES`, `WEIGHTED` (with weight `β`),
`BRUGGEMAN` (conductivity only), and `CARMAN_KOZENY` (permeability only). The
mixing theory lives in Technical Reference §5; how to choose rules is in UG 3.

> **Tip — components reference by index, not name (here).** Because we passed
> `virgin`, `char`, `mma`, `air` in that order, the reaction's `1 => (2, 3)` lines up
> with virgin → char + MMA. You can instead write reactions with *symbolic*
> names (`Reaction(:decomp, :virgin => (:char, :MMA); ...)`), which `Material`
> resolves to indices for you. Both styles are valid; the numeric style is used
> in the shipped `examples/06_cone_calorimeter.jl`.

---

## 2.3 Step 2 — Define the boundary conditions

The cone calorimeter heats the top face with a radiant flux while that same
face loses heat by re-radiation and convection and lets gas escape. The bottom
face sits on a sample holder and loses a little heat to the surroundings while
remaining gas-tight. Boundary conditions come in two kinds we need here —
**thermal** and **mass** — each specified independently for `:top` and
`:bottom`, then collected into a `BoundaryConditionSet`.

### 2.3.1 Thermal boundary conditions

Thermal BC types **add** with the `+` operator, building a `CombinedThermalBC`
whose flux is the sum of the parts. The top face combines three effects:

```julia
q_external = 0.9813 * 25e3   # incident cone flux [W/m²]: 25 kW/m², radially averaged
h_conv     = 7.2             # convective coefficient [W/(m²·K)]

top_thermal =
    RadiativeFluxBC(q_external, absorptivity = 0.96) +  # incident cone radiation in
    RadiativeBC(ε = 0.96, T_inf = 330.0) +              # re-radiation loss out
    ConvectiveBC(h = h_conv, T_inf = 330.0)             # convective loss out
```

The nominal 25 kW/m² is scaled by 0.9813 for the radial non-uniformity of the
heater's flux over the sample, as the example does.

What each piece does:

- **`RadiativeFluxBC(flux; absorptivity)`** is the *incident* external radiation
  from the cone heater. The absorbed flux is `flux × absorptivity`. If you pass
  `absorptivity = nothing` (the default), the material's effective surface
  absorptivity `a_eff = Σ_j v_j a_j` of the exposed cell is used instead, where
  each component's `a_j` is its own `absorptivity` keyword when set and its
  emissivity `ε_j(T)` otherwise (Kirchhoff's law, so `a_eff = ε_eff` unless a
  component sets one). Either way it tracks composition as the surface chars.
  Where this flux is deposited depends on the `radiation_model` you choose at
  solve time (see §2.6).
- **`RadiativeBC(; ε, T_inf, F)`** is the surface's own **re-radiation loss**,
  `q = ε·σ·(F·T_∞⁴ − T_s⁴)`. With `ε = nothing` it uses the effective
  emissivity; the view factor `F` to the surroundings defaults to `1.0` and
  scales only the irradiation they send, never the emission. Because `T_s`
  exceeds `T_∞` once heated, this term is a loss.

> **Don't confuse the two radiative BCs.** `RadiativeBC` applies the
> *re-radiation loss* (the `T_s⁴` term) using the surface's **own emissivity**
> `ε` — it has **no `absorptivity` field**. `RadiativeFluxBC` applies *incident*
> external radiation scaled by **`absorptivity`** — it has no `T_s⁴` term. The
> example above is correct: `RadiativeFluxBC(... absorptivity = 0.96)` for the
> cone flux in, and `RadiativeBC(ε = 0.96, ...)` for re-radiation out.

- **`ConvectiveBC(; h, T_inf)`** is Newton cooling, `q = h·(T_∞ − T_s)` — also a
  loss once the surface is hot.

The bottom face only loses heat:

```julia
bottom_thermal =
    RadiativeBC(ε = 0.95, T_inf = 307.0) +
    ConvectiveBC(h = 4.0, T_inf = 307.0)
```

Other thermal BCs available (full reference in UG 5 / Technical Reference §12):

| Type | Flux | Notes |
|---|---|---|
| `AdiabaticBC()` | `0` | perfect insulation |
| `HeatFluxBC(q)` | prescribed `q` or `q(t)` | `+` into domain; not subject to absorptivity |
| `ConvectiveBC(; h, T_inf)` | `h(T_∞ − T_s)` | `h`, `T_inf` may be functions of `t` |
| `RadiativeBC(; ε, T_inf, F)` | `ε·σ·(F·T_∞⁴ − T_s⁴)` under `SURFACE_ABSORPTION`; zero at the face under `RADIATIVE_TRANSFER` | re-radiation; `F` scales the surroundings' irradiation only; `ε = nothing` ⇒ `ε_eff` |
| `RadiativeFluxBC(flux; absorptivity)` | `a·flux`, `a` the absorptivity (model-dependent) | incident external radiation |
| `DirichletThermalBC(T)` | enforces `T_s = T` | fixed-temperature face |
| `bc1 + bc2 + …` | sum | `CombinedThermalBC` |

> **Note — surface temperature is solved, not assumed.** In a cell-centred
> finite-volume method the temperature lives at cell *centres*, but the
> radiative loss `σ T_s⁴` is highly nonlinear in the *surface* temperature.
> Pyrolysis.jl therefore solves, at each boundary face, the surface energy
> balance `q_bc(T_s) = k (T_s − T_cell)/d` for the surface temperature `T_s`.
> Gas-bearing faces solve the mass and thermal state jointly when coupled.
> The solved value lands in
> `solution.surface_T`. See UG §5.4 and Technical Reference §12.

### 2.3.2 Mass boundary conditions

Choose one complete species boundary per tag. The top exchanges gas with an
air reservoir; the bottom is sealed. The reservoir supplies pressure,
temperature and mole fractions:

```julia
reservoir = GasReservoir(P=101325., T=330., mole_fractions=(AIR=1.,))
g_film = 0.05 * 101325. * 0.02897 / (8.31446261815324 * 330.)
top_mass = AmbientGasBC(reservoir; film=MassTransferFilm(g_film))
bottom_mass = ImpermeableBC()
```

The finite external mass film uses a superficial conductance in kg/(m² s),
here a transfer velocity of 0.05 m/s times the reservoir density. Flux can
reverse; incoming gas brings its
specified enthalpy. `MassFluxBC` prescribes named outward species fluxes with
incoming temperatures for negative entries. Pressure-gradient and hydraulic
resistance closures also require complete species and thermodynamic data (§5.5).

---

### 2.3.3 Collect into a `BoundaryConditionSet`

The set is tag-keyed: a `NamedTuple` for `thermal` and one for `mass`, each
keyed by the mesh's boundary tags, here `top` and `bottom`. A tag you leave out
is adiabatic (`AdiabaticBC()`) and impermeable (`ImpermeableBC()`).

```julia
bc_set = BoundaryConditionSet(
    thermal = (top = top_thermal, bottom = bottom_thermal),
    mass    = (top = top_mass,    bottom = bottom_mass),
)
```

---

## 2.4 Step 3 — Create the mesh

A 1D finite-volume mesh divides the sample thickness into `n_cells` cells.
`uniform_mesh` is the workhorse; its signature is
`uniform_mesh(L, n_cells; coordinates = Planar(), cross_section = 1.0)`,
where `L` is the domain thickness in metres and `n_cells` is the cell count.

```julia
sample_thickness = 5.8e-3   # 5.8 mm
n_cells          = 72       # → 0.08 mm per cell
T_ambient        = 300.0    # initial / ambient temperature [K]

mesh = uniform_mesh(sample_thickness, n_cells)
```

The mesh holds geometry only: node positions, faces, cells, and the boundary
tags (`:bottom` at `z = 0`, `:top` at `z = L`). It carries no component count
and no initial state; the initial temperature and composition are the
problem's (§2.5). `cross_section` defaults to `1.0` m² — in a 1D planar model
the cross-section is a gauge normalisation (MLR and mass are reported per unit
area), so leaving it at 1.0 is correct and conventional. See UG 6 for when to
change it, and for cylindrical and spherical coordinates.

To refine the mesh near the heated surface (where the reaction front is
steepest), use `stretched_mesh(L, n_cells, stretch; stretch_from = :top)`
instead, with a `stretch` factor above 1.0, or place the nodes yourself with
`line_mesh(z)`. That is optional; a uniform mesh is fine for a
first run.

> **Tip — resolution vs. cost.** 72 cells over 5.8 mm resolves the thermal
> wave and reaction zone comfortably for PMMA. Too few cells smears the surface
> gradient; too many slows the solve, since every step's work grows with the
> cell count. A grid-convergence study is UG §14.3; Technical Reference §18
> describes the convergence studies of the verification suite.

---

## 2.5 Step 4 — Build the problem

`PyrolysisProblem` ties the mesh, material, boundary conditions, initial
conditions, and time span together. Initial conditions are given as
*functions of `z`* (allowing spatially varying profiles), here constant:

```julia
t_final = 1600.0   # simulate 1600 s
ξ_air = background_gas_concentration(pmma, 4, (1210., 0., 0., 0.), T_ambient; P=101325.)

problem = PyrolysisProblem(
    mesh      = mesh,
    material  = pmma,
    bc_set    = bc_set,
    T_initial = z -> T_ambient,                         # uniform 300 K
    ξ_initial = [z -> 1210.0, z -> 0.0, z -> 0.0, z -> ξ_air],      # one closure per component
    tspan     = (0.0, t_final),
    dt_initial = 1e-3,                                  # first step [s]
    output_times = collect(range(0.0, t_final, length = 601)),  # save 601 points
)
```

Argument notes:

- **`T_initial`** — a closure `z -> T`. Defaults to `z -> 300.0` if omitted.
- **`ξ_initial`** — a `Vector` of closures, one per component (`z -> ξⱼ`). If
  omitted, the first solid component defaults to its reference density and the
  rest to zero. A single closure is used for every component.
- **`tspan`** — the `(t_start, t_end)` time window in seconds (required).
- **`dt_initial`** — the integrator's first step (default `1e-4`); the
  adaptive integrator adjusts from there. It is also `solve`'s default `dt`.
- **`output_times`** — the times at which the solution is saved. Fewer points
  means less memory and less reconstruction work after the solve; if left empty,
  11–101 evenly spaced times are generated. The state a solve ends on is always
  saved.

When the problem is set up, `T_initial` and `ξ_initial` are evaluated at the
cell centres, and the concentrations become the component masses of each cell
(`mᵢⱼ = ξⱼ(zᵢ) Vᵢ`), the states the integrator carries.

`PyrolysisProblem` does not choose the *physics modes* (a moving or fixed mesh,
the radiation model, deactivation, the energy state) — those are selected as
options to `solve`, described next, together with what the material implies
(UG 7).

---

## 2.6 Step 5 — Solve

`solve(problem; kwargs...)` integrates the problem forward and returns a
`PyrolysisSolution`. With no options it runs on a fixed mesh, with the incident
flux absorbed at the surface, the `Rodas5P` integrator and the mesh's linear
solver, `StructuredKLU()` on this line. For a cone run we make three deliberate choices: move the mesh
with the receding solid, absorb the cone radiation at the surface, and let cells
deactivate as the sample burns out.

```julia
solution = solve(
    problem;
    dtmin = 1e-14,                          # smallest step [s] (default 1e-12)
    use_ale = true,                         # move the mesh with the solid as it shrinks
    radiation_model = SURFACE_ABSORPTION,   # absorb the cone flux at the surface
    min_thickness = 0.01e-3,                # stop when the sample is < 0.01 mm thick
    deactivation = true,                    # deactivate burned-out cells
    progress = true,                        # show a progress bar
)
```

The first solve in a Julia session compiles the kernels for this problem's
types — its property, reaction, and boundary-condition types — unless a
precompile workload of the package shares them; the time integrator itself comes
compiled with the package. Later solves in the same session reuse the compiled
code, also with other parameter values (UG 15).

### 2.6.1 The options you just used

| Keyword | Default | What it does here |
|---|---|---|
| `abstol` / `reltol` | `1e-8` / `1e-6` | error tolerances: `abstol` is the temperature tolerance [K]; condensed mass rows use initial condensed mass and `threshold`; gas rows and proposed-state pressure errors use `pressure_tolerance` |
| `dtmin` | `1e-12` | smallest step the integrator may take [s] |
| `use_ale` | `false` | moves the mesh with the solid (surface recession); with `false` the condensed phase degrades at constant volume: the porosity rises and the geometry does not recede; `setup` says so, once a session, when a reaction changes the condensed volume |
| `radiation_model` | `SURFACE_ABSORPTION` | absorbs the cone flux at the surface |
| `min_thickness` | `1e-6` | on a moving mesh, ends the solve when the thickness falls below it [m] |
| `deactivation` | `false` | deactivates a cell once its reactive inventory, the mass of the reactions' condensed reactants, falls below `threshold` (default `1e-2`) of its reference (UG 10) |
| `progress` | `false` | progress bar |

With `use_ale = true` and `deactivation = true` on a layer that can burn out
completely (here the char is 0.2 % of the mass, below the threshold), `solve`
also moves the mesh relative to the solid with the equidistribution correction,
which keeps the cells of the vanishing layer thinning together so that the layer
goes in few deactivation events. The threshold, the band of near-threshold cells
that go with a crossing cell, the correction, and the supported envelope are
UG 10's subject.

### 2.6.2 Choosing the radiation model

The cone heater's radiation can be absorbed at the surface or carried through
the solid; for an opaque solid like this deck's PMMA, surface absorption is the
right, fast choice:

| `radiation_model` | Behaviour | Use when |
|---|---|---|
| `SURFACE_ABSORPTION` (default) | A `RadiativeFluxBC` is absorbed *at the surface*, in the surface energy balance, and a `RadiativeBC` exchanges `ε·σ·(F·T_∞⁴ − T_s⁴)` there; component `α` is not read | opaque material (optical thickness ≫ 1) |
| `RADIATIVE_TRANSFER` | Radiation crosses the exposed face at the exposed cell's emissivity and travels through the solid; every cell absorbs and emits at its `α`; the radiative conditions contribute nothing to the surface balance | semi-transparent material (polymers, foams) |

Under `RADIATIVE_TRANSFER` the radiation field is two hemispherical fluxes per
face, toward the back and toward the exposed face, unknowns of the state solved
with it; the exposed face transmits the exposed cell's `ε_eff` in both
directions, so the heater, the surroundings' `F·σ·T_∞⁴` and the solid's own
emission all cross it at one emissivity. The surface temperature Newton solve
still runs and balances conduction, convection and any prescribed flux. The
radiation crossing the faces is reported through `solution.extras.radiation_absorbed`
(entering through the exposed face), `radiation_emitted` (leaving through it) and
`radiation_back` (leaving through the back).

This deck cannot switch as it stands: radiative transfer refuses a diffuse
`RadiativeFluxBC` with its own `absorptivity` and a `RadiativeBC` with its own `ε`,
since the interface's transmissivity is the cell's emissivity both ways. To run it
in depth, give the components their absorption coefficients `α`, drop `absorptivity`
from the heater and `ε` from every `RadiativeBC`, the back's included (or send the
heater in as a beam, `RadiativeFluxBC(q; absorptivity, distribution = Collimated())`,
which may keep its absorptivity), and pass
`radiation_model = RADIATIVE_TRANSFER`. It also needs a planar line. See §5.6 and
Technical Reference §8.

### 2.6.3 Other solve options worth knowing

These are not needed for this run but round out the picture (full reference in
UG 8):

- **`integrator_policy`** (default `default_policy()`, the `Rodas5P` Rosenbrock
  method; `fbdf_policy` and `kencarp4_policy` are the alternatives) — the time
  integrator. Its argument is the sparse linear solver; without one the policy
  takes the mesh's, `StructuredKLU()` on a line, `StructuredUMFPACK()` on a
  fixed mesh of two or three dimensions and `SplitUMFPACK()` on one that moves
  with the solid, and with one (any of the three, or LinearSolve's
  `UMFPACKFactorization()`) it keeps it on every mesh (UG 8.4, UG 11).
- **`energy_state`** (default `:temperature`) — `:enthalpy` integrates each
  cell's enthalpy inventory instead of its temperature.
- **`threshold`** (default `1e-2`) — the deactivation threshold `ε_m`, a fraction
  of each cell's reference inventory, which also scales the mass tolerances
  (UG 10).
- **`saveat`** (default `problem.output_times`), **`dtmax`**, **`maxiters`** —
  saving and step control.
- **`callback`** — a read-only observer of the accepted steps; a
  `ConservationRecorder()` there integrates the boundary mass and energy fluxes
  over each step, and `conservation_audit(solution, recorder)` closes mass and
  energy against the inventories (UG 9, Technical Reference §16).
- The effect of outgassing on convective exchange is a property of each
  `ConvectiveBC` (its `blowing` model, UG §5.2.3), not a solve option.

> **Unknown keywords are rejected.** An unknown keyword is an ordinary Julia
> `MethodError`, so a typo is caught immediately rather than silently ignored.

---

## 2.7 The solution object

`solve` returns a `PyrolysisSolution`. Its fields are concretely typed; a typed
`extras` NamedTuple holds the secondary series. The fields you will use most:

| Field | Type / shape | Meaning |
|---|---|---|
| `solution.t` | `Vector{Float64}` | saved times [s] |
| `solution.T` | `Matrix{Float64}` `(n_cells, n_times)` | cell temperatures [K], `NaN` in a deactivated cell |
| `solution.ξ` | `Array{Float64,3}` `(NC, n_cells, n_times)` | concentrations [kg/m³], `NaN` in a deactivated cell |
| `solution.m` | `Array{Float64,3}` `(NC, n_cells, n_times)` | component masses per cell [kg], zero in a deactivated cell |
| `solution.z` | `Matrix{Float64}` `(n_nodes, n_times)` | node positions [m] on a moving mesh (`0×0` on a fixed one), `NaN` beyond the outermost live node |
| `solution.cell_centers` | `Matrix{Float64}` `(n_cells, n_times)` | cell-centre positions [m], `NaN` in a deactivated cell |
| `solution.surface_T` | `Vector{Float64}` | solved surface temperature per time [K] |
| `solution.mass_loss_rate` | `Vector{Float64}` | mass leaving through every boundary face, per unit current area of the top face [kg/(m²·s)] |
| `solution.retcode` | `Symbol` | integrator status (`:Success`, `:Terminated`, `:Failure`, …) |
| `solution.outcome` | `Symbol` | which event of the solve ended it (burnout, the thickness stop, …) or what its domain test was rejecting when it stopped; `:none` otherwise |
| `solution.events` | `Vector` | the deactivation events, in order |
| `solution.statistics` | `SolverStatistics` | accepted and rejected steps, Jacobians, deactivation invocations, … |
| `solution.solve_time` | `Float64` | wall-clock solve time [s] |

The `extras` NamedTuple adds (among others) the surface heat-flux breakdown,
the live inventories, and these series central to cone analysis:

| `solution.extras.…` | Meaning |
|---|---|
| `gas_generation_rate` | gas produced by the reactions of the live cells, per initial area [kg/(m²·s)] |
| `back_temperature` | back-face (`z = 0`) temperature [K] |
| `total_mass` | remaining sample mass per initial area [kg/m²] |
| `thickness_history` | current sample thickness [m] |
| `MLR_gauge` | mass-loss rate per *initial* area [kg/(m²·s)] |
| `live_cells` | number of live cells |
| `deactivation_times` | the time of every deactivation, one entry per cell [s] |

The surface series (`surface_T`, `mass_loss_rate`, the surface heat fluxes and
the per-area normalisation of `extras`) read the faces tagged `:top`, and the
back series (`back_temperature`, `back_heat_flux`) the faces tagged `:bottom`;
`solve(problem; surface = …, back = …)` names other tags, and
`solution.surface` and `solution.back` hold the tags a solution used (§9.2).

Always check how the solve ended first:

```julia
println("retcode  = ", solution.retcode)     # Success: the solve reached t_final
println("outcome  = ", solution.outcome)     # none: neither burnout nor min_thickness ended it
println("solve t  = ", round(solution.solve_time, digits = 2), " s")
println("saved    = ", length(solution.t), " time points")
```

This run reaches `t_final = 1600 s` with `retcode = :Success` and outcome
`:none`: the sample has lost 92.7 % of its mass and 0.42 mm of it remain. The
combinations you can meet are:

| `retcode` | `outcome` | Meaning | `succeeded` | `completed` |
|---|---|---|---|---|
| `:Success` | `:none` | reached the end of `tspan` | true | true |
| `:Terminated` | `:burned_out` | the last cell deactivated | true | false |
| `:Terminated` | `:min_thickness` | the thickness fell below `min_thickness` | true | false |
| `:Terminated` | `:interior` | a cell below the threshold lies beneath live cells it cannot leave through, a cavity; the solve warns and ends | false | false |
| `:Failure` | — | the integrator gave up, or an event left an inadmissible state (with a warning) | false | false |

`succeeded(solution)` and `completed(solution)` read these for you (UG 9). Run
this deck to 2400 s and the layer burns out: in our run the cells deactivated in
two events, at about 1040 s and 1935 s. The char, 0.2 % of the initial mass,
collects in the last live cell, which keeps more than 1 % of its own initial
condensed mass and so stays live, 0.012 mm thick: that solve also ends with
`:Success`.

### 2.7.1 MLR vs. gas-generation rate (a common gotcha)

There are two related "mass-loss" quantities and they are *not* identical:

- **`solution.mass_loss_rate`** — the actual gas mass flux leaving the sample,
  per current cross-sectional area [kg/(m²·s)]. It counts both faces; with the
  usual impermeable holder the bottom term is zero, so this is the surface
  MLR. (The strictly top-face flux is `solution.extras.surface_mass_flux`.)
- **`solution.extras.gas_generation_rate`** — the gas the reactions produce,
  integrated over the live cells, per *initial* area. It is a convenient proxy
  for MLR and is what the shipped cone example plots, but it leads the surface
  flux slightly because gas takes time to escape.

For a typical cone-calorimeter run with a **fixed** cross-sectional area (no
lateral shrinkage), `A(t) = A₀` always, so `mass_loss_rate` and `MLR_gauge` are
identical and the distinction is moot. The distinction becomes important only if
you give the material a **lateral-shrinkage law** (`lateral_shrinkage_law`,
which needs `use_ale = true`), where `A(t)` shrinks over time: `MLR_gauge` then
re-normalises the surface flux by `A(t)/A₀`, making it directly comparable to
standard cone-calorimeter data reported per *original* specimen area. For this
fixed-area run, `mass_loss_rate` and `MLR_gauge` coincide.

---

## 2.8 Step 6 — Extract surface temperature and mass-loss rate

Everything you need is already on the solution object. The simplest extraction
is direct field access:

```julia
times     = solution.t
T_surface = solution.surface_T                           # [K]
T_back    = solution.extras.back_temperature             # [K]
mlr       = solution.mass_loss_rate .* 1000              # [g/(m²·s)]
gen_rate  = solution.extras.gas_generation_rate .* 1000  # [g/(m²·s)] proxy
total_m   = solution.extras.total_mass                   # [kg/m²]

println("peak surface T = ", round(maximum(T_surface), digits = 1), " K")
println("peak MLR       = ", round(maximum(mlr), digits = 2), " g/(m²·s)")
println("mass lost      = ",
        round((1 - total_m[end] / total_m[1]) * 100, digits = 1), " %")
```

For this deck the peak surface temperature is 672.4 K, the peak MLR
5.49 g/(m²·s), and the mass lost 92.7 % (values from a run of this script).
The surface series read `NaN` once no live cell borders the surface, so take
`maximum(filter(isfinite, T_surface))` on a run that burns out completely.

To pull a quantity at a particular time, find the nearest saved index and read
the field:

```julia
i600 = argmin(abs.(times .- 600.0))                  # index nearest t = 600 s
println("at t ≈ 600 s:  T_s = ", round(T_surface[i600], digits = 1), " K,",
        "  MLR = ", round(mlr[i600], digits = 2), " g/(m²·s)")
```

(672.2 K and 5.47 g/(m²·s), with 4.22 mm of the sample left.)

### 2.8.1 Temperature profiles through the depth

`solution.T[:, i]` is the temperature of every cell at saved time index `i`
(bottom cell first, surface cell last). On a moving mesh the cells move with the
solid, so read their positions at the same time:

```julia
i = argmin(abs.(times .- 120.0))
T_profile = solution.T[:, i]                       # [K], one value per cell
z_cells   = solution.cell_centers[:, i]   # [m], the cell centres at that time
```

A deactivated cell reads `NaN` in both arrays. The node positions are
`solution.z[:, i]` (`get_profile(solution, :z, i)`), and the current thickness
is `solution.extras.thickness_history[i]`.

### 2.8.2 Convenience accessors

The solution is read by field; a few accessors, exported with the package, do
more than that:

| Accessor | Returns |
|---|---|
| `get_profile(sol, field, i)` | the field `:T`, `:ξ`, `:ξj`, `:m`, `:mj` or `:z` at saved index `i` |
| `sol(t)` | the fields `(; t, T, ξ, m, z, cell_centers)` at any `t` in the span |
| `interior_events(sol)` | the events whose cell left from under spent cells (§10.7) |

```julia
T_at_step = get_profile(solution, :T, i600)   # the same as solution.T[:, i600]
fields    = solution(333.0)                   # the fields at t = 333 s, between saved times
fields.T                                      # cell temperatures [K]
```

`solution(t)` reconstructs the fields from the integrator's interpolant between
the saved states; it refuses a `t` inside a saved interval that a deactivation
event separates, since the interpolant there is not the trajectory (UG 9). For
everyday use, direct field access (`solution.T`, `solution.surface_T`, …) is the
simplest path.

---

## 2.9 Step 7 — Plot the results

![Actual tutorial solution: surface and back temperatures, boundary mass-loss rate compared with gas generation, and profiles plotted at current cell centres.](assets/figures/08_quickstart.svg)

**Figure 8. Results of the complete tutorial in §2.10.** The 72-cell moving-mesh solve reaches 1,600 s successfully at an incident flux of 24.5325 kW/m². The solid green trace is the actual `solution.mass_loss_rate`; the dashed gas-generation trace is a reaction-rate proxy and can differ because gas is stored before it escapes. Both are displayed in g/(m²·s); this deck has constant cross section. Profiles use `solution.cell_centers[:, k]` at each saved time, and dots mark the current exposed-face temperature and position. The peak actual MLR is approximately 5.49 g/(m²·s). The editable Julia generator and the underlying CSV data are described in the Development page.

With `Plots` loaded, the package's recipe gives you quick standard views off the
solution directly:

```julia
using Plots

plot(solution)                      # surface-temperature trace (the default)
plot(solution; kind = :mlr)         # mass-loss-rate curve [kg/(m²·s)]
plot(solution; kind = :heatmap)     # T(cell, t) field as a heatmap
```

The recognised `kind` values are `:surface_T` (default), `:mlr`, and `:heatmap`
(time against cell index); any other value raises an informative error.

For a publication-style multi-panel figure you build the series yourself from the
fields. A typical cone summary — an MLR/gas-generation proxy, the surface and
back temperatures, and temperature profiles at several times:

```julia
# Panel 1: gas-generation-rate proxy for HRR/MLR
p1 = plot(times, gen_rate;
    xlabel = "Time [s]", ylabel = "Gas generation [g/(m²·s)]",
    title = "Gas generation (MLR proxy)", lw = 2, label = "Pyrolysis.jl")

# Panel 2: surface and back temperatures
p2 = plot(times, T_surface;
    xlabel = "Time [s]", ylabel = "Temperature [K]",
    title = "Surface & back temperature", lw = 2, label = "Surface (z = L)")
plot!(p2, times, T_back; lw = 2, label = "Back (z = 0)")

# Panel 3: through-thickness temperature profiles at selected times
p3 = plot(xlabel = "z [mm] (0 = back face)", ylabel = "Temperature [K]",
          title = "Temperature profiles")
for t_target in (30, 120, 300, 600, 1200)
    k = argmin(abs.(times .- t_target))
    z_k  = solution.cell_centers[:, k]
    live = .!isnan.(z_k)                             # deactivated cells read NaN
    count(live) > 1 || continue                      # skip if one live cell remains
    plot!(p3, z_k[live] .* 1000, solution.T[live, k];
          lw = 1.5, label = "t = $(round(Int, times[k])) s")
end

fig = plot(p1, p2, p3; layout = (1, 3), size = (1200, 380))
savefig(fig, "cone_quickstart.png")
```

> **Note — true HRR needs a combustion-efficiency factor.** The cone HRR is
> usually `HRR = MLR × Δh_c,eff`, where the effective heat of combustion
> `Δh_c,eff` is the complete heat of combustion times the combustion
> efficiency. Pyrolysis.jl is a *condensed-phase* solver and outputs the
> mass-loss rate (and a gas-generation proxy); it does not model the gas-phase
> flame, so multiply by your `Δh_c,eff` to get an HRR estimate. See Technical
> Reference §1 for the scope boundary.

---

## 2.10 Complete script

The full tutorial in one runnable block uses the same material and atmospheric
exchange as `examples/06_cone_calorimeter.jl`. The example adds a ThermaKin
overlay and a longer analysis of the results.

```julia
using Pyrolysis
using Plots

# ---- Step 1: material -------------------------------------------------------
pmma_cp = CallableProperty(
    T -> T < 378.0 ? (-2290.0 + 11.2 * max(T, 300.0)) : (1040.0 + 3.08 * T),
)
pmma_k = CallableProperty(T -> T < 378.0 ? 0.15 : (0.34 - 3.9e-4 * min(T, 700.0)))

virgin = SolidComponent(:virgin, ρ = 1210.0, φ=.01, c = pmma_cp, k = pmma_k, ε = 0.96, α = 1.47,
                        λ = 1e-5)
char   = SolidComponent(:char,   ρ = 1210.0, φ=.01, c = pmma_cp, k = pmma_k, ε = 0.96, α = 1.47,
                        λ = 1e-5)
mma    = GaseousComponent(:MMA, M = 0.10012, c = 1500.0, k = 0.02)
air    = GaseousComponent(:AIR, M = 0.02897, c = 1006.0, k = 0.026)

decomp = Reaction(:decomposition, 1 => (2, 3);
                  A = 1.5e14, E = 2.03e5, h = 820e3, n = 1.0, yields = (0.002, 0.998))

pmma = Material(
    name = :PMMA,
    components = (virgin, char, mma, air),
    reactions  = (decomp,),
    mixing = MaterialMixing(k = MixingSpec(WEIGHTED, 0.5), λ = MixingSpec(PARALLEL)),
)

# ---- Step 2: boundary conditions -------------------------------------------
q_external = 0.9813 * 25e3
h_conv     = 7.2
T_ambient  = 300.0

top_thermal =
    RadiativeFluxBC(q_external, absorptivity = 0.96) +
    RadiativeBC(ε = 0.96, T_inf = 330.0) +
    ConvectiveBC(h = h_conv, T_inf = 330.0)
bottom_thermal =
    RadiativeBC(ε = 0.95, T_inf = 307.0) +
    ConvectiveBC(h = 4.0, T_inf = 307.0)

reservoir   = GasReservoir(P=101325., T=330., mole_fractions=(AIR=1.,))
g_film      = 0.05 * 101325. * 0.02897 / (8.31446261815324 * 330.)
top_mass    = AmbientGasBC(reservoir; film=MassTransferFilm(g_film))
bottom_mass = ImpermeableBC()

bc_set = BoundaryConditionSet(
    thermal = (top = top_thermal, bottom = bottom_thermal),
    mass    = (top = top_mass,    bottom = bottom_mass),
)

# ---- Step 3: mesh -----------------------------------------------------------
sample_thickness = 5.8e-3
n_cells          = 72
mesh = uniform_mesh(sample_thickness, n_cells)

# ---- Step 4: problem --------------------------------------------------------
t_final = 1600.0
ξ_air = background_gas_concentration(pmma, 4, (1210., 0., 0., 0.), T_ambient; P=101325.)
problem = PyrolysisProblem(
    mesh = mesh, material = pmma, bc_set = bc_set,
    T_initial = z -> T_ambient,
    ξ_initial = [z -> 1210.0, z -> 0.0, z -> 0.0, z -> ξ_air],
    tspan = (0.0, t_final),
    dt_initial = 1e-3,
    output_times = collect(range(0.0, t_final, length = 601)),
)

# ---- Step 5: solve ----------------------------------------------------------
solution = solve(problem;
    dtmin = 1e-14,
    use_ale = true,
    radiation_model = SURFACE_ABSORPTION,
    min_thickness = 0.01e-3,
    deactivation = true,
    progress = true,
)

# ---- Step 6: extract --------------------------------------------------------
times     = solution.t
T_surface = solution.surface_T
mlr       = solution.mass_loss_rate .* 1000
gen_rate  = solution.extras.gas_generation_rate .* 1000
println("retcode = ", solution.retcode, ", outcome = ", solution.outcome)
println("peak T_s = ", round(maximum(T_surface), digits = 1), " K")
println("peak MLR = ", round(maximum(mlr), digits = 2), " g/(m²·s)")

# ---- Step 7: plot -----------------------------------------------------------
plot(solution; kind = :mlr)
```

---

## 2.11 What to do next

- **Switch to radiative transfer.** Set `radiation_model = RADIATIVE_TRANSFER`
  (the solids already carry `α = 1.47` m²/kg) to model a semi-transparent
  polymer, after dropping `absorptivity` from the `RadiativeFluxBC` and `ε` from
  the `RadiativeBC` members (§2.6.2). Compare the surface-temperature trace to the
  surface-absorption run above. (Technical Reference §8.)
- **Add pressure-driven transport.** Give a component a permeability `κ > 0` to
  switch the solver into lumped gas transport mode for pressure-treated wood or charring
  systems. (UG 7; Technical Reference §9.)
- **Vary the cone flux.** Replace the scalar `q_external` with a function of
  time, `RadiativeFluxBC(t -> ramp(t), absorptivity = 0.96)`; the solver
  re-samples the flux at every right-hand-side evaluation.
- **Run to burnout.** Extend `t_final` and read `solution.events`,
  `solution.extras.live_cells` and `solution.outcome`; UG 10 explains the
  threshold, the band, the mesh correction, and the envelope in which burnout is
  verified.
- **Sweep parameters.** Use `parameter_sweep` to run a grid of heat fluxes or
  kinetic parameters (UG 12), or finite differences of the same solves to
  estimate derivatives of an output with respect to `A`, `E`, `h`, or material
  properties (UG 13).
- **Audit the conservation.** Re-run with `rec = ConservationRecorder()` passed
  as `callback = rec`, then call `conservation_audit(solution, rec)` for the
  mass and energy closures over the solve (UG 9; Technical Reference §16).

You now have the full pipeline — material, boundary conditions, mesh, problem,
solve, solution — and can recombine these pieces for any of the worked cases in
UG 14.

---

# 3. Defining Materials, Components, and Properties

A `Material` is the physical heart of every Pyrolysis.jl simulation: it bundles the
condensed-phase and gaseous **components** that make up your sample, the
**reactions** that convert them into one another, the **property functions** that
give each component its temperature- (and optionally composition-) dependent
thermophysical behaviour, and the **mixing rules** that homogenize those component
properties into the effective bulk properties the solver actually integrates. This
chapter shows how to build each of these pieces with the real constructors, what
every field and default means, and how to assemble and validate a complete
material. The physics and derivations behind these objects live in the Technical
Reference (see Technical Reference §4 *Materials & Property Functions* and §5
*Effective Properties & Mixing Rules*); here the focus is on *how to specify* them
correctly.

Throughout, the spatial coordinate is `z` (through-thickness): `z = 0` is the
bottom/substrate, `z = L` is the top/exposed surface (see Technical Reference §1).
Composition is specified and reported as the **mass concentration** `ξ_j`
in kg·m⁻³; the integrator stores component cell masses `m_j` and derives
`ξ_j = m_j/V`. All inputs are SI: densities in kg·m⁻³, heat capacities in
J·kg⁻¹·K⁻¹, conductivities in W·m⁻¹·K⁻¹, activation energies in J·mol⁻¹.

---

## 3.1 Overview: the component → material hierarchy

The build order is always the same:

1. **Components** (`SolidComponent`, `LiquidComponent`, `GaseousComponent`) — each
   carries its phase as a *type*, so the solver dispatches on phase at compile
   time. Solids and liquids form the matrix; gases flow through it.
2. **Property functions** — every per-component thermophysical property (`ρ`, `c`,
   `k`, `λ`, `κ`, intrinsic density) is a callable of temperature. You may pass a
   bare number, a `(a, b)` tuple, a function, or an explicit property-function
   object; the constructors convert for you.
3. **Reactions** (`Reaction`) — single-reactant Arrhenius decomposition steps with
   product yields, activation energy, and heat of reaction. Components may be
   referenced by **symbol** (resolved automatically) or by integer index.
4. **Mixing rules** (`MixingSpec`, `MaterialMixing`) — pick how component thermal
   conductivity `k`, gas-transfer coefficient `λ`, and permeability `κ` are
   homogenized.
5. **Material** (`Material`) — the assembled object, validated together with the
   rest of the problem by `solve` (see §3.7).

A minimal end-to-end example (one solid, one gas, one reaction) appears in the
package's top-level docstring and in Chapter 2; this chapter expands every option.

> **A note on what is exported.** `using Pyrolysis` brings the *constructors* into
> scope: `SolidComponent`, `LiquidComponent`, `GaseousComponent`, `Material`,
> `Reaction`, `DepletionLimiter`, `VapourPressureLimit`, all property-function types, the `MixingRule` enum
> values, `MixingSpec`, and `MaterialMixing`. The various **helper and inspection
> functions** used in this chapter are *not* part of the curated top-level surface,
> so you reach them by qualifying through the submodule that defines them. This works
> the same way whether or not the function is exported from that submodule — Julia's
> `Module.name` syntax resolves any name defined in the module:
>
> - From the `Materials` submodule: `Pyrolysis.Materials.n_components`,
>   `Pyrolysis.Materials.n_reactions`, `Pyrolysis.Materials.dry_gas_flags`.
> - From the `Properties` submodule: the effective-property functions
>   (`Pyrolysis.Properties.effective_conductivity`,
>   `mixture_emissivity`, `mixture_absorptivity`, `effective_permeability`,
>   `skeletal_volume_fraction`, …; §3.5.4).
> - From the `Physics` submodule: `reaction_rate` and `one_sided_factor`
>   (Chapter 4).
>
> For convenience you may `using Pyrolysis.Internal`, which re-exports the union of
> every submodule's *exports* and so brings the exported helpers
> (`n_components`, `dry_gas_flags`, …) into scope
> unqualified. `Internal` is not the stable public surface; prefer qualified
> access in production code. Material validation happens at the problem level:
> build a `PyrolysisProblem` and `solve` validates it; see §3.7.

---

## 3.2 Defining components

### 3.2.1 `SolidComponent`

```julia
virgin = SolidComponent(:virgin; ρ=530., ρ_intrinsic=1500.,
    c=(1500.,1.), k=.12, ε=.88, λ=2e-5, κ=1e-15)
char = SolidComponent(:char; ρ=150., ρ_intrinsic=1950.,
    c=1000., k=.10, ε=.95, α=5., λ=2e-5, κ=1e-12)
```

Bulk density `ρ`, heat capacity `c` and conductivity `k` are required.
The constructor's `ρ` is the component's apparent density, its own pores
included: the concentration at which it fills a cell alone. Set its amount in a
mixture through `ξ_initial` (§5.10). An FDS component density `ρ_{s,j}`
corresponds to that concentration, while FDS's material density property
is a separate input (§1.3; Technical Reference §4.8.3).

Every solid is part of the gas-transport matrix, so under `LumpedTransfer` it
requires explicit superficial transfer `λ`. Zero `λ` closes wall transfer independently of `κ`; zero permeability closes
Darcy flow. Neither coefficient is inferred from gas loading.

`k`, `κ` and `λ` may take one value per material axis, `PerAxis(a₁, a₂, a₃)`, for
a material whose conductivity and permeability depend on the direction, as wood's do
along and across the grain; a line then declares the axis it runs along, and on a
mesh of two or three dimensions the problem gives the frame of the material's axes,
its `orientation`, under which the conductivity, the permeability and the transfer
coefficient each keep their three values, mixed axis by axis (§3.3.4, §6.8.5). Every
other property takes one value.

`ε` accepts a temperature law; `absorptivity` sets a constant incident-radiation
absorptivity, with `nothing` applying Kirchhoff's relation. `α` is the mass-based
absorption coefficient of radiative transfer in the solid, read only under
`RADIATIVE_TRANSFER`, where every cell absorbs and emits at `Σ ξ_j α_j`. Under
radiative transfer a component's `absorptivity` applies to a collimated or cone
heater only, and a diffuse heater on such a material is refused (§5.6).

Bulk density `ρ` sets the volume a condensed component holds: its bulk
occupancy `ξ/ρ` drives the volume-change law and weights conductivity,
emissivity and absorptivity. Specify intrinsic density or pure-phase porosity
to describe its skeletal volume. Full signatures and units are in §16.2.1.

On a moving mesh `ρ` must be a number: a solid or liquid whose `ρ` is a law of
temperature is refused there, since the strain rate carries no thermal
dilation (Technical Reference §10.1.1). A fixed mesh accepts one. A char's `ρ`
sets the residue thickness: produced with yield `y` from a virgin of density
`ρ_v`, a char whose measured thickness is the fraction `f_c` of the virgin's at
the heat flux of interest has `ρ = y ρ_v / f_c`. A char conductivity fitted with
the model belongs to that density (Technical Reference §10.2).

Conductivities are *apparent*: `k` is the conductivity of the component as a
porous bulk at its own porosity, pore gas included, and a gas component's `k` is
never mixed in while any condensed matrix remains (Technical Reference §5.5).
Give a char the conductivity measured on char, not on carbon; give a wood its dry
conductivity when moisture is a separate component, since the moisture conducts
by its own volume share; and where radiation crosses the pores or passes through
a semi-transparent solid, put it into `k` as a `T^3` term,
`k = k₀(T) + 16 n² σ T³ / (3 β)`, rather than into a constant chosen at one
temperature. That term is for `SURFACE_ABSORPTION`. Under `RADIATIVE_TRANSFER` the
solid's radiation travels through the radiation rows at the components' `α`, so `k`
is the conductive part: do not also add a Rosseland term for that band, and nothing
is subtracted for you. Radiation across pores smaller than a cell, as in a char,
is not resolved by the rows and stays in `k` (Technical Reference §5.5, §8.6). Heat capacities `c` are sensible: reaction and latent heats go into
the reactions and phase changes, and a `c` law must stay physical over the temperatures a solve
reaches, so continue a fit beyond its measured window at its low-temperature
slope or hold it constant (Technical Reference §5.4).

---

### 3.2.2 `LiquidComponent`

Liquids have the condensed component fields. Their defaults are `ε=.95`,
`κ=0` and `λ=nothing`. A liquid moves with the skeleton like a solid: it holds
the volume `ξ/ρ` in the volume-change law and conducts and emits by its volume
share. It is part of the gas-transport matrix only if it declares `λ` or a
nonzero `κ`, and then needs explicit `λ` under `LumpedTransfer`.

```julia
moisture = LiquidComponent(:moisture; ρ=1000., c=4180., k=.60)
melt = LiquidComponent(:melt; ρ=900., φ=.02, c=2000., k=.2,
                       λ=1e-6, κ=0.)
```

Bound moisture declares neither, so it carries no matrix transport weight; it
shrinks the wood as it dries, conducts and emits by its volume share, occupies
skeletal volume and stores heat. It leaves and returns through a phase change
(§4.14), which evaporates it into its vapour and condenses or resorbs the vapour
toward sorption equilibrium. The melt declares `λ`, so it joins the
transport matrix and its `λ` enters the gas-transfer mixture. The initialized
sum of all condensed skeletal volumes must leave resolved positive gas pore
volume.

Bound water swells wood by about its own volume, so the dry wood and its water
share the cell: their bulk occupancies sum to one. With `ρ` the wood's oven-dry
density (oven-dry mass over oven-dry volume), `ρ_w` the water's and `MC` the
dry-basis moisture content, initialize

```julia
ξ_wood  = ρ / (1 + MC * ρ / ρ_w)
ξ_water = MC * ξ_wood
```

and give the pore vapour its equilibrium with the water, the air making up the rest
of the pressure (§4.14):

```julia
ξc    = (ξ_wood, ξ_water, 0.0, 0.0)            # wood, water, vapour, air
ξ_v   = equilibrium_vapour_concentration(material, ξc, T₀)
p_v   = equilibrium_vapour_pressure(material, ξc, T₀)
ξ_air = background_gas_concentration(material, :air, ξc, T₀; P = 101325.0 - p_v)
```

Setting `ξ_wood = ρ` and adding the water on top overfills the cell: the slab
holds more mass than its thickness admits, and it dries to a wood denser than
`ρ`. On a moving mesh `setup` warns when the condensed occupancies `Σ ξ_j/ρ_j`
of a cell depart from one by more than `1e-3` and some reaction changes the
condensed volume.

A liquid is a bound liquid: it holds its own volume, as bound water does below
the fibre saturation point (a dry-basis moisture content of about 0.3). Above
it, free water fills existing pores and shrinks nothing as it leaves, so the
model overstates drying shrinkage there, and vapour that condenses above the
isotherm's capacity swells a moving mesh.

The moisture model has these limits. Below fibre saturation it is tested by the
moist-wood suites as far as they go: the temperatures of drying wood, the cold-side
plateau, the water lost along the grain, the back-face shoulder of thin treated-pine disks
at one flux, and the pore pressure while the water leaves wet cubes, within a factor of two.
Across the grain the water lost
falls short, consistent with the water the end grain of the test blocks carries; the model
builds a moisture bank that the sliced profiles do not show and that is smaller than a
resistive record shows; and no single transfer coefficient, or pair of transfer
coefficient and permeability, matches all the measurements of one case together (Technical
Reference §18.6.3). Above fibre saturation
free water evaporates and condenses at the saturation pressure but has no
capillary flow. One isotherm serves sorption and desorption, with no hysteresis.

---

### 3.2.3 `GaseousComponent`

```julia
air = GaseousComponent(:air; M=0.02897, c=1006., k=0.026)
product = GaseousComponent(:product; M=0.044, c=1200., k=0.03)
```

`M` is a positive molar mass [kg/mol]. Heat capacity `c`, conductivity `k`,
emissivity `ε` and absorption `α` have their usual property-law
meaning. Gases carry no matrix `λ` or `κ`. `LumpedTransfer` uses coefficients
on the condensed matrix; `DustyGas` derives gas-specific Knudsen transport
from molar mass and pore geometry. Gas loading does not enter matrix transport
weights or the volume-change law. Bulk concentration is stored per total cell volume;
the central pore EOS divides by skeletal porosity to obtain intrinsic density.

---

### 3.2.4 Bulk and intrinsic density, pore volume

The condensed bulk density `ρ` defines volume-change and mixing data. The
intrinsic density `ρ_intrinsic` defines skeletal occupancy. For constant bulk
density, `φ` is a convenient alternative: `ρ_intrinsic=ρ/(1-φ)`.

```julia
matrix = SolidComponent(:matrix; ρ=500., ρ_intrinsic=1500.,
    c=1500., k=.2, λ=1e-5, κ=1e-14)
```

For the actual initialized composition, pore volume is
`φ = 1 - sum(ξ[j]/ρ_intrinsic[j](T) for condensed j)`. It must be resolved and
positive in every gas-bearing cell, even for sealed gas and zero permeability;
a cell whose region holds no gas (§7.1.4) has no pore state and no such
requirement. A missing intrinsic density defaults to bulk density; a partially filled cell
can therefore still be admissible. A name search cannot determine admissibility.
A liquid outside the transport matrix still counts in skeletal occupancy.
For dense melts, an explicit nominal pore volume requires joint porosity,
mesh and tolerance qualification (§7.5); the numerical divisor floor is not a
physical porosity choice.

---

### 3.2.5 Inspecting a component

Phase predicates and accessors dispatch statically on the component type:

```julia
is_solid(virgin)        # true
is_gas(gas)             # true
is_liquid(moisture)     # true
phase(virgin)           # SOLID  (a Phase enum value)
molar_mass(gas)         # 0.044  (0.0 for solids/liquids)

# Density / property accessors (qualify through Materials):
virgin.density(300.0)                                     # bulk ρ at T (property field)
Pyrolysis.Materials.get_intrinsic_density(porous, 300.0)  # skeletal ρ
Pyrolysis.Materials.get_permeability(char, 500.0)         # κ at T (0 for gases)
Pyrolysis.Materials.get_emissivity(char, 800.0)           # ε_j(T)
Pyrolysis.Materials.get_absorptivity(char, 800.0)         # a_j: absorptivity, else ε_j(T)
```

---

## 3.3 Property functions

Every per-component thermophysical property is an `AbstractPropertyFunction`: a
callable `p(T)` (and, for some, `p(T, ξ)`). You rarely construct these directly —
the component constructors call `to_property` on whatever you pass — but knowing the
types lets you express any temperature dependence you need.

### 3.3.1 Shorthand conversions (`to_property`)

`to_property` (internal: `Pyrolysis.Materials.to_property`) maps convenient inputs to
property objects, and the component/reaction constructors apply it automatically to
`ρ`, `c`, `k`, `λ`, `κ`, `ρ_intrinsic`, and `h`:

| You pass | You get | Meaning |
|---|---|---|
| a `Real` number, e.g. `0.21` | `ConstantProperty(0.21)` | constant in `T` |
| a 2-tuple `(a, b)` | `LinearProperty(a, b)` | `a + b·T` |
| a 1-arg function `T -> …` | `CallableProperty` | arbitrary `f(T)` |
| an `AbstractPropertyFunction` | passes through unchanged | explicit object |

So `k = 0.21`, `k = (0.20, 1e-4)`, `k = T -> 0.20 + 1e-4*T`, and
`k = LinearProperty(0.20, 1e-4)` are four equivalent ways to specify a conductivity.

### 3.3.2 The property-function types

All are exported by `using Pyrolysis`.

**`ConstantProperty(value)`** — `p(T) = value`.

```julia
k = ConstantProperty(0.21)
```

**`LinearProperty(a, b)`** — `p(T) = a + b·T`. Equivalent to the `(a, b)` shorthand.

```julia
cp = LinearProperty(1420.0, 2.5)   # cp(T) = 1420 + 2.5·T
```

**`PolynomialProperty(coeffs::NTuple)`** — `p(T) = c₀ + c₁T + c₂T² + …`, evaluated
with `evalpoly` (numerically stable, Horner form). Pass the coefficients
low-order-first as a tuple:

```julia
cp = PolynomialProperty((1000.0, 2.0, 0.001))   # 1000 + 2T + 0.001T²
cp(300.0)   # = 1690.0
```

**`SutherlandProperty(μ_ref, T_ref, S)`** — Sutherland's law
`μ_ref (T/T_ref)^{3/2} (T_ref + S)/(T + S)`; `SutherlandProperty()` is air
(1.716e-5 Pa·s at 273.15 K, `S = 110.4` K, so `μ(300 K) ≈ 1.846e-5` Pa·s), the
default pore-gas viscosity of a `Material` (§3.6.1).

**`ArrheniusProperty(A, E)`** — `p(T) = A · exp(−E / (R_g·T))`, `E` in
J·mol⁻¹. Mostly used for rate-constant-shaped properties; reaction kinetics
themselves are specified on the `Reaction` (§3.4), not as an `ArrheniusProperty`.

```julia
p = ArrheniusProperty(8.5e12, 188e3)
```

**`TableProperty(temperatures, values)`** — tabulated `(Tᵢ, vᵢ)` with linear
interpolation. Both arguments are tuples; **temperatures must be strictly
increasing** (the constructor errors otherwise). Queries outside the table
**extrapolate flat** (clamp to the nearest endpoint value). A binary search is used
for tables with more than 8 entries.

```julia
k = TableProperty((300.0, 400.0, 500.0), (0.20, 0.22, 0.25))
k(350.0)   # = 0.21  (linear interpolation between 0.20 and 0.22)
k(250.0)   # = 0.20  (flat extrapolation below the table)
```

**`CallableProperty(func)`** — wraps any `f(T) -> value`. Use for closed-form
dependences not covered by the other types:

```julia
k = CallableProperty(T -> 0.10 + 3.0e-4 * (T - 300.0))
```

**`StateDependentProperty(func)`** — a property that depends on both temperature and
the full cell concentration vector, `f(T, ξ) -> value`. This is the mechanism for
**composition-dependent heats of reaction**, such as a pyrolysis heat that changes
as the char forms. (The heat of a liquid's evaporation and sorption is not one of
these: it belongs to the liquid's phase change, §4.14.)

```julia
# A pyrolysis heat that switches from h₁ to h₂ once the wood has lost the mass
# fraction x_s; ξ is the full mass-concentration tuple, so you index the wood yourself.
WOOD_IDX, ρ_dry, γ = 1, 430.0, 0.25            # wood index, oven-dry density, char yield
h₁, h₂, x_s = 400e3, -200e3, 0.40
heat_pyrolysis = StateDependentProperty((T, ξ) -> begin
    x = (1 - γ) * (1 - ξ[WOOD_IDX] / ρ_dry)    # mass lost per kg of dry wood
    s = 0.5 * (1 + tanh((x - x_s) / 0.01))
    (1 - γ) * ((1 - s) * h₁ + s * h₂)          # [J/kg], h > 0 endothermic
end)
```

A `StateDependentProperty` **must** be called with state: `p(T, ξ)`. Calling it with
only `T` raises an error. When used as a reaction heat, the kinetics evaluation
passes `ξ` automatically. See §3.4.5 and Technical Reference §6.6.

### 3.3.3 Derivatives (for the implicit Jacobian)

You never supply derivatives. The Jacobian is colored sparse forward-mode
automatic differentiation of the residual (Chapter 11), so every property law is
evaluated with dual-number arguments and its exact derivative comes out of the
same evaluation: the slope of the piecewise-linear interpolant for a
`TableProperty`, the derivative of your function for a `CallableProperty`, and
both `dp/dT` and `∂p/∂ξ_j` for a `StateDependentProperty`. A callable must
therefore be generic Julia code — do not restrict its arguments to `Float64`.
Every law evaluates on the property bracket
`[200, 3000]` K (its argument is clamped to it, so a nonphysical Newton trial
temperature cannot reach a fractional power), and the derivatives are zero
outside the bracket. The kernels hand the laws the cell's trial temperature, the
cell temperature smoothly clamped into the bracket with 1 K transitions, which is
the cell temperature itself on every physical state. See Technical Reference
§4.4–§4.5.

**Heat capacity and the sensible enthalpy.** The energy rows also use each
component's sensible enthalpy `h_j(T) = ∫_{T_ref}^{T} c_{p,j} dT′`
(`T_ref = 298.15` K): in the enthalpy carried by the gas flux and, with
`energy_state = :enthalpy`, in the energy state itself. Constant, linear,
polynomial and tabulated heat capacities are integrated in closed form; any other
law (a function, an Arrhenius or Sutherland law) is integrated once when the
problem is set up, on a 1 K grid over the bracket, and interpolated by cubic
Hermite polynomials, so its derivative is exact to that interpolant.

### 3.3.4 One value per material axis: `PerAxis`

A solid's or a liquid's conductivity `k`, permeability `κ` and gas transfer
coefficient `λ` may take one value per material axis, `PerAxis(a₁, a₂, a₃)`, in the
material's axis order (for wood: longitudinal, along the grain; radial; tangential).
Each entry is anything a scalar property accepts: a number, an `(a, b)` linear law, a
function of temperature or a property object. A line declares the material axis it
runs along, `line_mesh(x; material_axis = 1, 2 or 3)` (also a keyword of
`uniform_mesh` and `stretched_mesh`, §6.2), and its problem is solved with every
per-axis property replaced by its entry along that axis. One material then serves a
sample along each axis:

```julia
using Pyrolysis

wood = SolidComponent(:wood; ρ = 450.0, ρ_intrinsic = 1500.0, c = 1500.0, ε = 0.9,
                      k = PerAxis(0.30, 0.13, 0.12),        # W/(m·K)
                      κ = PerAxis(1e-13, 1e-16, 1e-16),     # m²
                      λ = PerAxis(1.5e-5, 1.5e-6, 1.5e-6))  # m²/s
char = SolidComponent(:char; ρ = 120.0, ρ_intrinsic = 1800.0, c = 1100.0, k = 0.08,
                      κ = 1e-12, λ = 1e-5)
gas  = GaseousComponent(:gas; M = 0.03, c = 1100.0, k = 0.03)
material = Material(name = :wood, components = (wood, char, gas),
    reactions = (Reaction(:pyrolysis, :wood => (:char, :gas);
                          A = 5e9, E = 1.4e5, h = 3e5, yields = (0.25, 0.75)),))

ξ_gas = background_gas_concentration(material, :gas, (450.0, 0.0, 0.0), 300.0)
bc_set = BoundaryConditionSet(
    thermal = (top = RadiativeFluxBC(4e4) + ConvectiveBC(h = 10.0, T_inf = 300.0),),
    mass = (top = AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0,
                                            mole_fractions = (gas = 1.0,))),),
)
deck(mesh) = PyrolysisProblem(mesh = mesh, material = material, bc_set = bc_set,
                              ξ_initial = [z -> 450.0, z -> 0.0, z -> ξ_gas],
                              tspan = (0.0, 60.0))

along  = solve(deck(uniform_mesh(0.02, 40; material_axis = 1)))  # the grain along the line
across = solve(deck(uniform_mesh(0.02, 40; material_axis = 2)))  # radially across it
along.surface_T[end], across.surface_T[end]    # ≈ 1073 K and 1208 K
```

The surface of the across-grain sample runs hotter, its conductivity being the
smaller. `along_axis(material, 2)` is the material that sample solves with: the wood
rebuilt with `k = 0.13`, `κ = 1e-16` and `λ = 1.5e-6`, the char, the gas and the
reaction as they are. A line along axis `a` with the per-axis material gives exactly
the solution of the same line with that scalar material, and the mixing rules (§3.5)
apply to the entries along the line's axis as to any scalar property. The solution keeps
the problem as you built it (`along.problem.material` is the per-axis material).

On a mesh of two or three dimensions the problem gives the frame of the material's axes
at every position, `PyrolysisProblem(...; orientation)` (§6.8.5), and the conductivity,
the permeability and the gas transfer coefficient keep their three entries: each cell's
value along each axis is mixed from its components' by the material's rule (§3.5), axis
by axis, a component with one value giving it to every axis, and the flux through a face
is formed in the frame at that face: the conduction from each cell's tensor
`Σₐ kₐ eₐ eₐᵀ`, the gas transport from each cell's coefficients along the face's normal,
`Σₐ cₐ (eₐ·n)²` of its values `cₐ` along the axes `eₐ` of that frame (§6.8.5).
`setup` works on the material along its first axis for everything else
(`along_axis(material, 1)`). The material above, whose wood has a positive permeability
along every axis, is therefore accepted on a mesh of two dimensions under an orientation
as on a line, the mesh fixed or moving under the column closure (§6.8.5); §5.11.6 runs a
planar section of a wood with its grain along it.

What is refused, with an `ArgumentError`:

- a `PerAxis` for `ρ`, `ρ_intrinsic`, `c` or `ε`, or for any property of a gas
  (`component :w: ρ takes one value; a solid's or a liquid's k, κ and λ take one per
  material axis`), and a `PerAxis` entry that is itself a `PerAxis`;
- an entry that fails the property check on the bracket, named by its axis
  (`component :w: thermal conductivity along axis 2 is -0.1 W/(m·K) at T = 200.0 K`);
- a material with a per-axis property on a line that declares no axis
  (`component :wood of material wood has a property per material axis, and the line
  declares no material axis: line_mesh(x; material_axis = 1, 2 or 3)`), on a mesh of
  more than one dimension whose problem gives no orientation (`component :wood of
  material wood has a property per material axis, and on a mesh of more than one
  dimension the problem gives the material's orientation: PyrolysisProblem(...;
  orientation = ...)`), even where the entries are one law, by `validate_problem`,
  `setup` and `solve`;
- an orientation on a line (`a line takes no orientation: its material runs along the
  axis its mesh declares, line_mesh(x; material_axis)`), by `PyrolysisProblem`;
- evaluating a per-axis property itself: `wood.thermal_conductivity(300.0)` throws, so
  read a value through `along_axis` first.

A liquid's membership in the gas-transport matrix follows the entries along the line:
a liquid with no `λ` whose permeability is zero along the grain and positive across it
takes no part in the transport of a column along the grain. On a mesh of two or three
dimensions the membership is decided along each material axis, for the coefficients
along that axis: such a liquid weights the mixing of the coefficients across the grain
and not of those along it. The transport domain (§7.5.2) follows each axis's membership
too: a cell's transport-matrix occupancy is read along the first axis and along each
axis in the mesh's directions at some face whose membership differs from it (an axis
normal to the plane of a planar section enters no flux and is not read), the solve ends
where the domain ends along any of them, and `setup` refuses a cell that holds gas and starts outside it along such an axis
(`cell …: matrix_exhausted along material axis 2, matrix occupancy …, skeletal occupancy
…; supply applicable endpoint data or stay in the declared matrix domain`).
The check of a mixing rule's transport support runs along each material axis that lies
in the mesh's directions at some face, its refusal naming the axis (`… (along material
axis 2)`).

---

## 3.4 Defining reactions

Reactions convert one reactant component into one or more product components by
Arrhenius kinetics. They are usually attached to a material when you build it. The
full physics — smooth temperature gates, the depletion limiter, species sources — is
in **Chapter 4** and Technical Reference §6; here we cover the constructor surface
enough to build a material.

### 3.4.1 Constructor forms

`Reaction` has one constructor:

```julia
Reaction(name, reactant => products;
         A, E, h, yields = (1.0,), n = 1.0, T_min = 0.0, T_max = Inf,
         gate_width = 1.0, basis = nothing)
```

`products` is one component or a tuple of any length, with one yield each.
Components are indices on both sides of the pair or names on both sides:

```julia
Reaction(:decomp, 1 => 2; A = 8.5e12, E = 188e3, h = 870e3)
Reaction(:decomp, :virgin => :gas; A = 8.5e12, E = 188e3, h = 870e3)
Reaction(:charring, 1 => (2, 3); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.8))
Reaction(:charring, :virgin => (:char, :tar, :gas); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.5, 0.3))
```

| Argument | Symbol | Meaning | Units | Default |
|---|---|---|---|---|
| `name` | — | reaction identifier (`Symbol`, positional) | — | required |
| `A` | `A_i` | Arrhenius pre-exponential | s⁻¹ | required |
| `E` | `E_i` | activation energy | J·mol⁻¹ | required |
| `h` | `h` | heat of reaction (number or property fn) | J·kg⁻¹ | required |
| `yields` | `ν_{i,j}` | mass yield of each product, summing to one | – | `(1.0,)` |
| `n` | `n_{i,j}` | reaction order in the reactant (must be ≥ 0) | – | `1.0` |
| `T_min` | `T_min,i` | lower temperature gate | K | `0.0` |
| `T_max` | `T_max,i` | upper temperature gate | K | `Inf` |
| `gate_width` | `w_gate` | tanh ramp width of both temperature gates (must be > 0 and finite) | K | `1.0` |
| `basis` | — | the reference as a fraction of the initial condensed mass, at orders other than one (§4.5) | – | `nothing` |

There must be one yield per product, each ≥ 0, summing to one, and the order must
satisfy `n ≥ 0`. The constructor always checks these and raises an
`ArgumentError` on a violation.

The temperature gates are smooth tanh ramps,
`0.5·(1 + tanh((T − T_min)/gate_width))` (mirrored for `T_max`), so the rate
and its Jacobian stay differentiable across the gate. The default 1 K width
suits kinetics that turn on over tens of kelvin; for gates that must act
nearly as hard switches (melting fronts, phase-change surrogates) use a
narrower width (e.g. `gate_width = 0.1`) and expect a stiffer Jacobian near
the gate. On a driving ΔT of only a few kelvin, a 1 K ramp visibly shifts
the effective switching temperature — narrow the gate accordingly. A gate is
not a moisture model: water held in a solid evaporates and condenses with its
vapour pressure, through a `PhaseChange` (§4.14).

### 3.4.2 Symbolic vs. index references

**Component names** are the recommended style: the `Material` constructor resolves
the names to indices using the `components` tuple, so you never track integer
positions by hand.

```julia
pyrolysis = Reaction(:pyrolysis, :virgin => (:char, :gas),
                     A = 1e10, E = 140e3, h = 500e3,   # h > 0: endothermic
                     yields = (0.25, 0.75),            # 25% char + 75% gas
                     T_min = 450.0)                    # gate below 450 K
```

**Indices** reference components by their 1-based position in the material's
`components` tuple. They are handy in programmatically generated schemes:

```julia
rxn = Reaction(:decomp, 1 => 2, A = 8.5e12, E = 188e3, h = 870e3)
# component 1 → component 2, single product, default order/gates
```

### 3.4.3 Heat-of-reaction sign convention

Pyrolysis.jl uses the **storage convention `h > 0 = endothermic`** (cools the
material). The volumetric source is `Q_rxn = −Σ h_r r_r`, so an endothermic reaction
produces `Q_rxn < 0`. This is the *opposite* of the ThermaKin publication
convention (`h > 0 = exothermic`); when you transcribe ThermaKin parameters, flip
the sign and normalize the reaction extent (Technical Reference §6.10.1).
Gpyro V2 and FDS use the convention of this package but still require basis and
unit checks. Examples:

```julia
endo = Reaction(:pyrolysis, :virgin => :gas, A = 1e10, E = 140e3, h =  500e3)  # cools
exo  = Reaction(:char_ox,   :char   => :ash, A = 1e6,  E = 120e3, h = -300e3)  # heats
```

When transferring a Gpyro V2 reaction with `CONSTANT_DHVOL=.TRUE.`, combine
its solid-product and volatile heats on a per-reactant basis; equal `DHS`
and `DHV` are one simple case. The other setting adds a temperature-dependent
sensible-enthalpy correction whose sign differs between the V2 user guide
and source. Technical Reference §6.10.2 gives the implemented conversion.

See the overload note H1 in the nomenclature and Technical Reference §6.6.

### 3.4.4 Yields and mass balance

For a single product the default `yields = (1.0,)` applies (one unit of
reactant → one unit of product). For several products you supply one yield each,
`yields = (y1, y2, …)`, and **mass conservation requires them to sum to `1.0`**.
The constructor enforces this and raises an `ArgumentError` on a violation.

```julia
# Charring: 1 kg virgin → 0.20 kg char + 0.80 kg gas
Reaction(:charring, :virgin => (:char, :gas),
         A = 1e15, E = 200e3, h = 500e3, yields = (0.20, 0.80))
```

Only **single-reactant** reactions are supported (the reactant is consumed with mass
stoichiometry 1.0). Multi-step schemes are modelled as *sequences* of single-reactant
reactions sharing intermediate components — see Chapter 4.

### 3.4.5 State-dependent heat

Pass a `StateDependentProperty` (§3.3.2) as `h` to make the heat depend on local
composition, such as the conversion-dependent pyrolysis heat above:

```julia
pyrolysis = Reaction(:pyrolysis, :wood => (:char, :gas);
                     A = 1e10, E = 150e3, h = heat_pyrolysis, yields = (0.25, 0.75))
```

Moisture is not dried by a reaction: its evaporation, condensation and heat of
sorption are a `PhaseChange` on the material (§4.14).

### 3.4.6 Verifying reactions

The `Reaction` constructor checks every reaction it builds: the product yields must
sum to the reactant mass 1.0 within a tolerance of `1e-10`, and an imbalance raises
an `ArgumentError`. `validate_problem(problem)` checks that every reaction of the
material names components the material has (§3.7).

---

## 3.5 Mixing rules: from component to effective properties

The solver integrates **effective** (homogenized) bulk properties, not individual
component properties. Three properties are mixed per material — thermal conductivity
`k`, gas-transfer coefficient `λ`, and permeability `κ` — and **each may use a
different rule**. Heat capacity, emissivity, and absorption are not
configurable: they always use fixed weighting rules (concentration- or
volume-weighted; see Technical Reference §5).

### 3.5.1 `MixingRule` and `MixingSpec`

The available rules are the `MixingRule` enum values (all exported):

| Rule | Formula | Valid channels |
|---|---|---|
| `PARALLEL` | `k = Σ_j v_j k_j` (volume-weighted, upper bound) | k, λ, κ |
| `SERIES` | `1/k = Σ_j v_j/k_j` (harmonic, lower bound) | k, λ, κ |
| `WEIGHTED` | `k = β·k_∥ + (1−β)·k_series` | k, λ, κ |
| `BRUGGEMAN` | EMT: `Σ_j v_j (k_j−k)/(k_j+2k) = 0` | **k only** |
| `CARMAN_KOZENY` | `κ = min(ℓ²φ³ / (180(1−φ)²), ℓ²)` (porosity-based) | **κ only** |

For thermal conductivity, `v_j` is the normalized condensed volume weight
`ξ_j/ρ_j` of the solids and liquids. For `λ` and component-based `κ`, replace
it with the normalized bulk occupancy `a_j ∝ ξ_j/ρ_bulk,j` of the transport
matrix (every solid, plus each liquid that declares `λ` or `κ`); gases do not
contribute. Mixing within
a cell is separate from matching total species flux through adjacent half cells
(Technical Reference §9).

A `MixingSpec` bundles a rule with its parameters:

```julia
MixingSpec(rule::MixingRule, β::Real = 0.5; length_scale::Real = NaN)
```

- `β` is the blend weight, used **only** by `WEIGHTED`, and must lie in `[0, 1]`
  (default `0.5`). It is harmlessly carried for other rules.
- `length_scale` (`ℓ`, the characteristic particle/pore diameter in metres) is used
  **only** by `CARMAN_KOZENY` and is **required** for it — the constructor errors if
  you request `CARMAN_KOZENY` without a positive, finite `length_scale`.

```julia
MixingSpec(WEIGHTED, 0.6)                       # 60% parallel / 40% series for k
MixingSpec(PARALLEL)                            # β ignored
MixingSpec(CARMAN_KOZENY; length_scale = 5e-5)  # ℓ = 50 µm
MixingSpec(BRUGGEMAN)                            # EMT (k channel only)
```

### 3.5.2 `MaterialMixing`

`MaterialMixing` holds the mixing rules of a `Material`, in the fields `k`, `λ`
and `κ`. Each channel accepts either a `MixingSpec` or a bare `MixingRule` (β
defaults to 0.5 for the bare form). The **defaults** are:

```julia
MaterialMixing(; k = MixingSpec(WEIGHTED, 0.5),   # conductivity
                 λ = MixingSpec(PARALLEL, 0.5),   # gas transfer
                 κ = MixingSpec(WEIGHTED, 0.5))   # permeability
```

```julia
mixing = MaterialMixing(
    k = MixingSpec(WEIGHTED, 0.5),                       # blended bounds
    λ = MixingSpec(PARALLEL),                            # parallel
    κ = MixingSpec(CARMAN_KOZENY; length_scale = 5e-5),  # porosity-based κ
)

# bare-rule shorthand (β = 0.5):
mixing2 = MaterialMixing(k = WEIGHTED, λ = PARALLEL, κ = SERIES)
```

If you omit `mixing` from `Material(...)`, the defaults above are used.

### 3.5.3 Choosing rules — guidance

- **Thermal conductivity `k`.** The default `WEIGHTED` with `β = 0.5` (midway between
  the parallel upper bound and series lower bound) is a sensible neutral choice. Use
  `BRUGGEMAN` for char-forming materials where the microstructure is random/
  self-similar — it captures percolation-like drops as a continuous phase breaks up
  (Technical Reference §5.5). `BRUGGEMAN` is solved by a Newton
  iteration and is valid **only for `k`**; requesting it for `λ` or `κ` raises an
  error at evaluation time.
- **Gas transfer `λ`.** `PARALLEL` (the default) is appropriate; EMT (`BRUGGEMAN`)
  is rejected for diffusivities because there is no physical EMT closure for them.
- **Permeability `κ`.** Two mutually exclusive approaches:
  1. **Component-based** (`PARALLEL`/`SERIES`/`WEIGHTED`): mix the per-component `κ`
     values you set on the solids/liquids.
  2. **Carman–Kozeny** (`CARMAN_KOZENY`): ignore component `κ` and compute
     permeability from **porosity** via `κ = min(ℓ²φ³/(180(1−φ)²), ℓ²)` — the
     packed-bed law capped at the free-flow scale `ℓ²` for very open structures
     (`φ ≳ 0.93`). It suits beds of grains. It has no basis for cellular or
     cracked media such as wood and char, where the narrowest openings and the
     cracks set the permeability; give those component `κ` values (Technical
     Reference §5.7.2).

Carman–Kozeny directly supplies the effective permeability, including when
all component permeabilities are zero. Both gas models use this permeability.
The material still needs resolved physical porosity and a qualified matrix
endpoint or termination domain (§7.5).

When porting a material, inspect the effective properties at the initial
state and at representative heated and reacted states. ThermaKin2Ds volume
fractions depend on its swelling law; Gpyro V2 and FDS thermal mixing uses
condensed volume fractions. Their per-length absorption coefficients also
need conversion before use as our mass-specific `α` (Technical Reference
§5.15). Matching conductivity or optical depth only at the initial state
does not establish the same evolving material.

### 3.5.4 Inspecting effective properties

The effective-property functions live in the `Properties` submodule (qualify them,
or `using Pyrolysis.Internal`). They take `(ξ, T, material)` where `ξ` is the
mass-concentration tuple; `material` below is any three-component material
(virgin, char, gas), such as the one of §3.6.2 without its moisture:

```julia
using Pyrolysis
P = Pyrolysis.Properties

ξ = (300.0, 50.0, 0.5)   # (virgin, char, gas) concentrations [kg/m³]
T = 600.0

sum(ξ)                                   # total bulk mass density
P.effective_conductivity(ξ, T, material)   # k_eff
P.effective_gas_transfer(ξ, T, material)   # λ_eff
φ = 1 - P.skeletal_volume_fraction(ξ, T, material)   # pore fraction (porosity)
P.effective_permeability(ξ, T, material, φ)          # κ_eff (CARMAN_KOZENY reads φ)
P.mixture_emissivity(ξ, T, material)       # ε_eff
P.mixture_absorptivity(ξ, T, material)     # a_eff (= ε_eff by Kirchhoff unless set)
P.effective_absorption(ξ, material)        # α_eff [1/m] (note: no T argument)

# Volumetric heat capacity ρc_p = Σ_j ξ_j c_p,j(T): every component, gas included
sum(ξ[j] * material.components[j].heat_capacity(T) for j in eachindex(ξ))
```

What the solver evaluates is the same functions, called by its state mapping at
each cell's trial temperature and at the positive part of each concentration
(a smooth one-sided guard that is exactly the concentration on physical states),
with smooth floors where a trial state could make them vanish: the conductivity
at 1e-6 W·m⁻¹·K⁻¹ where the gas transport reads it (conduction reads it
unfloored, so a cell with no mass left conducts nothing), the pore fraction at 1e-12, the gas viscosity at `MU_FLOOR`
(§3.6.1), and the cell's heat capacity `Σ_j m_j c_{p,j}(T)` at `RHO_CP_FLOOR`
(1e3 J·m⁻³·K⁻¹) times the cell's initial volume.

Two physics notes worth remembering (both in Technical Reference §5):

- **Heat capacity includes the pore gas.** The cell's heat capacity sums every
  component: `ρc_p^eff = Σ_j ξ_j c_{p,j}(T)`. The gas is at the matrix
  temperature and stores sensible heat like every other phase; the enthalpy its
  flux carries enters as the gas enthalpy flux `Σ_j J_j h_j` through each face
  (Technical Reference §7).
- **Conductivity and emissivity use the condensed volume fractions** — every
  solid and liquid by `ξ_j/ρ_j`, so bound moisture conducts and emits by its
  volume share, and gases carry no weight in these surface/matrix properties.
  This agrees with ThermaKin at zero gas swelling (Technical Reference §5.15).
  As a cell's
  matrix volume fraction drops through `1e-3 … 1e-4` the weights blend smoothly
  into the all-phase occupancy, so an emptied cell degrades to the gas-mixture
  conductivity instead of 0. Transport uses a separate basis, the bulk
  occupancy of the transport matrix: every solid, plus each liquid that
  declares `λ` or `κ`. Both superficial transfer and component-based
  permeability use those matrix weights, with an explicit endpoint and domain
  when that matrix disappears. Skeletal pore occupancy includes every condensed
  phase. Absorption retains concentration weighting.


---

## 3.6 Assembling a `Material`

### 3.6.1 The constructor

```julia
Material(; name::Symbol,
           components::Tuple,
           reactions::Tuple = (),
           phase_changes::Tuple = (),
           mixing = MaterialMixing(),
           lateral_shrinkage_law = nothing,
           depletion_limiter = DepletionLimiter(),
           gas_viscosity = SutherlandProperty(),
           gas_transport = LumpedTransfer())
```

| Keyword | Meaning | Default |
|---|---|---|
| `name` | material identifier (`Symbol`) | required |
| `components` | tuple of components | required |
| `reactions` | tuple of reactions (may be empty `()`) | `()` |
| `phase_changes` | tuple of phase changes of liquids into their vapours (§4.14; may be empty) | `()` |
| `mixing` | the `MaterialMixing`, with fields `k`, `λ`, `κ` | `MaterialMixing()` |
| `lateral_shrinkage_law` | `A(t)/A_0 = law(χ̄)` or `nothing` (identity) | `nothing` |
| `depletion_limiter` | `DepletionLimiter` applied to every reaction-rate evaluation (a C¹ rate factor that is zero at and below zero concentration and joins `tanh(ξ/threshold)` above it; §4.10) | `DepletionLimiter()` (`threshold = 1.0` kg·m⁻³, `join = 1.0`, `base_scale = 1e-8` kg·m⁻³, enabled) |
| `gas_transport` | declared pore-gas model and endpoint domain | `LumpedTransfer()` for gas-bearing materials |
| `gas_viscosity` | pore-gas dynamic viscosity μ(T) [Pa·s]; number, `(p0, p1)` tuple, `Function`, or property function | `SutherlandProperty()` (air) |

- **Component order defines the index space.** The first component is index 1, the
  second is 2, etc. The per-cell component masses of the state follow this order,
  and integer reaction references (§3.4.2) use it. Component names must be unique.
- **Reactions given by component names are resolved here.** Each name is matched
  against the `components` tuple's name→index map. An unknown name raises a clear
  error naming the offending reaction and component.
- **`lateral_shrinkage_law`** is the variable-cross-section (intumescence/shrink)
  hook; it must be a `Function` of the pyrolysis progress `χ̄` averaged over the
  body, or `nothing`. Most simulations leave it `nothing`. A material that carries a
  law must be solved on a moving mesh (`use_ale = true`): a planar line, or a planar
  or meridian section of quadrilaterals under the column closure (§7.6.2). `setup`
  refuses it otherwise. See Technical Reference §10.5 and Chapters 6 and 7.
- **`gas_viscosity`** matters only in lumped gas transport mode, where it enters as the
  mobility `κ/μ` — so getting μ wrong by a factor is exactly the same as getting
  permeability wrong by the reciprocal factor. The default is air, which is fine
  for an N₂-swept pore space but overstates the viscosity of wood pyrolyzates by
  roughly 1.7× at 300 K falling to 1.3× at 1000 K. Supply the blend correlation
  for the gas your material actually produces:

  ```julia
  # Cantera mixture-averaged fit, ascending coefficients, valid 280–1200 K
  Material(name = :WhitePine, components = (...), reactions = (...),
           gas_viscosity = PolynomialProperty(mu_coeffs))
  ```

  It is **one curve per material**, so it averages over the pore gas shifting
  from background air to volatiles as pyrolysis proceeds; it cannot resolve that
  transition. The constructor rejects a curve that is non-positive or non-finite
  at any of 200, 300, 500, 800, 1200 and 1800 K, and the solver floors μ smoothly
  at `Pyrolysis.Properties.MU_FLOOR` (1e-12 Pa·s) as the backstop for trial
  states — both because a μ that reaches zero reverses the gas velocity rather
  than merely degrading it. Like every property law it is evaluated at the
  temperature clamped to `[200, 3000]` K. See Technical Reference §5.9.

### 3.6.2 Worked example: charring wood with moisture

A wood with virgin solid, char solid, liquid moisture, a dry pyrolysis gas, and water
vapour. The solids carry permeabilities, so the material will run in lumped gas transport mode;
it uses `WEIGHTED` conductivity and `CARMAN_KOZENY` permeability, with porosity set
on the solids via `φ`. The moisture dries and condenses through a phase change on the
softwood isotherm, held by the virgin wood alone; the virgin wood's transfer coefficient
is the size measured for bound-water diffusion across the grain at about 10 % moisture
(Technical Reference §9.2.1).

```julia
using Pyrolysis

# --- Components -----------------------------------------------------------
virgin = SolidComponent(:virgin,
    ρ = 530.0, c = (1500.0, 1.0), k = 0.12,
    ε = 0.88, λ = 5e-7,  # bound-water diffusion across the grain, ~10 % moisture
    κ = 1e-15,           # tight virgin matrix (trips Darcy mode)
    φ = 0.55)            # pure-phase porosity → intrinsic density set internally

char = SolidComponent(:char,
    ρ = 150.0, c = 1000.0, k = 0.10,
    ε = 0.95, α = 5.0, λ = 2e-5,
    κ = 1e-12,           # open, porous char
    φ = 0.85)

moisture = LiquidComponent(:moisture, ρ = 1000.0, c = 4180.0, k = 0.60)

gas   = GaseousComponent(:gas, M = 0.044, c = 1800.0, k = 0.03,)
vapor = GaseousComponent(:H2O, M = 0.018, c = 2000.0, k = 0.025,)

# --- Reactions ------------------------------------------------------------
pyrolysis = Reaction(:pyrolysis, :virgin => (:char, :gas),
                     A = 1e10, E = 140e3, h = 500e3,     # endothermic
                     yields = (0.25, 0.75), T_min = 450.0)

# --- Phase change ---------------------------------------------------------
# The moisture and its vapour exchange toward sorption equilibrium on the
# softwood isotherm; the virgin wood holds the water, the char none.
drying = PhaseChange(:moisture, :moisture => :H2O;
                     activity = CAST_SPRUCE, sorbents = (:virgin,))

# --- Material -------------------------------------------------------------
wood = Material(
    name = :CharringWood,
    components = (virgin, char, moisture, gas, vapor),   # indices 1..5
    reactions  = (pyrolysis,),
    phase_changes = (drying,),
    mixing = MaterialMixing(
        k = MixingSpec(WEIGHTED, 0.5),
        λ = MixingSpec(PARALLEL),
        κ = MixingSpec(CARMAN_KOZENY; length_scale = 5e-5),
    ),
)

# --- Inspect ---------------------------------------------------------------
# All reached via the Materials submodule (none are top-level Pyrolysis exports).
Pyrolysis.Materials.n_components(wood)              # 5
Pyrolysis.Materials.n_reactions(wood)               # 1
Pyrolysis.Materials.n_phase_changes(wood)           # 1

Pyrolysis.Materials.dry_gas_flags(wood)  # (false, false, false, true, false)
# :gas (4) descends from the solids; :H2O (5) is the moisture's vapour
```

### 3.6.3 A polymer with specified pore volume

A gas-bearing polymer needs a physical pore volume even when the Darcy
permeability is zero. The PMMA cone examples declare nominal porosity and
lumped transfer separately from thermal and kinetic properties. Set
`PYROLYSIS_PMMA_POROSITY` to vary their pore-volume input. The transport
coefficient is superficial; changing porosity changes storage and the
pressure potential. Qualify this input with mesh and pressure-tolerance
refinement, rather than treating a trial divisor floor as a material property.

A positive permeability adds Darcy flow to either gas model. `κ=0` retains
a legal wall-only material; `λ=0, κ>0` is a legal Darcy-only lumped material.
A closed material can set both to zero and still has a pore EOS.

---

## 3.7 Validating a material

A material is checked in two places: its components and reactions validate
themselves when they are constructed, and the assembled material is validated as
part of the problem.

The `Reaction` constructor enforces one yield per product and `Σ yields = 1.0` at
construction time, and a symbolic component reference that names no component of
the material throws when the `Material` is built.

Property laws are checked when the **component** is built: every temperature-
dependent `ρ`, `c`, `k`, `λ`, `κ` and `ε` is sampled on the property bracket
`[200, 3000]` K at 1 K steps, and the constructor throws if a density, heat
capacity or conductivity is not positive there (a gas may have `c = 0`), if
`λ` or `κ` is negative, or if `ε` leaves `[0, 1]`. The message names the first
offending temperature — a linear fit `k = 0.3 − 4.2e-4·T` is rejected at
715 K, where it would make a cell a perfect insulator. Hold a fit constant
outside its measured range (`T -> law(clamp(T, T_lo, T_hi))`), or pass
`validate_properties = false` when the law comes from an optimizer's search
parameters and an unphysical value should reach the objective instead of
throwing.

Component and material construction validate transport inputs, including explicit
lumped matrix coefficients, named gas species and endpoint geometry. The
problem check validates mesh geometry, boundary tags and complete reservoir
states, initial-condition dimensions, the time span and initial step. Every
gas-bearing initial state must leave positive skeletal pore volume in each cell
that holds gas, including sealed materials. Setup then checks the pore margin against the actual solver
tolerances, reachable matrix support and endpoint assumptions. Proposed and
post-event states undergo the same pore-volume and pressure checks; a solve
ends where a cell leaves the transport domain (§8.3). An explicitly zero
transport channel is valid; an omitted required coefficient is an error.

`validate_problem(problem)` collects its errors into one diagnostic.

---

## 3.8 Quick reference

**Component defaults** (the values you get if you omit the keyword):

| Field | Solid | Liquid | Gas |
|---|---|---|---|
| `ε` (emissivity) | `0.9` | `0.95` | `0.0` |
| `absorptivity` (surface absorptivity) | `nothing` (Kirchhoff) | `nothing` (Kirchhoff) | n/a |
| `α` (absorption) | `0.0` | `0.0` | `0.0` |
| `λ` (superficial matrix transfer) | explicit under lumped transport | `nothing`; declaring it (or a nonzero `κ`) joins the transport matrix, along each material axis by the entries along it (§3.3.4) | not a gas input |
| `κ` (permeability) | `0.0` | `0.0` | n/a (no field) |
| one value per material axis (`PerAxis`) | `k`, `κ`, `λ` | `k`, `κ`, `λ` | none |
| `ρ_intrinsic` | `= ρ` | `= ρ` | n/a |
| density | required `ρ` | required `ρ` | ideal gas from `M` |

**Reaction defaults:** `yields = (1.0,)`, `n = 1.0`, `T_min = 0.0`, `T_max = Inf`,
`gate_width = 1.0` K, `basis = nothing`; the `yields` of several products must sum
to `1.0`. Sign: `h > 0` endothermic.

**Mixing defaults:** `k = WEIGHTED (β=0.5)`, `λ = PARALLEL (β=0.5)`,
`κ = WEIGHTED (β=0.5)`. `BRUGGEMAN` is k-only; `CARMAN_KOZENY` is κ-only and requires
`length_scale`.

**Physical constants used by the constructors:** `R_g = 8.31446261815324
J·mol⁻¹·K⁻¹`, `P_ref = 101325 Pa`, `T_ref = 298.15 K`, `σ = 5.670374419e-8
W·m⁻²·K⁻⁴`, exported by the `Materials` submodule as `R_GAS`, `P_REF`, `T_REF`,
`STEFAN_BOLTZMANN` (with the property bracket `T_PROPERTY_MIN = 200` K,
`T_PROPERTY_MAX = 3000` K): `Pyrolysis.Materials.R_GAS`, or unqualified after
`using Pyrolysis.Internal`.

**Limiter defaults:** `DepletionLimiter(threshold = 1.0, join = 1.0,
base_scale = 1e-8, enabled = true)`.

**Where to go next:** reactions in depth and TGA parameter recovery → Chapter 4;
boundary and initial conditions → Chapter 5; meshes → Chapter 6; building and
running the problem → Chapters 7–8. The physics behind everything here is in
Technical Reference §4 (materials & property functions), §5 (effective properties &
mixing), §6 (kinetics), and §10 (volume change & swelling).

---

# 4. Defining Reactions

Reactions tell Pyrolysis.jl how the solid (and any liquid) phases of a material
decompose into char, intermediates, and gases as the temperature rises. Each
reaction is an Arrhenius rate law with a stoichiometry, a heat of reaction, and
an optional temperature window. This chapter shows how to build reactions with
the `Reaction` constructor, how to specify products and yields, how the heat-of-
reaction sign convention works, how to model multi-step schemes (the single-
reactant restriction), how the depletion limiter affects rates near zero
concentration, and what the constructor checks. The physics and
derivations behind every formula here are in Technical Reference §6 (Reaction
Kinetics and Stoichiometry).

In this chapter the index `i` denotes a reaction and `j` denotes a component, per
the kinetics convention in the nomenclature.

---

## 4.1 The reaction rate law

Every reaction in Pyrolysis.jl evaluates the same volumetric rate (kg·m⁻³·s⁻¹).
At first order it reads the reactant's concentration, and at any other order
its conversion:

```
n = 1:  r_i = A_i · exp(−E_i / (R_g · T)) · b(ξ) · g(ξ/ξ_th) · gate(T)
n ≠ 1:  r_i = A_i · exp(−E_i / (R_g · T)) · ξ_ref · b_x(x)^{n} · g(x/x_th) · gate(T),   x = ξ/ξ_ref
```

where

- `A_i` is the Arrhenius pre-exponential factor, in s⁻¹ for every order (§4.4),
- `E_i` is the activation energy (J·mol⁻¹),
- `R_g = 8.31446261815324` J·mol⁻¹·K⁻¹ is the universal gas constant,
- `T` is the cell's trial temperature (K): the cell temperature smoothly
  clamped into the property bracket `[200, 3000]` K with 1 K transitions, which
  is the cell temperature on every physical state,
- `ξ` is the mass concentration of the reactant (kg·m⁻³) — note
  **mass concentration**, not mole fraction or mass fraction,
- `n` is the reaction order (must be ≥ 0; negative orders are rejected at
  construction),
- `ξ_ref` is the reactant's reference concentration, the condensed mass its
  lineage started with at the material point over the cell volume (§4.5), and
  `x` its conversion,
- `b` and `b_x` are the finite power bases of the depletion limiter and `g` its
  one-sided onset, exactly zero at and below zero mass (§4.10), and
- `gate(T)` is a smooth temperature window built from `T_min` / `T_max` (§4.6).

The rate is on a **mass-concentration** basis, which is what makes the species
sources directly additive into the finite-volume residual. See Technical
Reference §6.1 for the derivation.

---

## 4.2 The `Reaction` constructor

`Reaction` is exported by `using Pyrolysis`. It has one constructor:

```
Reaction(name, reactant => products; A, E, h, yields=(1.0,), n=1.0, T_min=0.0, T_max=Inf, gate_width=1.0, basis=nothing, limit=nothing)
```

`reactant` is one component. `products` is one component or a tuple of any length,
with one yield each. Components are indices on both sides of the pair or names on
both sides.

### Symbolic vs. numeric component references

You can refer to components either by the `Symbol` you gave them in their
constructor, or by their 1-based position in the material's `components` tuple.

```julia
using Pyrolysis

# Symbolic — components are referenced by name; resolved when the Material is built.
Reaction(:decomposition, :virgin => :MMA; A = 8.5e12, E = 188e3, h = 870e3)

# Numeric — :virgin is component 1, :MMA is component 2 in the components tuple.
Reaction(:decomposition, 1 => 2; A = 8.5e12, E = 188e3, h = 870e3)
```

A reaction given by component names is resolved by `Material(...)`, using the
`components` tuple. If a reaction references a name that is not in the components
tuple, `Material(...)` raises a clear error. Prefer the **symbolic** form: it is
self-documenting and immune to component reordering.

### One product

```
Reaction(name, reactant => product; A, E, h)
```

The product receives the full mass yield of 1.0; you do not pass `yields`.

```julia
# virgin PMMA fully volatilizes to MMA gas, endothermic.
Reaction(:decomposition, :virgin => :MMA; A = 8.5e12, E = 188e3, h = 870e3, n = 1.0)
```

### Several products

```
Reaction(name, reactant => (product1, product2, …); A, E, h, yields)
```

Here `yields = (y1, y2, …)` gives the mass split between the products, one yield
each, and **must sum to 1.0** (see §4.3). A reaction may have any number of
products.

```julia
# Charring: 1 kg virgin → 0.2 kg char + 0.8 kg gas, endothermic.
Reaction(:charring, :virgin => (:char, :gas); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.8))

# Three products: 1 kg virgin → 0.2 kg char + 0.5 kg tar + 0.3 kg gas.
Reaction(:charring, :virgin => (:char, :tar, :gas); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.5, 0.3))
```

### Keyword arguments and defaults

| Keyword | Meaning | Units | Default |
|---|---|---|---|
| `A` | Arrhenius pre-exponential factor (required) | s⁻¹ | — |
| `E` | Activation energy (required) | J·mol⁻¹ | — |
| `h` | Heat of reaction (required; number, `(a,b)` tuple, or property function) | J·kg⁻¹ | — |
| `yields` | Mass yield of each product, summing to one | – | `(1.0,)` |
| `n` | Reaction order w.r.t. the reactant, on its conversion when not 1 (§4.5) | – | `1.0` |
| `basis` | The reference as a fraction of the initial condensed mass, in place of the lineage rules (§4.5) | – | `nothing` (lineage rules) |
| `T_min` | Lower temperature gate | K | `0.0` |
| `T_max` | Upper temperature gate | K | `Inf` |
| `gate_width` | Width of the tanh ramp of both gates (finite, > 0) | K | `1.0` |
| `limit` | A `VapourPressureLimit` on the rate, from the partial pressure of a gas the reaction gives off (§4.15) | – | `nothing` |

`A`, `E`, and `h` are **required** keyword arguments — there are no defaults, and
omitting any of them is an error. `yields` is required for more than one product.
All arguments after the component pair are keyword arguments (note the `;`
in the signatures above), though the examples also work with `,` because Julia
accepts trailing keyword arguments either way.

The reaction you get back holds its data in the fields `rxn.reactant` (an `Int`),
`rxn.order` (a `Float64`), `rxn.products` (a `(component, yield)` tuple per
product), `rxn.A`, `rxn.E`, `rxn.heat`, `rxn.T_min`, `rxn.T_max`, `rxn.gate_width`,
`rxn.basis` and `rxn.limit` (each `nothing` when none was given).

---

## 4.3 Products, yields, and mass balance

Pyrolysis.jl uses a **single-reactant** convention (see §4.7). Per unit reaction
extent, the one reactant is consumed with mass stoichiometry `−1.0` (this is
implicit — you never type it), and the products are generated with the mass
stoichiometries you supply. Mass is conserved when the product yields sum to one:

```
Σ_products ν_{i,j} = 1.0
```

A lone product takes the default `yields = (1.0,)`, so mass balance is trivially
satisfied. With several products your `yields` tuple must sum to `1.0`:

```julia
yields = (0.2, 0.8)        # 0.2 + 0.8 = 1.0        ✓  (mass conserved)
yields = (0.2, 0.5, 0.3)   # 0.2 + 0.5 + 0.3 = 1.0  ✓  (three products)
yields = (0.2, 0.7)        # 0.2 + 0.7 = 0.9        ✗  (ArgumentError)
```

The constructor always checks the yields against the product count and the mass
balance, and **raises an `ArgumentError` at construction time** on a violation.
This catches typos before you ever solve.

The species source assembled per cell is the stoichiometric sum
`S_j = Σ_i ν_{i,j} r_i` (kg·m⁻³·s⁻¹), with the reactant carrying `−r_i` and each
product carrying `+yield · r_i`. See Technical Reference §6.5.

---

## 4.4 The Arrhenius parameters `A` and `E`

- `A` (pre-exponential factor) and `E` (activation energy, J·mol⁻¹) are stored as
  plain scalars (`Float64`). They are **temperature-independent**: a
  temperature-dependent `A(T)` is not supported directly (see §4.16).
- `A` is in s⁻¹ for every reaction order: the rate constant `A·exp(−E/R_gT)` has
  units s⁻¹ and the rate `r` comes out in kg·m⁻³·s⁻¹ because it carries one
  concentration, the reactant's at first order and its reference at any other.
  A rate constant fitted to `dx/dt = −k xⁿ` is your `A` as it stands.

```julia
Reaction(:pyrolysis, :virgin => (:char, :gas);
         A = 1.0e13,    # s⁻¹
         E = 150e3,     # J/mol
         h = 300e3,     # J/kg
         yields = (0.20, 0.80))
```

§4.9 gives a practical recipe for recovering `A` and `E` from a TGA reference
temperature and peak rate, FDS-style.

---

## 4.5 Reaction order `n`

The keyword `n` sets the reaction order. The default is first order (`n = 1.0`),
which is the usual choice for solid-state thermal decomposition. Non-integer
orders are allowed.

```julia
# Half-order decomposition
Reaction(:decomp, :virgin => :gas; A = 1e12, E = 180e3, h = 500e3, n = 0.5)
```

**An order other than one acts on the conversion.** A fit to thermogravimetric data
defines the order on `x = m/m₀`, and that is how the solver evaluates it: the rate
per cell is `k · M_ref · xⁿ`, with `M_ref` the reactant's **lineage inventory**, the
condensed mass its lineage started with at the material point. On a mesh that
moves with the solid a pure reactant's concentration stays at its bulk density
while it burns, so an order on the concentration would behave as first order; on
the conversion the law is the same on fixed and moving meshes, and `n = 0` burns a
slab linearly, `L = L₀(1 − k t)`.

**The lineage inventory.** A reactant present at the start is its own lineage. An
intermediate's inventory is what its parents can yield: for the Douglas fir chain
with 94.3 mg of wood and 5.7 mg of water in a 100 mg cell and yields 0.95, 0.80,
0.37, 0.79, 0.74, the references are 94.3, 89.585, 71.668, 26.517, 20.949 and
15.502 mg, and 5.7 mg for the water. The solver computes this from the reaction
network and the initial fields at `setup`, cell by cell, and it stays a constant of
the cell, so the state gains no row.

**The supported network class.** A reaction of order other than one is refused,
naming the reaction, when:

- its reactant is a gas, or is formed from a gas (directly or further down a
  chain), or the solve has external mass `sources`: such a lineage has no initial
  inventory, and `basis` is no remedy;
- the reactant's ancestors hold a cycle, or two competing channels of an ancestor
  reach it with different yields, so the reference would depend on the rates:
  give `basis`;
- a cell holds the reactant and also an ancestor it can be formed from: give
  `basis`;
- a positive reference is below `1e-12` of the cell's condensed mass, or `basis` is
  below `1e-6`;
- the solve has a `correction` (Technical Reference §6.11).

A reaction whose reactant has no initial mass anywhere in its lineage is
**inactive**: it never runs, and needs no row.

**`basis`.** The keyword gives the reference directly, as a fraction of the initial
condensed mass, on the cells the reactant's lineage can reach:

```julia
# Fitted against the total initial mass of a blend
Reaction(:second, :b => :gas; A = 3e8, E = 150e3, h = 0.0, n = 2.0, basis = 1.0)
```

`basis` must lie in `(0, 1]` and is refused at first order, where the reference
cancels. Use it for a fit normalised to something other than the lineage: an
Aria/Sierra parallel or series member (normalised to the total initial mass,
`basis = 1.0`) or a fit on wet mass of a dry-lineage reactant (`basis = 1.0`).

**Prefer first-order steps.** Where a fit allows it, more first-order steps are
the better choice over fewer steps of other orders: they need no reference, no
extra state and no refusal, and they transfer between codes without a
normalisation convention. See Technical Reference §6.4 and §6.5.5.

The rate evaluation has a fast path for orders 0 and 1 (avoiding a general
power), so first-order reactions are both the most common and the cheapest.

---

## 4.6 Temperature gates `T_min` and `T_max`

`T_min` and `T_max` define the temperature window in which the reaction is active.
They are **not hard cutoffs**: instead of step functions, Pyrolysis.jl multiplies
the rate by smooth `tanh` ramps,

```
r ← r · ½(1 + tanh((T − T_min)/w_gate)) · ½(1 + tanh((T_max − T)/w_gate))
```

with `w_gate = gate_width` (default 1 K), so the reaction turns on and off
smoothly. A narrower width approaches the hard step at the cost of a stiffer
Jacobian near the gate. The smoothness is deliberate — hard
steps create discontinuities in the Jacobian that break automatic differentiation
and Newton convergence (Technical Reference §6.2).

```julia
Reaction(:pyrolysis, :virgin => (:char, :gas);
         A = 1.0e13, E = 150e3, h = 300e3, yields = (0.20, 0.80),
         T_min = 400.0,    # ramps on near 400 K
         T_max = 1500.0)   # ramps off near 1500 K
```

Defaults are `T_min = 0.0` and `T_max = Inf`. The lower gate is applied only when
`T_min` is finite **and** strictly positive, and the upper gate only when `T_max`
is finite; with the defaults, neither gate fires and the bare Arrhenius rate is
used at all temperatures.

> **Caveat — gate leakage.** The ramp `tanh((T − T_min)/w_gate)` is sharp on the
> scale of the gate width but not instantaneous: the reaction is "weakly active"
> within roughly ±10 gate widths of each bound (±10 K at the default width). If you need a
> hard kinetic threshold, the gates are an approximation; for the AD- and
> Newton-stability reasons above, they are intentional. See Technical Reference
> §6.2.

A gate is not a moisture model. A drying step gated near the boiling point is still a
one-way reaction with no vapour pressure in it: it cannot shift its boiling point with
the pore pressure, and the vapour it drives inward never condenses. Water held in a
solid is a `PhaseChange` (§4.14).

---

## 4.7 The single-reactant restriction and multi-step schemes

![Three-step wood scheme: virgin to two intermediates to char, with gas mass-yield branches and exothermic or endothermic heat signs at each step.](assets/figures/13_reaction_network.svg)

**Figure 13. The three-step wood example (schematic).** This is the reaction tuple immediately below: each arrow consumes exactly one component and its two product yields sum to one. Yields are per kilogram of the current step’s reactant, so complete conversion gives 0.5624 kg of char and 0.4376 kg of gases per kilogram of virgin wood. The package convention is $h>0$ for endothermic consumption and $h<0$ for exothermic release. Intermediate components are explicit state inventories, not additional reactants to a single reaction.

Each reaction has **one reactant** by construction: the pair `reactant => products`
names exactly one component on its left. This is a modelling limit. You cannot
write a bimolecular reaction such as `char + O₂ → ...` as a single `Reaction` with
two reactants.

The way to model realistic decomposition is a **sequence of single-reactant
reactions**, each consuming one component and producing intermediates plus gases.
This is exactly how the shipped wood and pressure-treated-wood models work: a
chain `virgin → int1 → int2 → ... → char`, with a gas split released at every
step. Below is a three-step charring chain (symbolic names; numeric indices would
read identically):

```julia
using Pyrolysis

virgin = SolidComponent(:virgin, ρ = 530.0, ρ_intrinsic=1500., c = 1500.0, k = 0.12, λ=2e-5)
int1   = SolidComponent(:int1,   ρ = 400.0, ρ_intrinsic=1500., c = 1400.0, k = 0.11, λ=2e-5)
int2   = SolidComponent(:int2,   ρ = 250.0, ρ_intrinsic=1500., c = 1300.0, k = 0.12, λ=2e-5)
char   = SolidComponent(:char,   ρ = 130.0, ρ_intrinsic=1950., c = 1100.0, k = 0.10, ε = 0.95, λ=2e-5)
gas1   = GaseousComponent(:gas1, M = 0.030, c = 1500.0, k = 0.03,)
gas2   = GaseousComponent(:gas2, M = 0.040, c = 1500.0, k = 0.03,)
gas3   = GaseousComponent(:gas3, M = 0.050, c = 1500.0, k = 0.03,)

material = Material(
    name = :CharringWood,
    components = (virgin, int1, int2, char, gas1, gas2, gas3),
    reactions = (
        Reaction(:step1, :virgin => (:int1, :gas1);
                 A = 7.48e4,  E = 71.6e3,  h = -1.92e4, yields = (0.95, 0.05)),
        Reaction(:step2, :int1   => (:int2, :gas2);
                 A = 2.36e10, E = 140.9e3, h =  2.64e5, yields = (0.80, 0.20)),
        Reaction(:step3, :int2   => (:char, :gas3);
                 A = 6.40e0,  E = 56.0e3,  h = -3.3e2,  yields = (0.74, 0.26)),
    ),
)
```

Each step is mass-balanced on its own (every `yields` sums to 1.0), and the chain
as a whole conserves solid + gas mass.

> **Note.** O₂-dependent char oxidation (an exothermic surface reaction common in
> flaming-combustion models) cannot currently be expressed as a true bimolecular
> reaction. You can approximate it with a single-reactant exothermic char-→-ash
> step gated by temperature (§4.8), but the explicit oxygen dependence is a
> documented limitation (Technical Reference §6.11).

---

## 4.8 Heat of reaction `h` and its sign convention

The heat of reaction is supplied through the `h` keyword in J·kg⁻¹ (per kg of the
reactant). Pyrolysis.jl uses the **storage (enthalpy) sign convention**:

- **`h > 0` is endothermic** — the reaction absorbs heat and **cools** the
  material.
- **`h < 0` is exothermic** — the reaction releases heat and **heats** the
  material.

The volumetric heat source assembled into the energy equation is
`Q_rxn = −Σ_i h_i r_i` (W·m⁻³), so the minus sign converts the stored enthalpy
into a source: an endothermic reaction (`h > 0`) gives `Q_rxn < 0` (cooling), and
an exothermic reaction (`h < 0`) gives `Q_rxn > 0` (heating). See Technical
Reference §6.6.

> **Important — opposite to ThermaKin.** ThermaKin2Ds publishes heats of
> reaction with the *opposite* sign (there `h > 0` is exothermic; Gpyro V2 and FDS
> use the sign of this package). When you port parameters from a ThermaKin input file,
> **flip the sign of every heat of reaction.** The shipped examples annotate this
> conversion explicitly; e.g. a ThermaKin "+2.78E6 J/kg" (exothermic there)
> becomes `h = -2.78e6` here (exothermic in this convention) — and a ThermaKin
> "−2.78E6 J/kg" (endothermic there) becomes `h = 2.78e6` here (endothermic in
> this convention). In both cases the rule is the same: flip the sign.

### Constant heat (the common case)

Pass a plain number; it is wrapped as a `ConstantProperty`:

```julia
# Endothermic pyrolysis (absorbs heat).
Reaction(:decomposition, :virgin => :gas; A = 1.5e14, E = 2.03e5, h = 820e3)

# Exothermic char-forming step (releases heat) — note the negative h.
Reaction(:exo_step, :int4 => (:char, :gas);
         A = 6.4e0, E = 56e3, h = -3.26e2, yields = (0.74, 0.26))
```

### Temperature-dependent heat

Pass a two-tuple `(a, b)` for an affine `h(T) = a + b·T` (a `LinearProperty`), or
any of the property-function types from Chapter 3:

```julia
# h(T) = 870e3 + 100*T  J/kg  (h > 0 = endothermic)
Reaction(:decomp, :virgin => :gas; A = 8.5e12, E = 188e3, h = (870e3, 100.0))
```

### State-dependent heat

A heat that depends on the composition as well as the temperature is a
`StateDependentProperty`, whose closure receives the temperature `T` and the full
concentration tuple `ξ`; the kinetics evaluator passes `ξ` automatically. A pyrolysis
heat that changes with the conversion is the usual case (§3.3.2):

```julia
Reaction(:pyrolysis, :wood => (:char, :gas);
         A = 1e10, E = 150e3, h = heat_pyrolysis, yields = (0.25, 0.75))
```

The closure indexes `ξ` by component position, so its indices must match the slots in
the `components` tuple. The heat of drying is not a reaction heat: the phase change of
§4.14 takes the latent heat at the local temperature from the water's and the vapour's
heat capacities and adds the heat of sorption of its isotherm. See Technical Reference
§6.6 and Chapter 3 for the property-function types.

---

## 4.9 Recovering `A` and `E` from TGA data (FDS-style recipe)

A common practical task is fitting Arrhenius parameters to a single-step
thermogravimetric analysis (TGA) curve. The FDS approach uses two readouts from a
constant-heating-rate TGA run: the **peak-rate temperature** `T_p` (K, where the
mass-loss rate is maximal) and the **peak reaction rate** `r_p` (s⁻¹, the
maximum of the normalized mass-loss rate `−(1/m_0) dm/dt`; a curve reported per
kelvin is multiplied by the heating rate `β_h` in K·s⁻¹). For a first-order
reaction of a pure material the standard estimates are

```
E ≈ e · r_p · R_g · T_p² / β_h
A ≈ e · r_p · exp(E / (R_g · T_p))
```

where `e ≈ 2.71828` is Euler's number and `R_g = 8.314462618` J·mol⁻¹·K⁻¹
(Technical Reference §6.10.3 gives the general form with the initial mass
fraction). As a
runnable example, suppose the TGA peak is at `T_p = 640 K` with a heating rate of
10 K·min⁻¹ and a peak fractional mass-loss rate of 0.012 K⁻¹:

```julia
const R_g = 8.314462618    # J/(mol·K)

β_h = 10.0 / 60.0          # heating rate, K/s  (10 K/min)
T_p = 640.0                # peak-rate temperature, K
r_p = 0.012 * β_h          # peak reaction rate, s⁻¹  (0.012 K⁻¹ × β_h)

E = exp(1) * r_p * R_g * T_p^2 / β_h   # J/mol  (≈ 111.1 kJ/mol)
A = exp(1) * r_p * exp(E / (R_g * T_p)) # s⁻¹    (≈ 6.3e6 s⁻¹)

rxn = Reaction(:decomposition, :virgin => :gas; A = A, E = E, h = 500e3)
```

These are first-pass estimates (a first-order TGA integrated with these values
peaks at 640 K with a peak rate about 9 % above `r_p`, the error of the
approximation behind the formulas); for production fits, refine `A`, `E`, and `h`
against the measured curve using the sensitivity / inverse-analysis tooling (User
Guide Chapter 13). See Technical Reference §6.10 for the relationship to the FDS,
ThermaKin, and Gpyro V2 kinetic formulations.

For a transferred reaction, also compare the rate over the relevant
temperature and conversion range. ThermaKin2Ds reaction extent may require
normalization; Gpyro V2 reaction order can depend on cumulative available
mass; FDS rates can include oxygen and temperature factors absent here, and its
order acts on the concentration, not the conversion.
Technical Reference §6.10 gives the mappings and their limits. A matching
`A` and `E` pair alone does not establish matching kinetics.

For a published parameter set with `n ≠ 1`, use `A` unchanged from a Kinetics Neo
or a single-step Gpyro fit, and give `basis = 1.0` for a fit normalised to the
total initial mass (an Aria/Sierra parallel or series member). A Gpyro series
scheme with `n ≠ 1` on an intermediate does not transfer: its cumulative mass
accounting is a different convention.

---

## 4.10 The depletion limiter

As a reactant concentration approaches zero, a bare Arrhenius rate can still try
to react at a finite speed, which makes implicit solvers stiff — and for a
zero-order fit it would keep consuming reactant straight through zero. An
implicit solver also evaluates trial states on which a concentration is
slightly negative. Pyrolysis.jl therefore multiplies the rate, per reactant, by
a one-sided factor and evaluates the order's power on a finite base:

```
first order:      r ∝ b(ξ) · g(ξ / threshold)
any other order:  r ∝ ξ_ref · b(x)^n · g(x / conversion_threshold),   x = ξ/ξ_ref

g(x) = 0                                   for x ≤ 0
g(x) = (s − 2y) t³ + (3y − s) t²           for 0 < x < join,  t = x/join,
                                           y = tanh(join), s = join·sech²(join)
g(x) = tanh(x)                             for x ≥ join

b(ξ) = base_scale · ln(1 + e^{ξ/base_scale})
```

The onset `g` has zero value and zero slope at `x = 0` and matches `tanh` and
its slope at `x = join`, so it is C¹ everywhere. The rate and every derivative
of it are exactly zero at and below zero concentration, for every order
`n ≥ 0`, including zero order: an absent or negative trial concentration is
never consumed. The base `b(ξ)` equals `ξ` to within `base_scale · ln 2` and is
finite for every real `ξ`, so the derivative of the power stays finite at
depletion for fractional orders. Far above the threshold the factor rounds to
one and the bare Arrhenius rate is recovered: the relative deficit is
`2 e^{−2ξ/threshold}`, below 4 % at `2·threshold` and below 5e-9 at
`10·threshold`, and the factor is exactly 1 from `20·threshold`.

For a reaction of order other than one the same factor acts on the conversion, on
the dimensionless scales `conversion_threshold` and `conversion_base`: a
concentration scale would never engage on a moving mesh, where a pure reactant's
concentration stays at its bulk density. The onset is exactly one for
`x ≥ 20 conversion_threshold` at `join ≤ 20`.

The limiter is configured by the `DepletionLimiter` type (exported at the top
level, and by the `Physics` and `Materials` submodules):

```julia
DepletionLimiter(; threshold = 1.0, join = 1.0, base_scale = 1e-8, enabled = true,
                 conversion_threshold = 1e-3, conversion_base = 1e-8)
```

| Field | Meaning | Units | Default |
|---|---|---|---|
| `threshold` | Concentration scale of the roll-off, first order | kg·m⁻³ | `1.0` |
| `join` | Where the onset joins `tanh`, in units of its threshold | – | `1.0` |
| `base_scale` | Scale of the finite power base, first order | kg·m⁻³ | `1e-8` |
| `enabled` | Apply the onset factor | – | `true` |
| `conversion_threshold` | Conversion scale of the roll-off, other orders | – | `1e-3` |
| `conversion_base` | Conversion scale of the finite power base, other orders | – | `1e-8` |

`threshold`, `join`, `base_scale`, `conversion_threshold` and `conversion_base`
must be positive (an `ArgumentError` otherwise). With `enabled = false` the onset factor is one and only the finite
base remains: an order-zero reaction then runs at its full rate at any
concentration, and an absent reactant reacts at the rate of a `base_scale`
concentration; the integrator's admissibility check is then the only guard.

The limiter is a property of the **material**, not of individual reactions or
of `solve`: the default `DepletionLimiter()` is applied to every rate the
solver evaluates, and a custom one is passed with the `Material` constructor's
`depletion_limiter` keyword,

```julia
material = Material(name = …, components = …, reactions = …,
                    depletion_limiter = DepletionLimiter(threshold = 0.1))
```

The reaction kernel reads `material.depletion_limiter` for every rate
evaluation, and with an enabled limiter it skips a cell in which every reaction
lacks its reactant (that cell's rates and their derivatives are exactly zero).
**When to tune:** the default `threshold = 1.0` kg·m⁻³ is appropriate for most
condensed-phase materials, whose concentrations are hundreds to thousands of
kg·m⁻³. A lower threshold keeps the kinetics closer to the bare rate law near
depletion, which matters for genuinely dilute species (e.g. a trace intermediate at
a few kg·m⁻³); a higher one damps the stiffness of a vanishing reactant. See
Technical Reference §6.3.

You can evaluate a single rate with a custom or disabled limiter for testing,
and the onset itself with `one_sided_factor`:

```julia
using Pyrolysis
using Pyrolysis.Physics: reaction_rate, one_sided_factor   # exported by Physics only

rxn = Reaction(:decomp, 1 => 2; A = 1e10, E = 150e3, h = 5e5)
r      = reaction_rate(rxn, (0.5, 0.0), 700.0)   # the default limiter
r_bare = reaction_rate(rxn, (0.5, 0.0), 700.0; limiter = DepletionLimiter(enabled = false))
one_sided_factor(2.0, 1.0)                        # g(2) = tanh(2) ≈ 0.964
```

`reaction_rate(rxn, ξ, T; limiter)` takes a resolved (index-form) reaction, the
concentration `NTuple` of the cell and its temperature; without `limiter` it
uses `DepletionLimiter()`, not the material's. It refuses an order other than one,
which needs a reference concentration: `reaction_rate(rxn, ξ, T, ξ_ref; limiter)`,
with `ξ_ref` finite and positive.

---

## 4.11 Assembling reactions into a material

Reactions are passed to `Material(...)` as a tuple via the `reactions` keyword.
The components tuple comes first (so symbolic names can be resolved), and the
reaction tuple may mix heterogeneous reaction types (different orders, product
counts, heat-property types) without penalty:

```julia
using Pyrolysis

material = Material(
    name = :PMMA,
    components = (
        SolidComponent(:virgin, ρ = 1190, φ=.01, c = 1420, k = 0.21, ε = 0.86, λ=1e-5),
        SolidComponent(:char,   ρ = 5.0, φ=.01, c = 1000, k = 0.10, ε = 0.95, λ=1e-5),
        GaseousComponent(:MMA,  M = 0.10012, c = 1500, k = 0.02,),
    ),
    reactions = (
        Reaction(:decomposition, :virgin => (:char, :MMA);
                 A = 1.5e14, E = 2.03e5, h = 820e3, n = 1.0,
                 yields = (0.002, 0.998)),   # 0.2% char, 99.8% gas
    ),
)
```

A material can also have **no reactions** — pass `reactions = ()` (the default) for
a pure heat-conduction problem. `Material(...)` resolves a reaction given by
component names (a name that matches no component throws); integer component
indices are range-checked when `solve` validates the problem (§3.7). Chapter 3
covers the rest of the `Material` constructor (components, mixing rules,
lateral-shrinkage law).

---

## 4.12 Validating reactions

The constructor validates every reaction, whichever way its components are given,
and raises an `ArgumentError` on any of:

- a `yields` tuple whose length differs from the product count;
- a negative yield, or yields that do not sum to 1.0 within `1e-10`;
- a negative order `n`;
- a `gate_width` that is not finite and positive;
- a `basis` outside `(0, 1]`, or a `basis` at first order.

```julia
Reaction(:charring, 1 => (2, 3); A = 1e15, E = 200e3, h = 500e3, yields = (0.25, 0.70))
# ERROR: ArgumentError: Reaction :charring violates the mass balance: the yields sum to 0.95, not 1
```

Mass conservation is enforced by the single-reactant construction convention
(§4.3), not by a projection during the solve, so the check is for catching setup
mistakes. See Technical Reference §6.9.

---

## 4.13 Worked example: a single-step endothermic decomposition

Putting it together — a one-reaction PMMA-like material, evaluated at a single
cell state to show the rate, heat source, and species sources:

```julia
using Pyrolysis
# `reaction_rate` lives in the Physics submodule and is exported from it, but is
# not re-exported at the top level — bring it into scope explicitly.
using Pyrolysis.Physics: reaction_rate

# Three components: virgin solid, char residue, gas product.
virgin = SolidComponent(:virgin, ρ = 1190, φ=.01, c = 1420, k = 0.21, ε = 0.86, λ=1e-5)
char   = SolidComponent(:char,   ρ = 5.0, φ=.01, c = 1000, k = 0.10, ε = 0.95, λ=1e-5)
gas    = GaseousComponent(:MMA,  M = 0.10012, c = 1500, k = 0.02,)

rxn_spec = Reaction(:decomposition, :virgin => (:char, :MMA);
               A = 1.5e14,     # s⁻¹
               E = 2.03e5,     # J/mol
               h = 820e3,      # J/kg  (positive ⇒ endothermic ⇒ cools)
               n = 1.0,
               yields = (0.002, 0.998))

material = Material(name = :PMMA, components = (virgin, char, gas), reactions = (rxn_spec,))
rxn = material.reactions[1]                          # the resolved reaction

# Evaluate the rate at one cell state (concentrations in kg/m³, T in K).
T_cell = 700.0
ξ_cell = (1000.0, 0.0, 0.0)                         # (virgin, char, MMA)
r = reaction_rate(rxn, ξ_cell, T_cell; limiter = material.depletion_limiter)  # kg·m⁻³·s⁻¹ (≈ 106.7)

Q_rxn = -rxn.heat(T_cell, ξ_cell) * r              # W·m⁻³  (= -h·r); endothermic ⇒ < 0
S = (-r, 0.002 * r, 0.998 * r)                     # species sources (virgin, char, gas)
@assert isapprox(S[2] + S[3], r; rtol = 1e-12)     # product mass = consumed mass
```

`r` is the volumetric reaction rate, `Q_rxn = −h·r` is the volumetric heat source
(negative here because the reaction is endothermic), and the species sources `S`
conserve mass (the products' generation balances the reactant's consumption).
The solver performs this computation in every cell with the material's
limiter at the cell's trial temperature and multiplies the sources by the cell
volume, since the component masses are the states; see Technical Reference §6.8.

---

## 4.14 Wet materials: the phase change of moisture

Water held in wood is not dried by a reaction. A `PhaseChange` exchanges it with its
vapour in both directions: the water evaporates or desorbs where its vapour stands
below the equilibrium pressure, and the vapour condenses or is resorbed where it
stands above, so the vapour driven inward from a drying front returns to the wood
ahead of it and the cold side holds near the temperature at which the bound water's
equilibrium pressure meets the pore pressure. The rate relaxes the pore vapour toward
equilibrium,

```
ω_v = K (ξ_v_eq − ξ_v),    ξ_v_eq = φ M a(X, T) p_sat(T) / (R T),
```

with `X` the moisture content (the water over its sorbing solids), `a` the activity of
the isotherm, `p_sat` the saturation pressure of water and `φ` the pore fraction. The
heat per kilogram evaporated is the latent heat at the local temperature, built from
the water's and the vapour's heat capacities, plus the isotherm's heat of sorption;
condensation returns it (Technical Reference §6.7).

### 4.14.1 Declaring it

```julia
water  = LiquidComponent(:water; ρ = 1000.0, c = 4180.0, k = 0.60)
vapour = GaseousComponent(:vapour; M = 0.018015, c = 1900.0, k = 0.025)

drying = PhaseChange(:moisture, :water => :vapour;
                     activity = CAST_SPRUCE,      # the softwood isotherm
                     sorbents = (:wood,))         # the solids that hold the water

wet_wood = Material(name = :wet_wood,
                    components = (wood, char, water, vapour, gas, air),
                    reactions = (pyrolysis,),
                    phase_changes = (drying,))
```

| Keyword | Meaning | Default |
|---|---|---|
| `activity` | the isotherm: `CAST_SPRUCE` (softwoods), `CAST_BEECH` (hardwoods), `CASTIsotherm(β₁, …, β₆)` for another fit, `FreeLiquid()` for water the solid does not hold, `ActivityFunction(f)` for a measured `f(X, T)` | required |
| `sorbents` | the solids that hold the water, as names or indices, or `name => weight` pairs; the moisture content is the water over `Σ weight × ξ` | required |
| `saturation` | the saturation pressure [Pa] as a function of `T` | `WATER_SATURATION` (IAPWS-95) |
| `latent_heat` | the latent heat at 298.15 K [J/kg] | `2.4417e6`, water's |
| `exchange_rate` | `K` [1/s], the inverse relaxation time of the pore vapour | `1e3` |

The sorbents have no default: a wood and its intermediates hold water, a char holds
little or none, so name them. Building the `Material` refuses a liquid that is not a
`LiquidComponent`, a vapour that is not a `GaseousComponent` with a molar mass, a
sorbent that is not a solid or is named twice, and two phase changes of one liquid.
The vapour of a phase change is not dry pyrolysis gas: if the pyrolysis reactions
produce water vapour too, give it a species of its own (Technical Reference §4.6.4).

### 4.14.2 The three inputs of a wet deck

1. **The isotherm.** `CAST_SPRUCE` for softwoods and `CAST_BEECH` for hardwoods, the
   fits of Dietenberger, Glass and Boardman (2024). Above the moisture content at
   which the isotherm reaches saturation (29 % at 25 °C, 19 % at 100 °C for spruce)
   the water is free and its vapour saturated.
2. **The ambient humidity.** An open face exchanges vapour with its reservoir both
   ways, so the reservoir names the vapour: at a relative humidity `RH` its mole
   fraction is `RH * WATER_SATURATION(T∞) / P` (§5.3.2). A reservoir in equilibrium
   with the initial moisture keeps a conditioned sample at rest until the heater acts.
3. **The transfer coefficient of the wood.** The water moves as bound water in the cell
   walls, and the lumped transfer coefficient `λ` of the virgin wood stands for that flux
   along the column. Across the grain its measured size rises about thirtyfold from 5 to
   18 % moisture: about `5e-7` m²/s suits 10–12 %, and 15–20 % wants two to four times
   that. Along the grain it is 2–100 times larger, about ten times near 20 % moisture
   (Technical Reference §9.2.1). It sets the drying rate; the permeability matters
   less.

### 4.14.3 The equilibrium start

The pore gas starts in equilibrium with the water, the background gas making up the
pressure:

```julia
ξc    = (ξ_wood, 0.0, ξ_water, 0.0, 0.0, 0.0)   # the condensed composition
p_v   = equilibrium_vapour_pressure(wet_wood, ξc, T₀)
ξ_v   = equilibrium_vapour_concentration(wet_wood, ξc, T₀)
ξ_air = background_gas_concentration(wet_wood, :air, ξc, T₀; P = 101325.0 - p_v)
x_v∞  = p_v / 101325.0                           # an ambient in equilibrium with it
```

The helpers read the condensed entries of `ξc` only; `phase_change = :name` picks one
when the material has several. A start off equilibrium is admissible and relaxes in
about `1/K`; `setup` warns when it is more than 1 % off, naming the cell farthest from
it (Chapter 15).

### 4.14.4 The exchange rate and the cost

Local equilibrium is the model, so `K` has only to be large enough that the results
stop depending on it. On `examples/07`, `K` from `1e2` to `1e4` 1/s moves the back face
by at most 0.36 K and leaves the peak mass-loss rate unchanged to five digits; it sets
how far the vapour runs above equilibrium (59, 11 and 1.5 % at its worst) and the cost
(0.85 and 1.29 times the steps of the default). Keep the default unless a convergence
check on your own deck says otherwise; a diffusion time short against the water's own
response time, as in a thin sorption sample, is where it matters (Technical Reference
§6.7.5).

A wet deck costs more than a dry one. In `examples/07` the phase change takes about
twice the steps of the same deck dried by a one-way `Reaction`, each step about 15 %
dearer. Its ledger closures at the default tolerance are the integration error of the
trace vapour multiplied by `K`, `1e-6` to `4e-4` on the validation decks; a closure
meant to say something about a wet deck needs `reltol = 1e-8` or tighter (§9.8). A deck
whose pores start with one gas alone, at the boiling point or in steam, is fragile in
the enthalpy form, since the absent gas is held only to the cell's mass tolerance:
tighten the solve. The solution reports the gross evaporation and condensation
(`extras.evaporation_rate`, `extras.condensation_rate`, §9.3).

### 4.14.5 A one-way drying reaction

A `Reaction` out of a liquid remains available to transcribe another code's deck
(`examples/08_pressure_treated_wood_cone.jl` carries ThermaKin's water step). It has no
vapour pressure in it: it dries whatever the vapour around it, never condenses, and is
admissible only while its rate at the ambient temperature is negligible over the test
(Technical Reference §6.11).

---

## 4.15 A reaction held back by its gas: the vapour-pressure limit

A hydrate that gives off water vapour, or a carbonate that gives off carbon dioxide,
slows as that gas builds up in its pores and stops at the reaction's equilibrium
pressure. A `VapourPressureLimit`, passed as a reaction's `limit`, multiplies the
rate by a factor of the gas's partial pressure in the cell's pores:

```
r = r_T · (p_ref / max(p, p_floor))^m · f(1 − (p / p_eq(T))^n)

p = ξ_g R T / (φ M),    p_eq(T) = exp(a − b/T),    p_ref = 101325 Pa
```

with `r_T` the rate without the limit (Arrhenius, order, depletion limiter and
gates), `ξ_g` the gas's bulk concentration, `φ` the pore fraction (the one the gas
transport uses, so liquid in the pores reduces it), `M` the gas's molar mass, `m` the
pressure order, `n` the equilibrium order and `f` a smooth clamp to `[0, 1]` with
corners of width `w`. The clamp is 1 with no gas, about `w·log 2` at `p_eq` (0.014 at
the default width), and falls as `exp((1 − (p/p_eq)^n)/w)` above it.

### 4.15.1 Declaring it

```julia
# Dihydrate of calcium sulfate giving off steam; p_eq is 1 atm at 99 °C
dehydration = Reaction(:dihydrate, :gypsum => (:hemihydrate, :steam);
                       A = 6.17e9, E = 90.8e3, h = 5.73e5, yields = (0.85, 0.15),
                       limit = VapourPressureLimit(:steam; a = 29.6212, b = 6738.4))
```

| Argument | Meaning | Default |
|---|---|---|
| `gas` (first, positional) | the gas, by name or index: a `GaseousComponent` with a molar mass that the reaction produces | required |
| `a` | `log p_eq` at infinite temperature [log Pa] | required |
| `b` | the slope of `log p_eq` against `1/T` [K], `≥ 0` | required |
| `width` | the clamp's corner width `w`, in `(0, 0.1]` | `0.02` |
| `pressure_order` | `m`, `≥ 0` | `0` |
| `equilibrium_order` | `n`, `> 0` | `1` |
| `p_floor` | the pressure [Pa] below which the pressure factor is held | required when `m > 0` |

An equilibrium line given as its temperature `T_eq` at 1 atm and its slope `b` has
`a = log(101325) + b / T_eq`. Building the `Material` resolves the gas and copies in
its molar mass; it refuses a limit on a component that is not a gas, on a gas the
reaction does not produce, or by a name two components share.

### 4.15.2 The plain limit and the accommodation function

With the defaults `m = 0` and `n = 1` the factor is `f(1 − p/p_eq)`, never above 1:
the reaction runs at its own rate in a dry pore and stops at `p_eq`. Other orders give
the accommodation function of Koga and co-workers, `(P°/p)^m [1 − (p/P_eq)^n]`
(Iwasaki, Zushi and Koga 2022, eqns 9 and 17), whose orders for the dehydration of
calcium sulfate hydrates were fitted to water vapour pressures of 0.18–11.13 kPa, each
step over a narrower range. With them:

- For `m > 0` the factor exceeds 1 at low pressure, up to `(101325/p_floor)^m` at
  `p = 0`. `A` is then the rate constant at 1 atm of the gas, not the rate without it,
  so a deck fitted with the orders must keep them.
- `(p_ref/p)^m` grows without bound as `p → 0`, so below `p_floor` it is held at its
  value there, and the factor's slope in `p` jumps at the floor. Take `p_floor` as the
  lowest pressure of the data the orders came from. It is part of the fitted model: a
  fit and the simulation that uses its parameters need the same floor.
- For `n ≠ 1` the corner width is a fraction of `(p/p_eq)^n`, about `w·p_eq/n` in
  pressure.

### 4.15.3 Where it acts, and what it leaves out

The factor is read where the reaction kernel evaluates the rates, from the cell's trial
temperature, pore fraction and gas concentration, so the Jacobian couples a limited step
to its gas and, through the pore fraction, to every condensed mass of its cell. Steam
beside liquid water sits near the water's saturation pressure: a dehydration whose
`p_eq` is below that waits for the water to go, and above the temperature where the
two curves cross it runs beside the liquid.

The limit leaves out the reverse reaction (above `p_eq` the step stops but does not
take the gas back up: no rehydration on cooling, no recarbonation), any equilibrium
curve but `exp(a − b/T)`, and a second gas: a limit reads one gas, so a decomposition
whose equilibrium involves two gases at once is outside it. Technical Reference §6.1.3
gives the factor's numerics.

---

## 4.16 Summary and limitations

- A `Reaction` is `A·exp(−E/R_gT)·ξ` at first order and
  `A·exp(−E/R_gT)·ξ_ref·xⁿ` on the conversion otherwise, `A` in s⁻¹ for every order,
  times the limiter's onset, with smooth `T_min`/`T_max` gates of width
  `gate_width` and a heat of reaction `h`.
- Reference components by **symbol** (recommended) or integer index; a reaction
  has any number of products, and its `yields`, one per product, must sum to
  **1.0**, enforced at construction.
- **Sign convention: `h > 0` is endothermic, `h < 0` is exothermic** — opposite
  to ThermaKin; flip the sign when porting ThermaKin parameters.
- Only **single-reactant** reactions are supported; build multi-step schemes as
  chains of single-reactant reactions. Multi-reactant (e.g. O₂-dependent)
  kinetics, temperature-dependent `A`, and pressure-dependent rate constants are
  not supported (Technical Reference §6.11).
- A rate can depend on the partial pressure of a gas the reaction gives off,
  through a **`VapourPressureLimit`** (§4.15): plain, it stops the step at its
  equilibrium pressure; with orders, it is Koga's accommodation function, and a
  pressure order needs a `p_floor`. It has no reverse reaction and reads one gas.
- The **depletion limiter** (default `threshold = 1.0` kg·m⁻³, and
  `conversion_threshold = 1e-3` for orders other than one) is applied
  automatically: each reactant's rate factor is exactly zero at and below zero
  mass and joins `tanh` above it. It is rarely tuned; lower it only for genuinely
  dilute species and raise it only to relieve stiffness near full conversion.
- An order other than one reads one conversion per cell, so each cell must keep its
  material. Besides gas reactants, gas-fed lineages and external mass sources
  (§4.5), such a solve refuses any correction. Deactivation
  works on a line: below order one a cell empties in finite time, so turn it on for
  a column that burns through. Its threshold reads the reactive inventory, as at
  every order, and defaults to a tenth of the limiter's `conversion_threshold`; a
  cell that would keep 1 % or more of its volume, as a char layer does, is not
  tested and stays (§7.3.3, §10.4, Technical Reference §6.11). Without deactivation a cell that empties stalls the solve there.
- **Moisture is a `PhaseChange`** (§4.14), with these limits: below fibre saturation it
  is tested on the temperatures of drying wood, the cold-side plateau and the water lost
  along the grain, while across the grain the water lost falls short and in both
  directions the model builds a moisture bank no measurement shows; the transfer
  coefficient is a constant (Technical Reference §18.6.3); above fibre saturation free water has no capillary
  flow, and as one inventory with the bound water it swells a moving mesh where it
  condenses; one isotherm serves sorption and desorption, with no hysteresis.

For the mathematics behind the rate law, the smooth gates, the depletion limiter,
the stoichiometric sources, and the heat-source assembly, see Technical Reference
§6 (Reaction Kinetics and Stoichiometry). For defining the components a reaction
acts on, see Chapter 3 (Defining Materials, Components, and Properties).

---

# 5. Boundary and Initial Conditions

Boundary conditions (BCs) tell the solver how heat and gas enter and leave the
domain through each boundary tag of its mesh, the two ends of a line or the sides
of a mesh of two or three dimensions; initial conditions set the temperature and
composition at `t = 0`.
This chapter shows how to build a `BoundaryConditionSet`, the complete catalogue
of thermal, mass, and pressure BCs with every field and default,
how the surface energy balance is solved, and how to specify initial
temperature and concentration profiles. The physics and derivations behind each
BC live in the Technical Reference §12 (and the radiation models in §8); this
chapter is about *how to specify them correctly*.

> **Coordinate and sign reminders** (see Technical Reference §2). The axial
> coordinate is `z`. `z = 0` is the **bottom / substrate** (tag `:bottom` by
> default); `z = L` is the **top / exposed surface** (tag `:top` by default). Heat normally enters from the top. For *all* BCs in this package the
> sign convention is: **positive flux = into the domain** (heating, or mass
> entering). A gas escaping out of the top therefore has a *negative* boundary
> mass flux in the BC's own convention.

---

## 5.1 The `BoundaryConditionSet`

All boundary conditions are bundled in a single tag-keyed container,
`BoundaryConditionSet`. It holds two kinds of BC — **thermal** and **mass** —
each as a `NamedTuple` keyed by the mesh's boundary tags (`:top` and `:bottom`
on a line built with the default tags), and the **symmetry** tags, the
boundary tags of planes the solution is even across, which take no condition
(§5.1.1):

```julia
using Pyrolysis

bc_set = BoundaryConditionSet(
    thermal = (top    = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),
               bottom = AdiabaticBC()),
    mass    = (top    = AmbientGasBC(GasReservoir(P=0., T=300.)),
               bottom = ImpermeableBC()),
)
```

The set holds exactly the tags it names. A boundary tag of the mesh that it
does not name is **adiabatic** (`AdiabaticBC()`) and **impermeable**
(`ImpermeableBC()`), so the set above is the same as

```julia
bc_set = BoundaryConditionSet(
    thermal = (top = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)),),
)
```

(note the trailing comma: a one-element `NamedTuple` needs it), and
`BoundaryConditionSet()` leaves every face of the mesh insulated and
gas-tight.

Key facts about the constructor:

- **Read a condition by tag with `thermal_condition` and `mass_condition`.**
  A named condition is a field of its kind (`bc_set.thermal.top`), but a
  field read fails on a tag the set does not name. `thermal_condition(bc_set,
  tag)` and `mass_condition(bc_set, tag)` return the condition of any tag,
  named or not: `thermal_condition(bc_set, :bottom)` is `AdiabaticBC()` for
  the second set above.
- **Type checking is enforced at construction.** Passing a mass BC into a
  thermal slot (or vice-versa) throws an `ArgumentError` immediately.
- **It is type-stable.** Each tag's condition is a concrete type, so the
  residual specializes on it statically.
- **The tags are the mesh's.** A line has the tags its constructor gives its
  two end faces, `:bottom` and `:top` unless you name others (§6.2), and a
  mesh of two or three dimensions those of its generator (§6.8); no tag is
  required. `validate_problem` and `setup` refuse a set that names a tag
  the mesh does not have, under `thermal`, `mass` or `symmetry`, with an
  `ArgumentError` naming it and the mesh's tags. The `:axis` of a meridian
  section takes no condition, and a symmetry tag takes none either (§5.1.1).

The set is then handed to `PyrolysisProblem` via the `bc_set` keyword:

```julia
problem = PyrolysisProblem(
    mesh = mesh,
    material = material,
    bc_set = bc_set,
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1190.0, z -> 0.0],
    tspan = (0.0, 100.0),
)
```

> **Note on mesh motion and radiation.** The `BoundaryConditionSet` has the
> `thermal` and `mass` conditions and the `symmetry` tags, and nothing else.
> Mesh motion needs no BC at all — it follows from the physics (§5.7), a
> symmetry tag of a moving mesh holding its nodes' normal velocity at zero
> (§5.1.1) — and there is no radiation BC type: external incident
> radiation (cone heater, panel) is specified as a **thermal** BC
> (`RadiativeFluxBC`, §5.2.6), and the radiation model chooses where it is
> absorbed (§5.6).

### 5.1.1 Symmetry planes and the axis

A plane the solution is even across, the mid-plane of a half domain for one, is declared
by its boundary tag in the set's `symmetry` keyword, a tag or a tuple of tags:

```julia
bc_set = BoundaryConditionSet(
    thermal  = (top = HeatFluxBC(30e3), right = ConvectiveBC(h = 10.0, T_inf = 300.0)),
    symmetry = (:left,),
)
```

A symmetry tag is adiabatic and impermeable and takes no condition of either kind: a set
that also names it under `thermal` or `mass` is refused (`the symmetry tag :left takes no
condition: a symmetry plane is adiabatic and impermeable`), and the tag must be one of
the mesh's, as every tag of the set. It differs from a face the set leaves adiabatic in
the conduction gradient. On a mesh of two or three dimensions whose faces are not all
aligned with the transport (§6.8.4) the conduction fits each cell a least-squares
temperature gradient to its neighbours' centres, which the face fluxes read (Technical
Reference §13.6.4); across a symmetry face the fit also takes the datum of the cell's
mirror image, which lies twice the centre-to-face distance away along the normal at the
cell's own temperature, so a half domain's cells have the full domain's rows. An
`AdiabaticBC` face adds nothing to the fit. The datum holds the gradient along
the normal at zero, which states that no heat crosses the face where the conductivity
turns a gradient along the normal into a flux along it: everywhere for an isotropic
material, and for a material conducting along its axes under an orientation (§6.8.5)
where the face's normal is a principal direction of its conductivity tensor `K` at the
face. `setup` checks this at every face of a symmetry tag or of the axis, on the aligned
mesh as on any other, with the frame at the face's centre. The normal must be a principal
direction of each group of the material's axes that share one conductivity law, to an
absolute `1e-8`, so that it is one whatever the conductivities along the axes (`the
face … of :left takes the mirror
datum, but its normal is not a principal direction of the material's frame there`); and
at the start, with the conductivities of the face's cell at the initial temperature and
composition, the part of `K n` along the face must be within `1e-8` of `|K n|` (`the
face … of :left takes the mirror datum, but at the start the material's conductivities
turn the flux through it off its normal: the tangential part is … of the flux, above
1.0e-8`). The mirror datum is then exact to `1e-8` of the flux at the start, and at a
later state of a fixed mesh to `1e-8` times that state's ratio of the largest to the smallest
conductivity along the axes; on a moving mesh, whose frames follow the solid, only the
start is tested. Where gas moves, the normal must also be a principal
direction of each group of axes that share a permeability and a gas transfer coefficient
law, to the same `1e-8`, whatever the conductivity (`the face … of :left takes the
mirror datum, but its normal is not a principal direction of the material's frame there
for the gas transport coefficients`). A frame with an axis along the plane's normal
passes, as does any orientation of a material with one conductivity law and, where gas
moves, one permeability and one gas transfer coefficient law along every axis. On a
fixed mesh aligned with the transport no cell fits a gradient: a symmetry face conducts
nothing, as an adiabatic one does, and the temperature reported at it is its cell's.

On a moving mesh of two or three dimensions the velocity component of the tag's nodes along
its normal is held at zero under either closure (§8.7) and under a prescribed mesh velocity,
so the plane stays in place. Every face of the tag must then share one normal (`the symmetry
tag :… is not a plane: a symmetry face of a moving mesh must be`), at any angle to the
coordinate axes. Under the column closure the plane contains the columns of its nodes, or is
normal to them and holds their end at rest; one that crosses them obliquely is refused
(§15.2.3). Under a prescribed mesh velocity the normal must be a coordinate axis (`the
symmetry tag :… is not normal to a coordinate axis: under a prescribed mesh velocity a
symmetry face must be`), and so it must under a lateral shrinkage law (§7.6.2). On a line a
symmetry tag is an adiabatic, impermeable tag, as one the set does not name.

The axis of a meridian section (§6.8) is a symmetry line the mesh carries itself. Its
faces, which the mesh constructor tags `:axis`, have zero area: the axis carries no flux
and takes no condition and no declaration. `setup` refuses a set that names it under
`thermal` or `mass` (`the axis :axis takes no boundary condition: its faces have no
area`) or under `symmetry` (`the axis :axis is a symmetry line of the mesh: it is not
declared one`). The cells on the axis take the mirror datum in their gradient fits, as a
symmetry face's cells do, which there states `∂T/∂r = 0` at `r = 0`; under an
orientation the axis faces are checked as a symmetry face is, the radial direction being
their normal, with the same messages naming `:axis`; and on a moving mesh the radial
velocity component of every node on the axis is held at zero, so those nodes stay at
`r = 0`. The solution still reports the axis as a tag (§9.2): `boundary_area[:axis]` is zero,
`boundary_T[:axis]` is the plain mean of the temperatures of the cells on the axis, each
at its centre (half a cell from the axis, not at `r = 0`), and
`boundary_position[:axis]` reads `-0.0`. `surface = :axis` is refused, the surface
series dividing by the surface's area; `back = :axis` is accepted.

---

## 5.2 Thermal boundary conditions

Thermal BCs are subtypes of `AbstractThermalBC`. They are the heat-side input to
the **surface energy balance** that the solver closes by a Newton iteration for
the surface temperature `T_s` (§5.4). Every flux is reported with the **positive
= into domain** convention.

| BC type | Physical flux `q_BC` | Key parameters (defaults) |
|---|---|---|
| `AdiabaticBC` | `0` | — |
| `HeatFluxBC` | `q(t)` (prescribed) | `flux` |
| `ConvectiveBC` | `h·(T_∞ − T_s)` | `h`, `T_inf` |
| `RadiativeBC` | `ε_eff·σ·(F·T_∞⁴ − T_s⁴)` under `SURFACE_ABSORPTION`; zero at the face under `RADIATIVE_TRANSFER` | `ε` (`nothing`), `T_inf`, `F` (`1.0`) |
| `RadiativeFluxBC` | `a·q_inc` (model-dependent) | `flux`, `absorptivity` (`nothing` ⇒ `a_eff`) |
| `DirichletThermalBC` | enforces `T_s = T` | `T` |
| `CombinedThermalBC` | `Σ_i q_BC,i` | built via `+` |

All exported by `using Pyrolysis`.

### 5.2.1 `AdiabaticBC` — perfect insulation

```julia
bc = AdiabaticBC()
```

Zero heat flux. This is the default for every tag the set does not name (both
faces of a line) and the usual choice for the substrate (back face) in a
cone-calorimeter idealization where the sample is mounted on insulation. On a
mesh of two or three dimensions whose cells fit temperature gradients (§6.8.4)
an adiabatic face adds nothing to its cell's gradient fit; a symmetry tag,
adiabatic as well, adds its cells' mirror datum (§5.1.1). The temperature
reported at an adiabatic face is the one through which its cell conducts
nothing, its cell's own where the face carries no cross part.

### 5.2.2 `HeatFluxBC` — prescribed flux

```julia
bc = HeatFluxBC(50e3)                            # constant 50 kW/m² into the surface
bc = HeatFluxBC(t -> 50e3 * (1 - exp(-t / 10)))  # ramp-up over ~10 s
```

The single field, `flux`, is the heat flux `q_BC` in W/m², **positive into the
domain**. It may be a constant (`Real`) or a function of time `t`. Use this for
direct-contact heating or for an opaque surface where you want to inject a flux
directly (rather than via the radiation models, see `RadiativeFluxBC`).
`dq_BC/dT_s = 0`, so it does not couple to the surface temperature: alone on a
face it is applied in closed form, without the surface Newton of §5.4 (the
recorded face temperature is `T_cell + q·d/k`).

### 5.2.3 `ConvectiveBC` — Newton cooling

```julia
bc = ConvectiveBC(h = 10.0, T_inf = 300.0)
bc = ConvectiveBC(h = 10.0, T_inf = t -> 300 + 0.1 * t)   # warming ambient
```

Newton's cooling law `q_BC = h·(T_∞ − T_s)`. Fields:

- `h` — convective heat-transfer coefficient `h_conv` in W·m⁻²·K⁻¹. Constant or
  `h(t)`. Validated to be non-negative.
- `T_inf` — ambient temperature `T_∞` in K. Constant or `T_∞(t)`. Validated to
  be positive.

The flux is positive (heating) when `T_∞ > T_s` and negative (cooling) when the
surface is hotter than the surroundings — the usual re-radiation/convection loss
direction during pyrolysis. Its temperature derivative `dq_BC/dT_s = −h` makes
the Newton solve converge quickly.

**Blowing.** Strong outgassing thickens the boundary layer and suppresses
convective exchange, and a gas denser than the free stream can pool on the
face. How a `ConvectiveBC` responds is its `blowing` model, `NoBlowing()` by
default (the coefficient stays `h` whatever leaves the face). The surface
balance hands the model the outward mass flux of every gas component at the
face at each iterate. A sealed face has zero species fluxes and is unaffected. Four models ship:

```julia
ConvectiveBC(h = 15.0, T_inf = 300.0, blowing = CouetteFilm())        # h·B/(e^B − 1), B = ṁ″·c_p,g/h
ConvectiveBC(h = 11.2, T_inf = 360.0, blowing = CouetteFilm(0.31))    # film law with a fitted constant
ConvectiveBC(h = 11.2, T_inf = 360.0, blowing = PropertyRatioFilm(NITROGEN))
ConvectiveBC(h = 11.2, T_inf = 360.0, blowing = PoolingFilm(NITROGEN; volatiles = pyrolysate))
ConvectiveBC(h = 11.2, T_inf = 360.0,
             blowing = FunctionBlowing((face, h, T_inf) -> exp(-1500.0 * sum(face.ṁ) / h)))
```

- `CouetteFilm(λ = 0.5)`: the classical film law `h → h·R_b` with the
  blowing ratio `R_b = B_λ/(e^{B_λ} − 1)` and the film parameter
  `B_λ = 2λ·Σ_j J_j c_p,j(T_s)/h`, using signed outward species fluxes.
  This handles suction and counterflow; zero net mass flow need not give a zero
  heat-capacity flux.
  `λ = 0.5` is the Couette film (`B_λ = B`). At a wood-like peak
  `ṁ″ ≈ 10 g·m⁻²·s⁻¹` against `h ≈ 10` this is a 35–50 % reduction of `h`;
  at PMMA-like peaks (`B ≈ 4`) convective cooling is essentially
  extinguished. A smaller `λ` fitted to a resolved flow holds for that gas
  only.
- `PropertyRatioFilm(free_stream; n_Γ = 0.6)`: the film law for any light
  gas, `R_b = B_Γ/(e^{B_Γ} − 1)` with the film parameter
  `B_Γ = (ṁ″·c_p,∞/h)·(Γ_∞/Γ_g)^n_Γ`, `Γ = k/c_p` of the free stream
  and of the leaving mixture (heat capacity by mass fraction, conductivity by
  Wilke's rule). No constant is refitted for a new gas.
- `PoolingFilm(free_stream; n_Γ, n_D, g, ψ0, Λc, Λw)`: the same `B_Γ` with a
  pooling factor `ψ`, `R_b = B_Γ/(e^{B_Γ/ψ} − 1)`, that falls from about 1 to
  the floor `ψ_0` (keyword `ψ0`) when the gas at the face is denser than the
  free stream, switching over a logistic in the face buoyancy `Λ` centred at
  `Λ_c` with width `Λ_w` (keywords `Λc`, `Λw`). With nitrogen alone on the face
  (`Λ = 1`) the default constants give `ψ = 0.999`. The face composition comes
  from a molar film of conductance `ψ·g·s^n_D`, where `g` [kg/(m² s)] is the
  face's gas exchange without outflow and `s` the volatile's diffusivity over
  the free stream's thermal diffusivity. On a face whose mass condition solves a
  film (an `AmbientGasBC` or `ConvectivePressureBC` with the default film),
  that film becomes the model's and heat and gas share `ψ` (§5.3.3); otherwise
  each leaving species crosses the film on its own and the free-stream species
  must not cross the face. `g`, `n_D` and the three switch constants belong to
  the apparatus flow, as `h` does: the defaults (`g = 10.9e-3`, `n_D = 0.6`,
  `ψ0 = 0.577`, `Λc = 0.383`, `Λw = 0.102`) are the CAPA chamber's, measured
  and fitted in its CFD; the gas enters through its properties. Describe the
  volatiles either as one lumped `GasSpecies` (`volatiles = ...`), whose molar
  mass and diffusivity then stand for every gas component other than the free
  stream, or through the material's gas components, with Fuller diffusion
  volumes `diffusion_volume = (name = V, ...)`.
- `FunctionBlowing(f)`: your own blowing ratio `R_b = f(face, h, T_inf)` from the
  `BlowingFace` (outward species fluxes `face.ṁ`, surface temperature
  `face.T_s`, `face.material`). `f` must return 1 at zero species fluxes, be smooth and
  accept dual numbers (branch only on `ForwardDiff.value`).

Without a solved mass film the empirical property-ratio and pooling closures
support outward products or pure free-stream suction and reject mixed
counterflow; use the signed Couette closure for counterflow there. On a face
with a solved film they accept nitrogen diffusing in against the outflow,
provided the reservoir holds their free-stream gas alone.

The free stream is a `GasSpecies` (molar mass, `c_p(T)`, `k(T)`, Fuller
diffusion volume, optional viscosity); `NITROGEN`, `AIR`, `OXYGEN`, `ARGON`,
`CARBON_DIOXIDE` and `WATER_VAPOUR` ship, and
`nasa7_heat_capacity` builds a heat capacity from NASA-7 coefficients. Each
convective member of a combined BC applies its own model. The solution
records the applied ratio `R_b` and, for the pooling model, `ψ`, the face fraction
and the face buoyancy in `extras.surface_blowing_ratio`,
`surface_pooling_factor`, `surface_face_fraction` and
`surface_face_buoyancy`.

**Validity.** The bare coefficient is the inert-surface value; on an outgassing
face it overstates the convective exchange by 10–35 % of the net surface flux
(10–30 K in `T_s`) at cone and gasification mass fluxes, and a coefficient
fitted before ignition is wrong during burning, when the face outgasses. The
Couette film is validated for light gases over flat plates up to `B ≈ 1`; no
film law is validated for heavy volatiles pooling over a horizontal face,
which is what the pooling model approximates with constants fitted to a
chamber CFD. The shipped examples were calibrated with the bare coefficient
and without flame feedback; see Technical Reference §12.3.3 and §1.8.1 before
recalibrating.

### 5.2.4 `RadiativeBC` — surface re-radiation

```julia
bc = RadiativeBC(T_inf = 300.0)                  # uses material's effective emissivity
bc = RadiativeBC(ε = 0.9, T_inf = 300.0)         # fixed emissivity
bc = RadiativeBC(T_inf = 300.0, F = 0.4)         # surroundings over 40 % of the hemisphere; the rest is a RadiativeFluxBC source
bc = RadiativeBC(ε = T -> 0.85 + 0.1*(T-300)/700, T_inf = 300.0)  # T-dependent ε
```

Gray-body radiative exchange with the surroundings,
`q_BC = ε_eff·σ·(F·T_∞⁴ − T_s⁴)`, where `σ = 5.670374419×10⁻⁸` W·m⁻²·K⁻⁴.
Fields:

- `ε` — surface emissivity. Default `nothing`, which means **use the effective
  emissivity** `ε_eff = Σ_j v_j ε_j(T)` (volume-weighted, each component
  emissivity evaluated at the boundary-cell temperature) computed from the live
  composition. This is the recommended setting: it automatically tracks the
  change from virgin polymer to char as the material decomposes, and any
  temperature dependence you gave the component `ε`. You can also pass a
  constant in `[0, 1]` or a function `ε(T)`.
- `T_inf` — surroundings temperature `T_∞` in K (constant or `T_∞(t)`).
- `F` — view factor from the surface to the surroundings at `T_∞`, in
  `[0, 1]`, default `1.0`. It scales the irradiation received from them only;
  the surface always emits `ε·σ·T_s⁴` into its whole hemisphere. Use `F < 1`
  when the rest of the hemisphere is a source you supply separately through a
  `RadiativeFluxBC`; a cone flux set with a water-cooled gauge already carries
  the heater's geometry, so a cone calorimeter uses `F = 1`.

Its temperature derivative is `dq_BC/dT_s = −4·ε_eff·σ·T_s³`. When `ε` is a
function of temperature, the derivative also carries the `dε/dT` term: the
surface Newton and its implicit derivative differentiate the complete flux (see
Technical Reference §12.2.3).

That is the condition under `SURFACE_ABSORPTION`. Under `RADIATIVE_TRANSFER` a
`RadiativeBC` contributes nothing to the surface balance: the surroundings'
`F·σ·T_∞⁴` joins the diffuse radiation arriving at its face, which crosses into
the solid at the exposed cell's `ε_eff`, and the solid's own emission leaves through
the same face from the radiation rows. Its `ε` must then be `nothing`; `setup`
refuses one given explicitly, since the face transmits the cell's emissivity in
both directions (§5.6). On the back of the column, the end of the line the
radiation does not enter (§5.6), it makes the back an open gray face.

### 5.2.5 `DirichletThermalBC` — prescribed temperature

```julia
bc = DirichletThermalBC(500.0)            # hold this face at 500 K
bc = DirichletThermalBC(t -> 300 + 5*t)   # ramped wall temperature
```

Forces the surface to a prescribed temperature `T_s = T`. Alone on a face it is
applied in closed form, without the surface Newton of §5.4: the face temperature
is `T` and the flux conducted into the cell is `k_eff (T − T_cell)/d`, which the
solution reports as `extras.surface_heat_flux_net`. Inside a
`CombinedThermalBC` it enters the surface balance as a large conductance
(`1e8` W·m⁻²·K⁻¹) to `T`, so the face then holds `T` only approximately. Use it for verification problems or when an experiment fixes the
surface temperature directly. The single field `T` may be constant or `T(t)`.

### 5.2.6 `RadiativeFluxBC` — external incident radiation

This is the BC for a **cone heater, furnace, or radiant panel** — an external
radiation source heating the surface. It is distinct from `RadiativeBC` (which
is the surface's *own* re-radiation loss) and from `HeatFluxBC` (which injects a
bare flux with no absorptivity or in-depth treatment).

```julia
bc = RadiativeFluxBC(25e3)                          # incident 25 kW/m², a = a_eff
bc = RadiativeFluxBC(50e3, absorptivity = 0.9)      # fixed absorptivity
bc = RadiativeFluxBC(t -> 25e3*(1 - exp(-t/10)))    # time-varying flux
bc = RadiativeFluxBC(25e3; distribution = Collimated())                    # one beam along the normal
bc = RadiativeFluxBC(25e3; distribution = Cone(deg2rad(20), deg2rad(73)))  # a cone heater ring
```

Fields:

- `flux` — incident radiative flux `q_inc` in W/m² (constant or `q_inc(t)`).
- `absorptivity` — surface absorptivity `a` in `[0, 1]`. Default `nothing`,
  which uses the material's effective surface absorptivity
  `a_eff = Σ_j v_j a_j`: each component's own `absorptivity` when set, else its
  emissivity `ε_j(T)` (Kirchhoff's law). With no component absorptivity set this
  is exactly `ε_eff`; setting one lets the absorbed heater flux differ from the
  re-radiation without splitting the BC. Either way it tracks composition and
  temperature automatically. You can override with a constant or `a(t)`.
- `distribution` — how the radiation arrives, read under `RADIATIVE_TRANSFER`
  only: `Diffuse()` (the default), equally from every direction of the
  hemisphere; `Collimated()`, one beam along the face normal; or
  `Cone(θ₁, θ₂; directions = 3)`, uniform between the polar angles `θ₁ < θ₂`
  [rad] from the normal, carried as `directions` beams. A cone whose two
  cosines round to the same `Float64`, as below a width of about 10⁻⁸ rad at
  the normal, is refused: describe it with `Collimated()`.

**Its behavior depends on the `radiation_model` keyword passed to `solve()`**
(see §7.4 and Technical Reference §8):

| `radiation_model` (in `solve`) | What `RadiativeFluxBC` does |
|---|---|
| `SURFACE_ABSORPTION` | Absorbed flux `a·q_inc` deposited as a surface boundary heat flux (opaque material) |
| `RADIATIVE_TRANSFER` | Boundary flux is **zero**. A `Diffuse()` flux crosses the exposed face at the first live cell's `ε_eff`; a `Collimated()` or `Cone` flux enters as beams carrying `a·q_inc`; either way it is absorbed in depth (`extras.radiation_absorbed` counts what crosses the face inward) |

Under `RADIATIVE_TRANSFER` the diffuse members of a condition add to the diffuse
radiation and each beam member adds its own beams. `absorptivity` belongs to beams: a diffuse member with its
own `absorptivity`, or any diffuse member on a material where a component sets
`absorptivity`, is refused, since diffuse radiation crosses the face at the
emissivity. Beams enter through one end of the line, the column's entry (§5.6); a
diffuse member on the other end, the back, makes it an open gray face. For a
beam, `absorptivity` is the fraction of the flux that enters the material (one minus
the surface reflectance, 0.92–0.96 for PMMA), not the opaque absorptivity; under
surface absorption it is the absorptivity to the heater's spectrum, which for wood
and clear polymers lies 0.02–0.09 below the emission emissivity (Technical Reference
§5.8.2).

The boundary flux from this BC has `dq_BC/dT_s = 0` (it is the *incoming* source
and does not depend on the surface temperature).

> **Do not double-count radiation.** Do not combine `RadiativeFluxBC` and
> `HeatFluxBC` for the *same* radiation source — that adds the energy twice.
> `RadiativeFluxBC` is the correct, absorptivity-aware choice for a radiant
> source.

### 5.2.7 `CombinedThermalBC` — adding BCs with `+`

A real exposed surface usually has several simultaneous heat exchanges:
incoming radiation, re-radiation loss, and convective loss. Add them with `+`:

```julia
top_thermal =
    RadiativeFluxBC(50e3, absorptivity = 0.96) +  # cone heater (incoming)
    RadiativeBC(ε = 0.96, T_inf = 330.0) +        # re-radiation loss
    ConvectiveBC(h = 10.0, T_inf = 330.0)         # convective loss
```

The combined flux is the sum of the component fluxes,
`q_BC = Σ_i q_BC,i(T_s, t)`, and the derivative is summed likewise — assembled
by a generated function for type stability. You can chain any number of thermal
BCs. Each term keeps its own `T_inf` (§5.8).

A canonical cone-calorimeter top face:

```julia
bc_set = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(50e3, absorptivity = 0.96) +
              RadiativeBC(ε = 0.96, T_inf = 330.0) +
              ConvectiveBC(h = 10.0, T_inf = 330.0),
        bottom = AdiabaticBC(),
    ),
    mass = (
        top    = AmbientGasBC(GasReservoir(P=0., T=300.)),
        bottom = ImpermeableBC(),
    ),
)
# Pair with:  solve(problem; radiation_model = SURFACE_ABSORPTION)
```

---

## 5.3 Mass boundary conditions

Species fluxes are positive outward, in kg/(m² s). Assign one complete mass
condition to each tag; mass conditions do not combine with `+`. Any boundary tag
of the mesh may take one, the two ends of a line as any side of a fixed mesh of two or
three dimensions (a tag the set leaves out is impermeable, §5.1). Each face of the tag
exchanges under it with its own cell, so a corner cell exchanges through each of its
boundary faces under that face's tag (§5.11.6), and a parameter given as `AtFace`
(§5.9) takes its value at each face.

### 5.3.1 Impermeable and prescribed species flux

```julia
sealed = ImpermeableBC()
prescribed = MassFluxBC(fluxes=(product=1e-4,air=-2e-5),
                       inflow_temperature=(air=350.,))
```

An inward species flux needs its incoming temperature. Fluxes and incoming
temperatures may be functions of time, or of the face's position and the time
(`AtFace`). A prescribed flux requires no internal
transport coefficient; its carried energy is still assembled.

### 5.3.2 Complete reservoirs

```julia
reservoir = GasReservoir(P=101325., T=300., mole_fractions=(air=1.,))
mass = (top=AmbientGasBC(reservoir),
        bottom=ImpermeableBC())
```

Reservoir mole fractions are named, nonnegative and sum to one. Unknown nonzero
species are rejected. Pressure, temperature and composition may depend on time,
or on the face's position and the time (`AtFace`, §5.9).
An explicit vacuum `GasReservoir(P=0.,T=300.)` may omit composition. Atmospheric
exchange requires the atmosphere's tracked species and appropriate initial pore
gas. Both escape and ingress follow the same constitutive path.

A wet material's reservoir names the vapour of its phase change (§4.14), which the
face exchanges in both directions. At a relative humidity `RH`:

```julia
RH, T∞, P = 0.5, 300., 101325.
x_v = RH * WATER_SATURATION(T∞) / P             # 0.0175 at 50 % and 300 K
reservoir = GasReservoir(P=P, T=T∞, mole_fractions=(air=1. - x_v, vapour=x_v))
```

A reservoir that leaves the vapour out is a perfectly dry sink for it, and `setup`
warns about it.

### 5.3.3 The mass film

An open face exchanges gas with its reservoir through an isobaric
common-diffusivity film. By default the film is the twin of the face's
convective condition (`AnalogyFilm(;Le=1.)`): its conductance follows from
the `ConvectiveBC`'s `h` by the heat–mass transfer analogy,
`g=h/(c_p Le^(2/3))`, with the reservoir gas's heat capacity. A face without a
convective condition, or facing a vacuum, has no external film and the
reservoir is in direct contact. `MassTransferFilm(g)` sets the conductance
`g=ρD/δ` in kg/(m² s) explicitly, as a number, a law of the surface temperature
or an `AtFace` parameter; `film=nothing`
selects direct contact, which fixes the surface composition to the reservoir
and is the wrong limit for an outgassing face whose matrix passes gas faster
than the film would. A finite film solves surface fractions jointly with the
thermal balance; zero conductance permits only donor bulk flow. The model, the
signed blowing/reversal limits and the criteria for when the film matters are
in Technical Reference §9.4.

When the face's `ConvectiveBC` carries a `PoolingFilm`, the default film is
that model's own: a molar film (the form an ideal gas obeys, since `c·D` does
not depend on composition) whose conductance `ψ·g·s^n_D` takes `ψ` from the
solved surface composition, so the heat and gas exchange of the face pool
together:

```julia
purge = GasReservoir(P = 101325.0, T = 360.0, mole_fractions = (N2 = 1.0,))
pyrolysate = GasSpecies(:pyrolysate; M = 0.042, c = 2000.0, k = 0.05, V_D = 65.4)
thermal = HeatFluxBC(5e4) + ConvectiveBC(h = 11.2, T_inf = 360.0,
                                         blowing = PoolingFilm(NITROGEN; volatiles = pyrolysate))
mass = AmbientGasBC(purge)   # the PoolingFilm's own film
```

For one volatile with no net nitrogen flux this is exactly the model's
face-gas equation, and it extends it to nitrogen expelled from the pores or
diffusing in against the outflow. It needs one volatile: a lumped `volatiles`,
or a material with one gas besides the free stream. It also needs a reservoir
of the free-stream gas alone and a face with no other convective condition. An
explicit `MassTransferFilm` there is rejected, since it would leave the gas
exchange without the `ψ` the heat exchange applies, and `AnalogyFilm(Le = ...)`
must keep `Le = 1`. The model is that of an apparatus's upward sample face: on a
mesh of two or three dimensions a `PoolingFilm` applies only on a fixed mesh and on
a tag whose every
face has its outward normal along the mesh's last coordinate direction, as the
`:top` of a `box_mesh` has, and `setup` refuses it on any other (`the pooling film
of :… is the model of an apparatus's upward sample face: on a mesh of 2 dimensions
it applies on a flat tag that looks along the last coordinate direction, and the
face … does not`) and on a moving mesh, whose faces turn with their nodes (`a
pooling film on a moving mesh is a line's: the mesh has 2 dimensions, and the film
of :… is the model of a face that keeps looking along the last coordinate
direction`). Lumped volatiles are counted at the surrogate's molar mass
in this film, whatever the material's gas components carry for pore transport.

The reservoir must be the model's free-stream gas alone. A purge of air works
when air is one tracked component with a `GasSpecies` of its own as the free
stream; air written as separate nitrogen and oxygen components, which
oxygen-dependent kinetics need, is not supported on a `PoolingFilm` face.
Technical Reference §9.4.2 lists what supporting it would take.

The reservoir composition is the gas at the edge of the boundary layer. Under
a flame that gas is oxygen-free, so a deck with oxygen-dependent kinetics
should give `mole_fractions` as a function of time that removes the oxygen
after ignition.

---

## 5.4 Surface temperature and carried energy

The surface temperature is determined from the thermal condition and conduction
through the current half-cell distance, measured along the face's normal. On a mesh
of two or three dimensions a face that exchanges gas conducts as a face without gas
does: with its cell's conductivity along the normal, `n·K·n` (§6.8.5), and, where the
cells fit temperature gradients (§6.8.4), the part of the flux along the face read
from its cell's gradient; the gas leaves or enters with its cell's transport
coefficients along the normal. With a mass film or hydraulic resistance,
surface temperature, fractions and pressure are solved together whenever their
equations couple. A bounded, scaled local Newton solve must converge and have a
resolved nonsingular Jacobian; otherwise the solver diagnoses the local failure.

Outward gas carries surface enthalpy; inward gas carries its specified incoming
enthalpy. The reported boundary heat uses the reservoir control surface. For an
LTE wall heat film, `q_reservoir=q_surface+H_reservoir-H_surface`, so total outward
energy is `H_reservoir-q_reservoir=H_surface-q_surface`. An adiabatic boundary
has no hidden incoming-gas heating. A convective film and its reservoir must use
the same incoming stream temperature; radiative surroundings can differ.

`CouetteFilm` uses the signed sum of species heat-capacity fluxes. Without a
solved mass film, empirical pooling/property-ratio models support outward
products or pure free-stream suction and diagnose unsupported mixed
counterflow; on a solved film they accept any flux pattern against a reservoir
of their free-stream gas alone. See Technical Reference §9.5 for the control
surface, approximation and supported domains.

---

## 5.5 Pressure-gradient and hydraulic-resistance boundaries

```julia
gradient = NeumannPressureBC(gradient=-1e5,T=300.,mole_fractions=(air=1.,))
reservoir = GasReservoir(P=101325.,T=300.,mole_fractions=(air=1.,))
resistive = ConvectivePressureBC(reservoir;resistance=1e6,flow=:darcy_velocity)
```

The pressure gradient is outward [Pa/m]. It determines surface pressure through
the current half-cell distance; accepted surface pressure must be nonnegative.
The resistance law is `P_surface-P_reservoir=resistance*flow`. Choose
`:darcy_velocity` [m/s] or `:mass` [kg/(m² s)]; resistance units are pressure
divided by that quantity, and the resistance is a constant, a law of the
surface temperature (a Darcy skin has `R=μ(T)δ/(ρ_g K)`) or an `AtFace`
parameter (§5.9). A zero resistance
fixes pressure. `ConvectivePressureBC` carries the same mass film as
`AmbientGasBC` (`film=`, default `AnalogyFilm()`). Both variants supply
complete composition and incoming energy data and support either gas model.

A hydraulic resistance has a limit at a face whose cell is very permeable along
the face's normal. Under Darcy flow or the dusty-gas law, with a permeability
along the normal near `1e-10` m², the surface solve of a `ConvectivePressureBC`
face stalls at a residual above its tolerance of `2e-12`: the evaluation fails
and the step is rejected (`statistics.transport_rejections`, §8.14), on a line
as on a mesh of two dimensions. A grain that ends at such a face meets it where
its permeability reaches that size: a wood of `1e-13` m² across the grain and a
thousand times that along it does, its grain along the normal of a face under the
resistance. A larger resistance meets the limit at a smaller permeability, the
balance's slope in the surface pressure growing with their product: under a
resistance to the mass flux near `3e8` Pa m² s/kg a wood of `1e-12` m² meets it
at some states, whose steps are rejected and retried. The Douglas fir
section of §5.11.6, whose grain ends at its open sides, exchanges there through an
`AmbientGasBC` and its film, and every surface solve of its sides converges within
that tolerance.

`ImpermeableBC` on the back face means an intact foil. A foil wrap is not a
gas seal at the pore pressures pyrolysis generates, so when pore pressure is
compared with measurements represent a leaky back by `ConvectivePressureBC`
with the resistance of the backing board (about `3e3` Pa m² s/kg for a
ceramic-fibre board, i.e. effectively ambient pressure); predicted pore
pressures are means over a cracked char and are credible to about 2 bar
overpressure (Technical Reference §9.4.3).

---

## 5.6 Radiation models and the boundary conditions

The two radiation models are selected by the `radiation_model` keyword of
`solve()` (default `SURFACE_ABSORPTION`), not by a BC in the set, and there is no
radiation BC type: the incoming radiation is always a `RadiativeFluxBC` in the
thermal slot (§5.2.6), and the surface's own emission a `RadiativeBC` (§5.2.4).

| `radiation_model` | Where radiation is absorbed and emitted | Requirements |
|---|---|---|
| `SURFACE_ABSORPTION` (default) | at the face: the `RadiativeFluxBC` and the `RadiativeBC` act in the surface balance of their face (opaque material) | — |
| `RADIATIVE_TRANSFER` | through the solid: the radiation crosses the exposed face at the exposed cell's `ε_eff` both ways and every cell absorbs and emits at its `α` | a `RadiativeBC` or `RadiativeFluxBC` on an end of the line; a planar line (a component with `α = 0` is transparent; nothing checks it) |

Under `RADIATIVE_TRANSFER` the radiation field is two hemispherical fluxes per face,
toward the back and toward the exposed face, plus one beam per direction of a
collimated or cone heater, all unknowns of the state solved with it; each is tied to
its neighbour by the exact transfer across one cell, so the Jacobian stays banded
(Technical Reference §8.3).

The radiation enters the line at one end, the column's **entry**, chosen by the
conditions of the two ends whatever their tags:

1. the end whose condition carries beams (a `RadiativeFluxBC` with a
   `Collimated()` or `Cone` distribution);
2. without beams, the one end whose condition has a `RadiativeBC` or a
   `RadiativeFluxBC` member;
3. with both ends radiating diffusely, the line's last face, the face at its
   last node (`:top` on a line built with the default tags).

The other end is the **back**. On a line with the default tags heated at `:top`
the entry is `:top` and the back `:bottom`; a line tagged otherwise, or heated
at its first face, follows the same rule. How each end behaves:

| Face | Its condition | What the radiation rows do |
|---|---|---|
| the entry, the exposed face | holds a `RadiativeBC` or a `RadiativeFluxBC` | a gray interface at the exposed cell's `ε_eff` both ways, open to the diffuse radiation of its members (`F·σ·T_∞⁴` per `RadiativeBC`, the flux of each `Diffuse()` `RadiativeFluxBC`); beams enter there |
| the back | no `RadiativeBC` or `RadiativeFluxBC` | a mirror: it reflects everything that reaches it, beams included, which travel back up as diffuse radiation |
| the back | a `RadiativeBC` and/or a `Diffuse()` `RadiativeFluxBC` | an open gray face at the last cell's `ε_eff`, facing the radiation of its members |

`setup` refuses, under `RADIATIVE_TRANSFER`: a line neither of whose ends has a
radiative member; beams on both ends (give one end's `RadiativeFluxBC` a
`Diffuse()` distribution); a `RadiativeBC` with its own `ε` on any tag; a diffuse
`RadiativeFluxBC` with its own `absorptivity`, or on a material where a component
sets `absorptivity`; with `deactivation = true`, an entry at the line's first face,
since cells leave a line at its last face (§8.9); and a mesh of more than one
dimension or non-planar coordinates. A substrate under the sample (an insulation
board, a holder) is best modelled as cells of its own material, which then absorb and
emit through the same rows.

When you set up a deck:

- **The mesh.** Each cell emits at its own temperature, so the cell size sets how well
  the emission is resolved: keep `α_eff·Δz ≤ 0.5` where the solid's own radiation
  matters (within 5 % of the continuum's radiative conductivity), and grade the mesh
  toward the surface for an opaque char, whose exposed cell emits at its centre
  temperature (§6.3; Technical Reference §8.6).
- **The conductivity.** `k` is the conductive part under radiative transfer: the rows
  carry the solid's radiation at its `α`, so a Rosseland `T³` term for that band is not
  added to `k` (§3.2.1).

For a solver comparison, distinguish incident irradiation, absorbed
irradiation and net heat entering the material. ThermaKin2Ds can assign
absorbed radiation to a selected element; the pinned Gpyro V2 boundary path
can attenuate positive net radiation after re-radiation is subtracted; FDS's
optional two-flux model includes internal emission, with a different angular
factor from ours. Copying the same incident
flux and absorption coefficient does not reproduce all three treatments.
Match the deposition and loss model using Technical Reference §§8.9 and
12.11 before comparing temperature histories.

A heater under `RADIATIVE_TRANSFER` needs a distribution. A target that states only
that the flux is absorbed at the surface emissivity is met by `Diffuse()` and by
`Collimated()`. A cone from the normal, `Cone(0, θ₂)`, deposits between the two for θ₂
up to about 70° and slightly nearer the face than `Diffuse()` beyond. The choice
matters: on the MaCFP PMMA property sets that absorb in depth, a collimated heater
differs from the diffuse default by a median of 0.9–1.7 % per set in the time to half
mass loss (4.6 % in one case) and 0.7–4.4 % in peak mass-loss rate
([MaCFP PMMA validation](guide/validation/macfp_pmma.md)). To compare with another
code, match its heater and its closure as well as its absorption coefficient: FDS's
two-flux sweep agrees with a diffuse heater at the attenuation of Technical Reference
§8.9.3.

---

## 5.7 Mesh motion in ALE simulations (no boundary conditions needed)

Mesh motion is **not configured through boundary conditions** — there are no
mesh-motion BC types, and the `thermal` and `mass` slots of a
`BoundaryConditionSet` say nothing about it. With `solve(problem; use_ale = true)`
the mesh's pinned nodes (on a line the back node, `z = 0`) stay at rest and
every other node moves with the solid velocity plus a correction, `w = v_s + c`.
The solid velocity follows from the cells' volumetric strain rates through one
algebraic balance row per cell (on a mesh of two or three dimensions through the
closure of §8.7), so the top surface follows the material as it shrinks or
swells. On a moving mesh of two or three dimensions velocity components are also
held without a condition: a symmetry tag of the set holds its nodes' component
along its normal, the axis of a meridian section the radial component of its
nodes, whose radius stays zero (§5.1.1), and a wall named by the `slip` keyword of
`solve` the component it gives (§8.7). Under the column closure every node keeps
to its column besides, and every line of nodes along the columns is held at one
end, by a pinned tag, by a symmetry plane or a slip wall normal to them, or by the
axis. The correction
`c` is zero unless an equidistribution correction is installed, which `setup`
does where the mesh moves, cells are deactivated and a layer can vanish; it
moves the nodes inside a vanishing layer so that its cells thin together, and
keeps layer interfaces with the solid (Chapter 10; Technical Reference §11).

---

## 5.8 Choosing ambient temperatures

Two thermal BCs carry an ambient temperature `T_∞`: `ConvectiveBC` and
`RadiativeBC` each have their own `T_inf`, which enters only that BC's own flux.
BCs without an ambient (`HeatFluxBC`, `AdiabaticBC`, `RadiativeFluxBC`,
`DirichletThermalBC`) carry none. In a `CombinedThermalBC` each term keeps its
own `T_inf`: a top BC of `RadiativeBC(T_inf = 330)` plus
`ConvectiveBC(T_inf = 300)` re-radiates to 330 K and convects to 300 K. The
surface energy balance (§5.4) has no ambient reference temperature of its own.

Practical guidance: set `T_inf` consistently on the loss terms (`RadiativeBC`,
`ConvectiveBC`) to the experimental surroundings temperature. In a cone
calorimeter the cone shroud and chamber are warmer than room temperature; values
in the 300–360 K range are common and used in the shipped examples.

---

## 5.9 Parameters of time and position

Any BC parameter shown above as "constant or function of `t`" accepts a
single-argument function. The solver evaluates it at the current time. Examples:

```julia
# Heat-flux ramp
HeatFluxBC(t -> 50e3 * min(t / 5.0, 1.0))           # linear ramp to 50 kW/m² over 5 s

# Time-varying incident radiation
RadiativeFluxBC(t -> 25e3 * (1 - exp(-t / 10)))

# Warming ambient in a convective loss term
ConvectiveBC(h = 10.0, T_inf = t -> 300 + 0.5 * t)

# Pulsed mass extraction: MMA drawn out after 50 s [kg/(m² s)], positive outward;
# a flux given as a function needs the temperature it would enter at
MassFluxBC(fluxes = (MMA = t -> t < 50 ? 0.0 : 1e-3,), inflow_temperature = (MMA = 300.0,))
```

> **Note on time-varying radiation flux.** Every condition parameter is
> evaluated at the time of each residual evaluation — constant and time-varying
> alike, with no up-front constancy detection; under `RADIATIVE_TRANSFER` the
> exposed face's rows read `q_inc(t)` at that time. A ramped or modulated
> flux is therefore always tracked. You do not need to do anything special —
> just supply `t -> …` as the flux.

A parameter that depends on **where** the face is as well as on the time is
written `AtFace(f)`, with `f(x, t)`: `x` the centre of the face the condition
applies on, at the current node positions (a number on a line, an `SVector` on
a mesh of more dimensions: on a meridian section `(r, z)`, the midpoint of the
face's edge in the section; on a polar mesh the midpoint of the face's chord,
inside the circle), and `t` the time [s]. `AtFace` is accepted wherever a
parameter may be a number or a function of time: `HeatFluxBC`'s `flux`,
`ConvectiveBC`'s `h` and `T_inf`, `RadiativeBC`'s `ε`, `T_inf` and `F`,
`DirichletThermalBC`'s `T`, `RadiativeFluxBC`'s `flux` and `absorptivity`,
`GasReservoir`'s `P`, `T` and `mole_fractions`, `NeumannPressureBC`'s `gradient`,
`T` and `mole_fractions`, the entries of `MassFluxBC`'s `fluxes` and
`inflow_temperature`, a `MassTransferFilm`'s conductance and
`ConvectivePressureBC`'s `resistance`.

```julia
# On a moving mesh, a heater flux that falls as the surface recedes from its
# initial position z = L (x is the surface position [m] on a line)
L = 0.01
heater = RadiativeFluxBC(AtFace((x, t) -> 50e3 * (0.025 / (0.025 + L - x))^2))

# On a mesh of more dimensions, a flux map over the faces of one tag
flux_map = HeatFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.1 * (x[1] - 0.05)^2 / 0.05^2)))

# A reservoir whose composition varies along the face: one AtFace returns the
# whole named tuple of mole fractions
reservoir = GasReservoir(P = 101325.0, T = 300.0,
                         mole_fractions = AtFace((x, t) -> (N2 = 1 - 0.1x, steam = 0.1x)))
```

Each face of a tag reads its own value. On a fixed mesh the face centre is
that of the mesh you built; on a moving mesh it is the centre the state gives,
so the value follows the face as it moves, and the Jacobian carries its
derivative with respect to the node positions. Under the frames of a material
that conducts along its axes (§6.8.5), on a mesh whose cells fit temperature
gradients (§6.8.4), a `DirichletThermalBC` temperature given
as `AtFace` is differentiated in `x` at each face of its tag, by forward-mode
automatic differentiation, so its function must accept dual numbers (branch only
on `ForwardDiff.value`). An emissivity, a film
conductance or a hydraulic resistance given as `AtFace` depends on the face and
the time in place of the surface temperature, which their plain functions read.
`validate_problem` and `setup` check a mass condition with `AtFace` parameters
face by face, at the face centres of the mesh you built and the start of the
time span, so a reservoir pressure that is negative on one face is refused
there. Under `RADIATIVE_TRANSFER` the condition of the column's entry and its
beams read the exposed face's centre, and an open back's condition the back
face's (§5.6).

---

## 5.10 Initial conditions

Initial conditions are supplied to `PyrolysisProblem` as functions of the spatial
coordinate `z` (in meters, with `z = 0` at the bottom, `z = L` at the top).
`setup` evaluates them at the cell centres of the mesh's reference positions:
the initial temperature of cell `i` is `T_initial(z_i)` and its initial mass of
component `j` is `m_ij = ξ_initial[j](z_i)·V_i`, since the component masses are
the states (a profile that varies inside a cell is sampled at its centre, not
averaged). Nothing is stored on the mesh. Two inputs:

- `T_initial` — a function `z -> T` returning the initial temperature in K.
  Default: `z -> 300.0`.
- `ξ_initial` — the initial mass concentrations `ξ_j(z)` in kg/m³, one entry per
  component. Accepts a `Vector` of functions (one per component), a single
  function (used for every component), or you may omit it for the auto-default.

To see the values a mesh gets, call `initial_fields` (exported by the `Problem`
submodule), which returns the cell-centre temperatures and the `NC × n`
concentration matrix:

```julia
T0, ξ0 = Pyrolysis.Problem.initial_fields(problem)
```

The integrator refuses an initial state in which a component mass is more
negative than its tolerance or a cell is at or below absolute zero (an
`ArgumentError` from `solve`), so the profiles must be non-negative.

```julia
problem = PyrolysisProblem(
    mesh = mesh,
    material = material,            # NC = 2 here: virgin solid + gas
    bc_set = bc_set,
    T_initial = z -> 300.0,                  # uniform 300 K
    ξ_initial = [z -> 1190.0, z -> 0.0],     # full virgin density, no gas
    tspan = (0.0, 100.0),
)
```

### 5.10.1 Auto-defaults

If you omit `ξ_initial`, the constructor builds a sensible default: the **first
component, if it is a `SolidComponent`, is placed at its reference density** (its density
function evaluated at 300 K) and all other components are set to zero. This is
correct for the common "single virgin solid that decomposes into gas(es) and
char" setup, where component 1 is the virgin solid. Always double-check it
matches your component ordering; if not, pass `ξ_initial` explicitly.

`T_initial` defaults to a uniform 300 K.

### 5.10.2 Uniform vs. depth-varying profiles

A uniform value is just a constant-returning closure:

```julia
T_initial = z -> 300.0
ξ_initial = [z -> 1190.0, z -> 0.0]   # uniform composition
```

For a non-uniform start (e.g. a pre-charred surface layer, or a moisture
gradient) make the closures depend on `z`:

```julia
L = 0.02  # domain thickness [m]
# Warmer at the exposed top, cooler at the substrate
T_initial = z -> 300.0 + 50.0 * (z / L)

# A thin char layer near the surface (component 2 = char), virgin below
ξ_initial = [
    z -> z > 0.9 * L ? 200.0 : 1190.0,   # virgin: depleted near top
    z -> z > 0.9 * L ? 150.0 : 0.0,      # char: present near top
    z -> 0.0,                            # gas: none initially
]
```

The initial masses also set the per-cell **dry-solid mass**, the denominator of
the pyrolysis progress `χ` whose column average `χ̄` a lateral-shrinkage law
reads, `m_{dry,i} = V_i · Σ_{solid} ξ_{j,i}(0)` over the
`SolidComponent`s (see Technical Reference §12.8 and §10.3).

**Layered samples.** Put a material interface on a mesh node (for example with
`line_mesh`) and give the components a step there, so every cell
starts with one layer's composition. `setup` finds the layer interfaces from
which condensed components each cell starts with, and on a moving mesh with
deactivation it keeps those nodes with the solid (Chapter 10); the `lagrangian`
keyword of `solve` names them explicitly. A layered sample can also be written
by layer: `regions` of `Region`s, each the cells it covers and its initial
concentrations by component name, take the place of `ξ_initial`, and the
regions can name the components their cells hold and the interfaces between
them (§7.1.4).

### 5.10.3 Profile helper functions

Convenience profile builders are available in the `Problem` submodule (not
top-level exported). Import them explicitly when you want them:

```julia
import Pyrolysis.Problem: step_profile, linear_profile, gaussian_profile, tanh_profile

z_int = 0.9 * L
# Sharp step: char above the interface, virgin below
ξ_char_initial = z -> step_profile(z; z_interface = z_int,
                                       value_left = 0.0, value_right = 150.0)

# Linear temperature ramp through the thickness
T_initial = z -> linear_profile(z; z_min = 0.0, z_max = L,
                                    value_min = 300.0, value_max = 350.0)

# Smooth (tanh) interface instead of a hard step
ξ_char_initial = z -> tanh_profile(z; z_center = z_int, width = 0.001,
                                      value_left = 0.0, value_right = 150.0)

# Gaussian bump (e.g. a localized moisture pocket)
ξ_moist_initial = z -> gaussian_profile(z; z_center = 0.5 * L, width = 0.002,
                                           amplitude = 100.0, baseline = 0.0)
```

Their signatures:

| Helper | Keyword arguments |
|---|---|
| `step_profile(z; z_interface, value_left, value_right)` | step at `z_interface` |
| `linear_profile(z; z_min, z_max, value_min, value_max)` | clamped linear ramp |
| `gaussian_profile(z; z_center, width, amplitude, baseline = 0.0)` | Gaussian bump |
| `tanh_profile(z; z_center, width, value_left, value_right)` | smooth step |

A smooth (`tanh`) interface spreads a composition change over several cells and
can soften the startup transient of a single-material gradient. For a layered
sample, prefer a step on a node: a smooth profile leaves every component present
in the transition cells, so the interface that `setup` detects moves to wherever
the profile's tail reaches exactly zero.

A moisture profile carries its vapour. With a phase change on the material, give the
vapour and the background gas at each depth from the condensed composition there, so
that the pore gas starts in equilibrium everywhere (§4.14.3):

```julia
ξc(z)  = (ξ_wood, ξ_moist_initial(z), 0.0, 0.0)         # wood, water, vapour, air
p_v(z) = equilibrium_vapour_pressure(material, ξc(z), T_initial(z))
ξ_vapour_initial = z -> equilibrium_vapour_concentration(material, ξc(z), T_initial(z))
ξ_air_initial    = z -> background_gas_concentration(material, :air, ξc(z), T_initial(z);
                                                    P = 101325.0 - p_v(z))
```

`setup` warns when a cell starts more than 1 % off equilibrium.

---

## 5.11 Common configurations (worked recipes)

### 5.11.1 Cone calorimeter (opaque charring solid)

External cone flux absorbed at the surface, with re-radiation and convective
losses; gas escapes by convective mass transfer; insulated, impermeable back
face:

```julia
bc_set = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(50e3, absorptivity = 0.96) +
              RadiativeBC(ε = 0.96, T_inf = 330.0) +
              ConvectiveBC(h = 10.0, T_inf = 330.0),
        bottom = AdiabaticBC(),
    ),
    mass = (
        top    = AmbientGasBC(GasReservoir(P=0., T=300.)),
        bottom = ImpermeableBC(),
    ),
)
solution = solve(problem; radiation_model = SURFACE_ABSORPTION)
```

### 5.11.2 Semi-transparent polymer (radiative transfer)

Same incoming radiation, but carried through the solid, every cell absorbing and
emitting (requires absorption coefficients `α` on the components):

```julia
bc_set = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(50e3) +          # diffuse: crosses the face at the cell's ε_eff
              RadiativeBC(T_inf = 300.0) +     # no ε: the face uses the cell's
              ConvectiveBC(h = 10.0, T_inf = 300.0),
        bottom = AdiabaticBC(),                # a mirror for the radiation
    ),
    mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)
solution = solve(problem; radiation_model = RADIATIVE_TRANSFER)
```

A cone heater's radiation arrives within a cone of directions rather than
diffusely; `RadiativeFluxBC(50e3; distribution = Cone(deg2rad(20), deg2rad(73)))`
sends it in as three beams, and `Collimated()` as one beam along the normal. A sample
whose back faces open surroundings takes `bottom = RadiativeBC(T_inf = 300.0)`, an
open gray back.

### 5.11.3 Furnace temperature program on the exposed face

A prescribed heating program is most directly modeled by holding the surface
temperature with a time-dependent `DirichletThermalBC`:

```julia
β = 10.0 / 60.0   # 10 K/min in K/s
bc_set = BoundaryConditionSet(
    thermal = (top = DirichletThermalBC(t -> 300.0 + β * t),
               bottom = AdiabaticBC()),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)
```

### 5.11.4 A pressure reservoir for a gas-bearing char

For a material containing `:air`, an atmospheric boundary is:

```julia
reservoir = GasReservoir(P=101325., T=300., mole_fractions=(air=1.,))
bcs = BoundaryConditionSet(
    thermal=(top=ConvectiveBC(h=10., T_inf=300.), bottom=AdiabaticBC()),
    mass=(top=AmbientGasBC(reservoir), bottom=ImpermeableBC()))
```

This permits both ingress and escape through the twin of the convective film;
`film=MassTransferFilm(g)` sets the conductance explicitly and `film=nothing`
puts the reservoir in direct contact. Use `ConvectivePressureBC` with a named
flow measure when the exterior instead has a hydraulic resistance.

### 5.11.5 A line heated at both ends

Each end takes the condition of its tag, so a sample exposed on both faces needs
no special input; naming the ends after the experiment keeps the deck readable:

```julia
mesh = line_mesh(collect(range(0.0, 0.02; length = 41)); bottom = :rear, top = :front)
heated = RadiativeFluxBC(3e4) + RadiativeBC(T_inf = 300.0) +
         ConvectiveBC(h = 10.0, T_inf = 300.0)
bc_set = BoundaryConditionSet(thermal = (front = heated, rear = heated))
# … problem = PyrolysisProblem(mesh = mesh, bc_set = bc_set, …)
solution = solve(problem; surface = :front, back = :rear)
```

The mesh has no `:top` or `:bottom`, so `solve` names the faces its surface and
back series read (§9.2); without them those series are `NaN`. Under
`RADIATIVE_TRANSFER` with both ends radiating diffusely the radiation enters at the
line's last face, `:front` here, and the `:rear` end is an open back facing the
radiation of its own condition (§5.6).

### 5.11.6 A planar section with open sides

A sample 5 cm wide and 12 mm deep, heated over its top and open to the ambient air
through its top and its two sides, on an insulating, gas-tight holder: a fixed planar
section (`fixed = true` pins every node; a section that moves with the solid carries its gas
under the column closure, §6.8.4).
The sides convect and re-radiate to the room and exchange gas with
its air through the film their `ConvectiveBC` gives by the heat–mass transfer analogy
(§5.3.3), the top does the same under the heater, and the bottom is adiabatic and
impermeable:

```julia
using Pyrolysis

wood = SolidComponent(:wood; ρ = 500.0, ρ_intrinsic = 1500.0, c = 1500.0, k = 0.15,
                      ε = 0.9, λ = 5e-7, κ = 1e-15)
char = SolidComponent(:char; ρ = 150.0, ρ_intrinsic = 1800.0, c = 1100.0, k = 0.08,
                      ε = 0.95, λ = 1e-5, κ = 1e-12)
gas  = GaseousComponent(:gas; M = 0.06, c = 1800.0, k = 0.03)
air  = GaseousComponent(:air; M = 0.029, c = 1000.0, k = 0.026)
pyrolysis = Reaction(:pyrolysis, :wood => (:char, :gas);
                     A = 1e10, E = 1.5e5, h = 3e5, yields = (0.25, 0.75))
material = Material(name = :wood, components = (wood, char, gas, air),
                    reactions = (pyrolysis,))

section = box_mesh(collect(range(0.0, 0.05; length = 21)),    # 5 cm wide, 20 columns
                   collect(range(0.0, 0.012; length = 11));   # 12 mm deep, 10 rows
                   fixed = true)
ambient = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
losses = RadiativeBC(T_inf = 300.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)
bc_set = BoundaryConditionSet(
    thermal = (top = RadiativeFluxBC(5e4) + losses, left = losses, right = losses,
               bottom = AdiabaticBC()),
    mass = (top = AmbientGasBC(ambient), left = AmbientGasBC(ambient),
            right = AmbientGasBC(ambient), bottom = ImpermeableBC()),
)
ξ_air = background_gas_concentration(material, :air, (500.0, 0.0, 0.0, 0.0), 300.0)
open_section(material; orientation = nothing) = PyrolysisProblem(
    mesh = section, material = material, bc_set = bc_set,
    ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0, x -> ξ_air],
    tspan = (0.0, 60.0), orientation = orientation,
)

# The same wood with its grain along the section's width: along the grain ten times
# the transfer coefficient and a thousand times the permeability it has across it
grained = Material(name = :wood, reactions = (pyrolysis,), components = (
    SolidComponent(:wood; ρ = 500.0, ρ_intrinsic = 1500.0, c = 1500.0, k = 0.15, ε = 0.9,
                   λ = PerAxis(5e-6, 5e-7, 5e-7), κ = PerAxis(1e-12, 1e-15, 1e-15)),
    SolidComponent(:char; ρ = 150.0, ρ_intrinsic = 1800.0, c = 1100.0, k = 0.08, ε = 0.95,
                   λ = PerAxis(1e-4, 1e-5, 1e-5), κ = PerAxis(1e-9, 1e-12, 1e-12)),
    gas, air))

isotropic = solve(open_section(material))
along = solve(open_section(grained; orientation = grain_along(1; radial = 2)))
side_share(sol) = (sol.boundary_outflow[:left][end] + sol.boundary_outflow[:right][end]) /
                  sum(sol.boundary_outflow[tag][end] for tag in (:top, :left, :right))
side_share(isotropic), side_share(along)    # the sides' share of the outflow at the end
```

Each face of a tag exchanges under the tag's condition, so the two top corner cells
exchange through their top face and their side face both. `grain_along(1; radial = 2)`
puts the grain along the section's width, its first coordinate, and the radial axis
through its depth. The conductivity is one law along every axis, so the conduction is
isotropic, while the permeability and the transfer coefficient enter each face along its
normal (§6.8.5). Every face of the rectangle carries its gas along the line between the
cell centres, which `setup` checks (§6.8.4), and the conduction takes its two-point
form. `sol.boundary_outflow[tag]` is the mass leaving through each tag at each saved
time, per metre of depth [kg/s] (§9.2), and `sol.gas.pressure_max` the largest pore
pressure.

`examples/douglas_fir_deck.jl` builds this deck for the Douglas fir of the cone
calorimeter at 50 kW/m² (fourteen components, five pyrolysis steps and the phase change
of its moisture, the ambient air humid): `douglas_fir_section(nx, ny; sides = :open,
grain = true)` is the section 5 cm wide and 12 mm deep on a fixed mesh, its top that of the
12 mm line
`douglas_fir_line` (the heater, convection and re-radiation, an `AmbientGasBC` reservoir
through an explicit film), its sides open as above, its grain along the width with ten
times the transfer coefficient and a thousand times the permeability it has across it;
`grain = false` gives the isotropic wood and `sides = :sealed` adiabatic, impermeable
sides.

```julia
include("examples/douglas_fir_deck.jl")       # from the repository root
open_grain = solve(douglas_fir_section(20, 10; grain = true); DOUGLAS_FIR_SOLVE...,
                   use_ale = false)
```

Over the first minute on 20 × 10 cells, in the temperature form, against the deck's
line of 10 cells (`douglas_fir_line(10)`, on a fixed mesh), the open sides of the
isotropic section carry 4.3 % of the outflow and its mean mass-loss rate is 3.8 % under
the line's. With the grain along the section the sides carry 75 % of it and the rate is
14 % above the line's; under the drying front the pore pressure falls below the ambient
one, to 1.0075e5 Pa, and the sides draw air in while they vent: over the minute
1.65e-3 kg of air enters and 1.86e-3 kg of it leaves, per metre of depth. The sealed
section reproduces the line's mean mass-loss rate to seven digits. These are the figures
of this mesh, not converged values.

With `fixed = false` the deck builds the section to move with the solid, its bottom held
and its columns the lines of nodes through its depth; `use_ale = true` then solves it
(§14.3), and §15.13.4 sizes such a run.

---

## 5.12 Caveats and pitfalls

- **Incoming energy needs complete gas data.** Outflow carries enthalpy at the
  surface temperature; inflow carries its specified reservoir enthalpy. An LTE
  thermal film accounts for the adjustment between those control surfaces in
  its coupled surface balance, but only through its blowing model: under the
  default `NoBlowing` the heating of gas drawn in is dropped, a term bounded
  by the inflow times its heat capacity times the temperature difference, so
  forced-suction cases take `CouetteFilm` (Technical Reference §9.5.1).
  Adiabatic and prescribed-heat boundaries use reservoir carried enthalpy
  directly. Use the assembled boundary diagnostics to avoid adding incoming
  energy twice (§5.4).

- **`radiation_model` defaults to `SURFACE_ABSORPTION`.** A `RadiativeFluxBC` is
  always applied: under the default it is absorbed at the surface (the absorbed
  flux is applied as a boundary heat flux). Choose `RADIATIVE_TRANSFER`
  (semi-transparent) to carry radiation through the solid; an end of the line
  then needs a `RadiativeBC` or `RadiativeFluxBC`, a `RadiativeBC` takes no `ε`,
  and a diffuse `RadiativeFluxBC` no `absorptivity` (§5.6).

- **Only thermal and mass BCs go in the set.** `BoundaryConditionSet` accepts
  only `AbstractThermalBC` and `AbstractMassBC` payloads — a wrong-kind BC
  throws at construction. Mesh motion needs no BC at all (it is automatic
  with `use_ale = true`), and there is no radiation BC type.

- **Complete gas data.** Pressure boundaries use the chosen gas model and
  require species and incoming-energy data. Both ingress and escape are
  represented. Sealed gas still has a pore EOS.

- **Don't double-specify a radiation source.** Use `RadiativeFluxBC` (not also
  `HeatFluxBC`) for the cone/panel; use `RadiativeBC` for the surface's own
  re-radiation loss. They are different physical terms.

- **Match `ξ_initial` to your component order.** The auto-default only fills
  component 1 (if solid). For lumped gas transport materials, initialize the pore gas at
  ambient pressure with `background_gas_concentration(material, :air, ξ_condensed, T)`
  (exported at the top level): a pore space started as a vacuum against a
  101325 Pa boundary draws early product gas inward. For multi-solid or moisture-bearing materials, supply
  `ξ_initial` explicitly so virgin solid, char, moisture, and gases start with
  the right concentrations; a wet material's pore vapour starts in equilibrium with
  its water, the background gas at the rest of the pressure (§5.10.2).
- **Give a wet material a humid reservoir.** An `AmbientGasBC` whose reservoir does not
  name the vapour of a phase change dries the face as if the air were bone dry (§5.3.2).

For deeper background on the boundary physics, the surface Newton solve, and the
radiation models, see Technical Reference §12 (boundary and initial conditions),
§8 (thermal radiation), §7 (energy assembly and the gas enthalpy flux), and §9
(gas transport and pressure).

---

# 6. Meshes and Geometry

The mesh is the spatial backbone of every Pyrolysis.jl simulation: it discretizes the
through-thickness coordinate `z` into the finite-volume cells whose component masses and
energy the solver integrates. A full solve runs on a **line**: a one-dimensional mesh of
cells stacked along `z`, together with a coordinate system and a cross-section measure
that turn node positions into face areas and cell volumes; a mesh of two
dimensions (a planar section, the meridian section of an axisymmetric body or a polar
cross-section) or of hexahedra runs conduction, reactions and gas transport, fixed or
moving with the solid (gas transport on a moving mesh of two dimensions whose nodes keep
to its columns; §6.8). The mesh holds geometry and
nothing else. It carries no component count and no initial state: the problem's
`T_initial` and `ξ_initial` are evaluated at the cell centres when `setup` builds the
problem the integrator runs (Chapter 7). For the
finite-volume discretization see Technical Reference §13; for the moving-mesh (ALE)
formulation, Technical Reference §11.

> **Coordinate convention (read this first).** Throughout Pyrolysis.jl, `z = 0` is the
> **back** face (boundary tag `:bottom` by default, the substrate side) and `z = L` is the
> **exposed surface** (tag `:top` by default). Heat enters from the top; a receding material recedes toward the
> back, whose node is pinned. Cell indices increase from the back (cell 1, next to `z = 0`)
> to the surface (cell `n`, next to `z = L`). The normal of an interior face points toward
> increasing `z`, and the normal of a boundary face points out of the domain.

---

## 6.1 The mesh in one dimension

![Nonuniform column with cell centres, node faces, outward boundary normals and equal-and-opposite owner/neighbour flux contributions.](assets/figures/01_mesh_anatomy.svg)

**Figure 1. Finite-volume mesh anatomy (schematic).** The pinned back is at `z = 0`; heat enters at the exposed face `z = L(t)`. In one dimension each node is a face. An interior flux is oriented from owner to neighbour and contributes equal and opposite extensive rates, so it cancels from the global balance. Widths are deliberately nonuniform. See Technical Reference §13.1 for the face convention and Figure 2 in §13.4 for the framework.

A line mesh consists of:

- **Nodes**, the points that bound the cells. A mesh of `n` cells has `n + 1` nodes at
  strictly increasing positions; node 1 sits at the back, node `n + 1` at the exposed
  surface.
- **Cells**, the finite-volume control volumes. Cell `i` lies between nodes `i` and `i + 1`,
  and its centre is the midpoint of the two. The solver carries, per cell, the mass of every
  component and an energy state (the temperature by default); the concentrations
  `ξ_{j,i} = m_{j,i}/V_i` and the temperature are derived from them in each evaluation.
- **Faces**, the points through which fluxes pass. In one dimension a face sits at a node,
  so there are also `n + 1` faces, face `f` at node `f`. Each face records its two cells,
  `(owner, neighbour)`: interior face `f` has owner `f − 1` and neighbour `f`; boundary
  face 1 is owned by cell 1 and tagged `:bottom` by default; boundary face `n + 1` is owned
  by cell `n` and tagged `:top` by default. Conduction and gas fluxes are evaluated at the
  faces, the boundary conditions on the tagged faces. An interior face carries the tag
  `:interior`, or the name of the interface between two regions it lies on (§7.1.4).

The mesh type is `Mesh{1}`. It holds two things:

- `mesh.topology`, a `MeshTopology`: the faces and cells above, the node count, the
  boundary tags (tag → face ids), the coordinate system, the cross-section measure `A₀`,
  the **pinned** nodes (whose velocity is zero; node 1 on every mesh the constructors build)
  and the **Lagrangian** nodes (which always move with the solid; none by default);
- `mesh.positions`, the reference node positions (one `SVector{1}` per node): the positions
  at which the initial conditions are evaluated and from which a moving mesh starts.

Every metric (face areas, face normals, cell volumes, cell centres) is computed from the
node positions by `Pyrolysis.Meshes.geometry!`, according to the coordinate system (§6.4).
For the default planar coordinates the volume of cell `i` is

```
V_i = A · (z_{i+1} − z_i)
```

with `A` the cross section. You never construct `Mesh` directly; you call one of the three
constructors of §6.2. `solve` and `setup` never modify the mesh you pass: they build their
own topology with the nodes the solve moves (§6.7) and carry the positions in the state.
See Technical Reference §13 for the cell, face and node layout and the operators built on it.

---

## 6.2 Creating a mesh

![Actual constructor coordinates for uniform, surface-refined, back-refined and layered meshes on one 7 mm scale, with a layer-interface node at 6 mm.](assets/figures/09_mesh_constructors.svg)

**Figure 9. Constructor comparison (actual coordinates).** Each mesh spans 7 mm with twelve cells. The stretched meshes use `stretch = 1.2` with opposite refined ends. The layered node list gives eight substrate cells over 6 mm and four coating cells over 1 mm, with a node exactly on the material interface. These modest cell counts make the geometry readable; they are not a resolution recommendation. The Julia generator saves the constructor coordinates as CSV.

Three mesh constructors build a line (`using Pyrolysis` makes them available):

| Function | Purpose |
|---|---|
| `uniform_mesh(L, n_cells; options...)` | Equal cell sizes `Δz = L / n_cells`. |
| `stretched_mesh(L, n_cells, stretch; stretch_from = :top, options...)` | Geometrically graded cells, finest at one end. |
| `line_mesh(x; ...)` | Nodes at any strictly increasing positions you give. |

All three return a `Mesh{1}` with the tags `:bottom` (at the first node) and `:top` (at the
last node) unless the `bottom` and `top` keywords name others, and node 1 pinned. The `options` of the first two are `line_mesh`'s keywords:

| Keyword | Default | Meaning |
|---|---|---|
| `coordinates` | `Planar()` | The coordinate system: `Planar()`, `Cylindrical()` or `Spherical()` (§6.4.1). |
| `cross_section` | `1.0`, `1.0`, `4π` | The cross-section measure `A₀`: the face area of a planar column [m²], the axial length of a cylinder [m], the solid angle of a sphere [sr] (§6.4.2). Must be finite and positive. |
| `bottom`, `top` | `:bottom`, `:top` | The tags of the first and last faces, any two different symbols other than `:interior`. No tag is required: the conditions are keyed by whatever tags the mesh has (§5.1), and the solution's surface and back series read `:top` and `:bottom` unless `solve` names other tags (§9.2). |
| `fixed` | `false` | Pin every node, so that the geometry never changes. |
| `lagrangian` | `Int[]` | The nodes that always move with the solid. |
| `material_axis` | `nothing` | The material axis the line runs along, `1`, `2` or `3`: a property given per axis (`PerAxis`, §3.3.4) takes its entry along it. A line that declares none takes no per-axis property. |

### 6.2.1 Uniform meshes

```julia
uniform_mesh(L::Real, n_cells::Integer; options...) -> Mesh{1}
```

Positional arguments:

- `L`, the thickness of the domain [m]: the nodes run from `z = 0` to `z = L`.
- `n_cells`, the number of cells, at least one.

A 1 cm slab with 100 cells:

```julia
using Pyrolysis

mesh = uniform_mesh(0.01, 100)    # L = 1 cm, 100 cells
```

A typical cone-calorimeter sample, 5.8 mm with 72 cells (0.08 mm per cell):

```julia
sample_thickness = 5.8e-3      # [m]
n_cells          = 72

mesh = uniform_mesh(sample_thickness, n_cells)
```

The node positions are `z_i = (i − 1)·Δz` with `Δz = L / n_cells`, so cell `i` occupies
`[(i − 1)Δz, iΔz]` and, in planar coordinates, every cell has the volume `V_i = A·Δz`. The
composition and temperature of the sample are not part of the mesh: they are the problem's
`ξ_initial` and `T_initial` (Chapter 7; Chapter 5, §5.10).

### 6.2.2 Stretched (graded) meshes

In a cone-calorimeter or fire-exposure problem the steepest temperature and reaction-rate
gradients are at the exposed surface, where the pyrolysis front lives. A graded mesh puts
small cells there and large cells deep in the cold substrate, giving the same accuracy for
fewer cells.

```julia
stretched_mesh(L::Real, n_cells::Integer, stretch::Real;
               stretch_from::Symbol = :top, options...) -> Mesh{1}
```

The arguments beyond the uniform case:

| Argument | Default | Meaning |
|---|---|---|
| `stretch` (positional) | — | The ratio of successive cell sizes away from the refined end. `stretch = 1` is uniform (any value within `1e-10` of one is treated as exactly uniform); `stretch > 1` makes each cell that factor larger than its neighbour on the refined side. A value below one throws an `ArgumentError`: choose the refined end with `stretch_from`, never with `stretch < 1`. |
| `stretch_from` (keyword) | `:top` | The end that gets the finest cell: `:top`, the end at `z = L` (the exposed surface), or `:bottom`, the end at `z = 0` (the back), whatever the `top` and `bottom` keywords tag them. Any other value throws an `ArgumentError`. |

The cell sizes follow a geometric series from the refined end, the finest cell's size
chosen so that the cells sum exactly to `L`:

```
Δz_0 = L · (stretch − 1) / (stretch^n − 1),     Δz_k = Δz_0 · stretch^k
```

The end nodes are placed at exactly `0` and `L`. Fine cells at the exposed surface,
coarser toward the back:

```julia
# 50 cells over 1 cm, the finest (about 8.6 µm) at the exposed surface
mesh = stretched_mesh(0.01, 50, 1.1)

# the same grading with the finest cell at the back face
mesh_back = stretched_mesh(0.01, 50, 1.1; stretch_from = :bottom)
```

A modest ratio (`1.05` to `1.15`) is usually enough. Strong grading produces large
cell-to-cell size jumps, which degrade the accuracy of the face gradients; the conduction
and gas-transport face coefficients are distance-weighted harmonic means, which keeps graded
meshes consistent (Technical Reference §7 and §13), but they do not remove the truncation
error of a large jump. Note how small the surface cell becomes: at `stretch = 1.1` and 50
cells it is about a hundredth of the uniform cell.

> **Tip.** When in doubt, start uniform, run a convergence study (§6.3), and switch to a
> stretched mesh only if a uniform mesh with the same near-surface resolution is too
> expensive.

### 6.2.3 Meshes from a list of nodes

```julia
line_mesh(x::AbstractVector{<:Real};
          coordinates = Planar(),
          cross_section = <default for the coordinates>,
          bottom = :bottom, top = :top, fixed = false, lagrangian = Int[],
          material_axis = nothing) -> Mesh{1}
```

builds a line with nodes at the positions `x` [m], which must be finite and increase
strictly (at least two nodes; non-negative radii in cylindrical and spherical coordinates);
the cells lie between consecutive nodes and are sized independently. Use it to put a node
on every interface of a layered sample, to refine one region by hand, or to start from an
inner radius (a hollow cylinder, for instance). A 6 mm substrate under a 1 mm coating, with
a node on the interface at 6 mm:

```julia
z = [range(0.0, 6e-3; length = 25); range(6e-3, 7e-3; length = 11)[2:end]]
mesh = line_mesh(z)        # 24 substrate cells, 10 coating cells
```

The initial conditions then give each layer its composition; for a material whose first
component is the substrate and whose second is the coating,
`ξ_initial = [z -> z < 6e-3 ? 2000.0 : 0.0, z -> z < 6e-3 ? 0.0 : 900.0]`. Since they are
evaluated at the cell centres, a node on the interface keeps every cell within one layer. When the burnout correction moves a layered mesh, the interface nodes are held to the
solid (§6.7.2).

---

## 6.3 Choosing `n_cells`: resolution versus cost

The number of cells controls both accuracy and run time. There is no universal correct
`n_cells`; it depends on how thin the reacting and thermal layers are relative to the
sample.

- **Resolve the thermal and reaction front.** Under a high cone flux the front can be a
  fraction of a millimetre thick, and you want several cells across it. The cone example
  above uses 72 cells over 5.8 mm. The Douglas-fir convergence example
  (`examples/convergence_douglas_fir.jl`) solves its deck at 15 to 480 cells and tabulates
  the peak mass-loss rate, the ignition time and the solve time against the cell size, so
  you can see where the answer stops moving.
- **Cost grows with the state.** Each cell carries `NC + 1` unknowns (its `NC` component
  masses and its energy state); a moving line adds two per node (position and velocity), a
  mesh of two or three dimensions that moves with the solid the coordinates of each node and
  one multiplier per cell, radiative transfer two per face plus one per beam of a collimated
  or cone heater, a variable cross section two per cell and two for the whole mesh (§6.6,
  §7.8). On a line the state is ordered so that the Jacobian is banded, its bandwidth
  set by the component count rather than the cell count (a variable cross section adds two
  dense rows), so the work of each step grows roughly in proportion to the cells. Time a
  short run at two resolutions rather than guessing.
- **Radiative transfer needs the emission resolved.** Under `RADIATIVE_TRANSFER` each cell
  emits at its own temperature, so keep the optical thickness of a cell, `α_eff·Δz`, at or
  below 0.5 where the solid's own radiation matters: there the discrete radiative
  conductivity is within 5 % of the continuum's, at 1 it is 18 % high, and in an optically
  thick cell it tends to `4σT³Δz` instead of vanishing. An optically thick exposed cell
  emits at its centre temperature, so grade the mesh toward the surface
  (`stretched_mesh`) when the surface is much hotter than the cell beneath it (Technical
  Reference §8.6).
- **Burnout needs its own resolution.** A solve that deactivates cells through a burnout is
  verified at stated cell counts across the vanishing layer; Chapter 10 gives them.
- **Run a convergence study.** Solve the same problem at increasing `n_cells` and watch a
  scalar output of interest (peak mass-loss rate, ignition time, back-face temperature)
  converge. Stop refining when successive results agree to your tolerance. This is the
  recommended way to pick a production resolution; Technical Reference §18 describes the
  verification and convergence methodology.

A complete convergence loop: the same problem at each resolution, two scalars per solve.

```julia
using Pyrolysis

virgin = SolidComponent(:virgin; ρ = 1190.0, φ=.3, c = 1500.0, k = 0.20, λ = 1e-6)
gas    = GaseousComponent(:MMA; M = 0.100, c = 1500.0, k = 0.02,)
pmma   = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),
    name = :PMMA, components = (virgin, gas),
                  reactions = (Reaction(:pyrolysis, :virgin => :MMA;
                                        A = 8.5e12, E = 188e3, h = 870e3),))
bcs = BoundaryConditionSet(
    thermal = (top = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),
               bottom = AdiabaticBC()),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)

for n in (25, 50, 100, 200)
    problem = PyrolysisProblem(
        mesh      = uniform_mesh(0.01, n),
        material  = pmma,
        bc_set    = bcs,
        tspan     = (0.0, 200.0),
    )
    sol = solve(problem; use_ale = true)
    lost = 1 - sol.extras.total_mass[end] / sol.extras.total_mass[1]
    println("n = $n: peak MLR = $(maximum(sol.mass_loss_rate)) kg/(m²·s), ",
            "mass lost = $(round(100lost, digits = 3)) %, T_s = $(sol.surface_T[end]) K")
end
```

When successive lines agree to your target tolerance, you have enough cells.

---

## 6.4 Coordinate systems and the cross section

![Planar slice, cylindrical shell and spherical shell with face-area formulas and the units of the cross-section measure.](assets/figures/10_coordinate_geometry.svg)

**Figure 10. Coordinate-system geometry of a line (schematic).** The three drawn are one-dimensional models: only the through-thickness coordinate or radius is resolved. The drawings illustrate the symmetry used to integrate face area and cell volume; they do not show a mesh of two dimensions, whose measure is in the table of §6.4.1. `cross_section` means area in a slab, axial length in a cylinder, and solid angle in a sphere. The inner and outer shell faces use their own radii; radial meshes starting at the centre have zero inner-face area.

### 6.4.1 Coordinate systems

The coordinate system is a property of the mesh, chosen with the `coordinates` keyword of
the constructor, and the cross-section measure `A` with its `cross_section` keyword. The
two decide how face areas and cell volumes follow from the node positions, and the
measure's meaning depends on the mesh's dimension:

| `coordinates` | Mesh | Position | Face area | Cell volume | `cross_section` | Default |
|---|---|---|---|---|---|---|
| `Planar()` | line | depth `z` | `A` | `A (r₊ − r₋)` | face area [m²] | `1.0` |
| `Cylindrical()` | line | radius `r` | `2π r A` | `π (r₊² − r₋²) A` | axial length [m] | `1.0` |
| `Spherical()` | line | radius `r` | `A r²` | `A (r₊³ − r₋³)/3` | solid angle [sr] | `4π` |
| `Planar()` | quadrilaterals | `(x, y)` | `A L`, `L` the edge's length | `A` times the cell's area | depth [m] | `1.0` |
| `Cylindrical()` | quadrilaterals: a meridian section | `(r, z)`, `r ≥ 0` | `A L (r₁ + r₂)/2`, the surface the edge sweeps | `A ∫ r dA` over the cell's section | wedge angle [rad], in `(0, 2π]` | `2π` |
| `Planar()` | hexahedra | `(x, y, z)` | the face's area | the cell's volume | `1` only | `1.0` |

In cylindrical and spherical coordinates the positions of a line are radii: a mesh from
`uniform_mesh(L, n; coordinates = Cylindrical())` runs from the axis (the `:bottom`
tag, a face of zero area) to the exposed surface at radius `L` (`:top`), so the cylinder or
sphere is heated from outside and recedes toward its axis or centre. On a mesh of
quadrilaterals `Cylindrical()` makes the mesh the meridian section of a body of revolution
about the axis `r = 0`, revolved over the wedge angle `A`; its faces on the axis have zero
area (§6.8). Spherical coordinates are a line's, and a mesh of hexahedra is planar with the
measure 1: the constructors refuse the other combinations, and a wedge angle outside
`(0, 2π]`.

```julia
rod  = uniform_mesh(0.01, 40; coordinates = Cylindrical(), cross_section = 0.1)
ball = uniform_mesh(0.01, 40; coordinates = Spherical())   # the whole sphere, 4π
```

Conduction, reactions, gas transport, surface absorption and the moving mesh are
implemented in every coordinate system of a line, and in either coordinate system of a
mesh of two dimensions, where gas moves on a fixed mesh or on one that moves under the
column closure (§6.8.4). Deactivation is not refused on a radial line, but
the burnout path of Chapter 10 is verified on planar decks only. Two models of a line need
planar coordinates and are refused with an `ArgumentError` otherwise: radiative transfer
(`radiation_model = RADIATIVE_TRANSFER`) and the variable cross section (§6.4.3). On a mesh
of two dimensions a lateral shrinkage law runs in either coordinate system, on a meridian
section with the columns along the axis of revolution (§7.6.2).

### 6.4.2 The cross-section measure `A₀`

A planar one-dimensional model has no real lateral extent, so its cross-sectional area is a
**gauge constant** rather than a physical width. It enters only through the face areas and
cell volumes:

```
V_i = A (z_{i+1} − z_i)          A_face = A   (the same on every face)
```

Because the balances are written per unit volume and the fluxes per unit area, `A` cancels
from the intensive results (temperature profiles, mass-loss rate per unit area, surface
temperature, the per-area surface fluxes). The default `cross_section = 1.0` m² is the
natural choice for almost every planar simulation. The extensive outputs scale with it: the
cell masses `sol.m` [kg], the live inventories `sol.extras.live_mass` [kg] and
`sol.extras.live_energy` [J], and the conservation audit's terms. Set a different area only
when you want those in the units of a physical sample:

```julia
# A 100 cm² sample face; the per-area results are unchanged
mesh = uniform_mesh(0.01, 100; cross_section = 1e-2)
```

In cylindrical and spherical coordinates the measure is not a gauge in the same sense: the
face area varies with the radius, and `A` is the axial length or the solid angle that scales
it. The per-area outputs divide by the current area of the surface faces (`:top` by
default, §9.2).

On a mesh of two dimensions the measure is a constant of the mesh, but for the depth of a
planar section under a lateral shrinkage law (§6.4.3). A planar mesh's depth
is a gauge as a planar line's area is: the extensive outputs (the masses of a snapshot,
`boundary_area`, `boundary_outflow`, `live_mass`, `live_energy`, the audit's terms) are
those of the depth, 1 m by default, and the intensive ones (temperatures, concentrations,
the per-area fluxes and the mass-loss rate) do not depend on it. A meridian section's wedge
angle scales the extensive outputs the same way, the full turn by default, so they are the
totals of the whole body of revolution, and it cancels from the per-area outputs; a wedge
of 1 rad gives the totals per radian. Where Chapter 9 gives an output's unit "for the
mesh's cross-section measure", it is in this sense.

### 6.4.3 The variable cross section (lateral shrinkage)

A charring sample in a cone calorimeter shrinks (or, if intumescent, swells) laterally as well
as through its thickness. The **variable cross section** represents this by one law for the
whole body: the area follows the body's pyrolysis progress,

```
A(t) = A₀ · law(χ̄),          χ̄ = Σ_i G_i / Σ_i M_i
```

with `A₀` the mesh's `cross_section`, `G_i` the cumulative dry pyrolysis gas cell `i` has
produced (the gases the solids give off through the reactions, §7.6.1) and `M_i` the cell's
initial dry solid mass. The law is not a mesh setting: it is the material's `lateral_shrinkage_law`
(Chapter 7, §7.6), and `setup` adds the cross-section rows whenever the material carries one.
The law must be a smooth function (its derivative is taken by automatic differentiation),
positive and finite on `[−0.001, 1.001]`, and equal to one at zero conversion. A variable
cross section needs a moving mesh (`use_ale = true`): a planar line, or a mesh of
quadrilaterals under the column closure whose columns run along a coordinate axis (§7.6.2).

On a planar line `A` is the area of every face. On a mesh of two dimensions the ratio
`A/A₀ = λ²` is that of the area across the columns, and `λ` the stretch of each of its two
directions: a planar section's width follows `λ` and its depth is `A₀ λ`, while a meridian
section's radii follow `λ` and its wedge angle stays.
`sol.extras.cross_section_area_history` reports the measure in force: the area [m²] on a
planar line, the depth [m] on a planar section, the constant wedge angle [rad] on a
meridian one.

With a variable area, `sol.mass_loss_rate` is per unit **current** area of the surface faces and
`sol.extras.MLR_gauge` per unit **initial** area, which keeps the latter comparable with a
fixed-area run and with a load-cell measurement on the original sample face. See Technical
Reference §10 for the model.

---

## 6.5 Inspecting a mesh

The mesh constructors are exported at the top level; the mesh's own functions live in the
`Pyrolysis.Meshes` submodule and are not part of the curated top-level surface. Import
them by name from `Pyrolysis.Meshes`, or bring in every submodule's exports with
`using Pyrolysis.Internal` (Chapter 1, §1.9). They take the topology, `mesh.topology`.

### 6.5.1 Size and tags

| Call | Returns |
|---|---|
| `n_cells(topo)` | Number of cells `n`. |
| `n_nodes(topo)` | Number of nodes (`n + 1`). |
| `n_faces(topo)` | Number of faces (`n + 1`). |
| `boundary_tags(topo)` | The boundary tags, sorted: `[:bottom, :top]`. |
| `boundary_faces(topo, tag)` | The face ids carrying `tag` (an `ArgumentError` for an unknown tag). |
| `interior_tags(topo)` | The tags of interior faces other than `:interior`, sorted: the interfaces of a problem's mesh (§7.1.4). |
| `interior_faces(topo, tag)` | The interior faces carrying `tag`, in order. |
| `is_fixed(topo)` | Whether every node is pinned. |

```julia
using Pyrolysis
using Pyrolysis.Meshes: n_cells, n_nodes, n_faces, boundary_tags, boundary_faces

mesh = uniform_mesh(0.01, 100)
topo = mesh.topology
n_cells(topo), n_nodes(topo), n_faces(topo)    # (100, 101, 101)
boundary_tags(topo)                            # [:bottom, :top]
boundary_faces(topo, :top)                     # [101], the face at z = L
boundary_faces(topo, :bottom)                  # [1], the face at z = 0
topo.coordinates, topo.cross_section           # (Planar(), 1.0)
topo.pinned                                    # [1], the back node
```

The boundary conditions are keyed by these tags (Chapter 5): the `top` entries of a
`BoundaryConditionSet` apply on the faces tagged `:top`, the `bottom` entries on `:bottom`,
and a tag the set does not name is adiabatic and impermeable. A line built with
`line_mesh(x; bottom = :rear, top = :front)` has the tags `[:front, :rear]`, and its
conditions are keyed `front` and `rear`.

The interior faces carry the tag `:interior`, except those on an interface between two
regions of a problem, which carry the interface's name (§7.1.4). `interior_tags(topo)`
lists the interface names a mesh carries (sorted, `:interior` left out) and
`interior_faces(topo, tag)` the interior faces of one of them, in order.

### 6.5.2 Node positions, cell centres and volumes

```julia
using Pyrolysis.Problem: cell_centers, cell_volumes

z  = first.(mesh.positions)      # node positions [m]: z[1] = 0.0, z[end] = 0.01
xc = cell_centers(mesh)          # cell centres [m]: 5.0e-5 … 0.00995
V  = cell_volumes(mesh)          # cell volumes [m³]; sum(V) == 0.01 × 1.0
```

`cell_centers` returns the points at which the problem's initial conditions are evaluated:
the midpoints of the cells at the reference positions, on a line. On a mesh of two or
three dimensions it returns the cells' centroids as `SVector`s; on a meridian section the
centroid of the cell's quadrilateral in the `(r, z)` plane, not weighted by the radius,
and `cell_volumes` the volumes the sections sweep within the wedge.

### 6.5.3 Every metric: `MeshGeometry`

The full set of metrics at one set of node positions is a `MeshGeometry`, filled by
`geometry!` (the only function that writes one):

```julia
using Pyrolysis.Meshes: MeshGeometry, geometry!

g = MeshGeometry{Float64}(topo)
geometry!(g, first.(mesh.positions), topo.cross_section, topo)

g.cell_volume       # V_i [m³]
g.cell_center       # cell centres, one SVector{1} per cell [m]
g.face_area         # face areas [m²]
g.face_normal       # unit normals: −1 on the bottom face, +1 elsewhere
g.face_center       # face positions [m]
```

The element type follows the positions, so the same function evaluates the geometry of a
dual-number state; this is how the Jacobian differentiates through a moving mesh. To get
depth profiles from a solution, use the solution's own positions instead (§6.7.3), which
are those of the solve at each saved time.

---

## 6.6 Where the mesh lives in the state

Most users never touch the raw state vector: `solve` returns a `PyrolysisSolution` with
named fields (Chapter 9). For a custom loop over `setup` and `integrate`, or a callback that
reads the integrator's state, it helps to know how the mesh enters the state. The state is a
sequence of node blocks and cell blocks: on a line, node 1, cell 1, node 2, cell 2, …,
cell `n`, node `n + 1`, so every row couples only to its neighbours and the Jacobian is
banded.

| Block | Holds | Present when |
|---|---|---|
| node `k` | position `x_k` [m], its `D` coordinates on a mesh of `D` dimensions | moving mesh (`use_ale = true`) |
| node `k` | velocity `w_k` [m/s], `D` components | moving line, or a prescribed mesh velocity (§8.7) |
| node `k` | the radiative fluxes of the face at that node: `I⁻_k` toward the back, `I⁺_k` toward the exposed face, then one beam per heater direction [W/m²] | `radiation_model = RADIATIVE_TRANSFER` |
| cell `i` | masses `m_{i,1} … m_{i,NC}` [kg], energy state (`T_i` [K] or `H_i` [J]) | always |
| cell `i` | conversion history `G_i`, `M_i` [kg] | variable cross section, or `setup`'s `history = true` on a mesh of two or three dimensions |
| cell `i` | the `D × D` deformation gradient `F_i`, column by column | `setup`'s `deformation = true` on a moving mesh of two or three dimensions |
| cell `i` | multiplier `φ_i` [m²/s] of the mesh closure | mesh of two or three dimensions that moves with the solid, under either closure (§8.7) |
| global | cross section `A` (a line's area [m²]; on a mesh of two dimensions its measure at the start, the depth [m] of a planar section or the wedge angle [rad] of a meridian one, times the lateral law's ratio), lateral strain rate `θ_A` [1/s] | variable cross section |

The node velocities, the multipliers, the radiative face fluxes, `A` and `θ_A` are algebraic
unknowns (rows of the system without a time derivative); the others are differential. A fixed
mesh carries no node unknowns at all: its geometry is constant. Never compute an index by
hand; the layout of a set-up problem gives every index through functions of
`Pyrolysis.States` (reachable through `Pyrolysis.Internal`):

```julia
using Pyrolysis.Internal: mass_index, energy_index, position_index, velocity_index,
                          state_length

cp = setup(problem; use_ale = true)          # `problem` as in §6.3, 50 cells
layout = cp.def.layout
state_length(layout)                         # 252 = 50 × (2 + 1) + 51 × 2
cp.u0[energy_index(layout, 50)]              # temperature of the surface cell [K]
cp.u0[mass_index(layout, 50, 1)]             # its mass of component 1 [kg]
cp.u0[position_index(layout, 51)]            # the surface node's position [m]
cp.u0[velocity_index(layout, 51)]            # and its velocity [m/s]
```

On a mesh of two or three dimensions the block of a cell follows those of its nodes that no
earlier cell has placed; `position_index(layout, k, a)` gives the row of coordinate `a` of
node `k`, and `multiplier_index(layout, i)` that of the multiplier of cell `i`.

Chapter 11 describes the layout, the residual and the other building blocks `Internal`
exposes; Technical Reference §13 the state mapping from these unknowns to concentrations,
temperatures and volumes.

---

## 6.7 Fixed and moving meshes

![Aligned before and after strips for fixed, Lagrangian and corrected ALE meshes, with distinct mesh nodes and material markers.](assets/figures/03_mesh_motion.svg)

**Figure 3. Three mesh descriptions (schematic).** All panels share the same initial length and pinned back. A fixed mesh represents conversion as condensed-density loss in unchanged volumes, shown by lighter shading. With `c = 0`, nodes follow the solid. Corrected ALE lets interior nodes move relative to the same material motion: $w=v_s+c$ and the inventory transport velocity relative to the mesh is $v_s-w=-c$. The hollow material markers are separate from the filled mesh nodes; their redistribution is illustrative, not a computed trajectory.

The `use_ale` keyword of `solve` (default `false`) decides whether the nodes move.

### 6.7.1 Fixed mesh: the default

With `use_ale = false`, every node is pinned for the whole solve. The geometry (cell
centres, volumes, face positions) is constant, and the state holds only the cell blocks (and
the radiative face fluxes under `RADIATIVE_TRANSFER`). This is the right choice for problems whose
thickness does not change appreciably: TGA-like idealizations, inert or weakly reacting
slabs, and conduction studies. On a fixed mesh a reacting material that loses mass becomes
less dense in place; its surface does not recede.

```julia
sol = solve(problem)                         # fixed mesh (use_ale = false)
```

A fixed mesh can deactivate burned-out cells (`deactivation = true`, Chapter 10): from the
exposed side, each cell whose reactive inventory falls below the threshold goes, with the
spent cells above it when they reach the exposed face; its condensed inventories pass to
the live cell beneath it, and the gas it held is vented and recorded in the deactivation
event, since the receiver's pores could hold it only at a higher pressure. A cell below
the threshold beneath a cell that still holds its material is a cavity and ends the solve
with outcome `:interior`. A material that regresses belongs on the moving mesh.

### 6.7.2 Moving mesh: `use_ale = true`

With `use_ale = true`, the node positions become part of the solved state, and with them the
unknowns that move the nodes: on a line the node velocities, on a mesh of two or three
dimensions that moves with the solid one multiplier per cell (§6.6, §8.7). On a line the
back node stays pinned at rest, and every other node moves with the velocity

```
w = v_s + c
```

the solid velocity `v_s` plus a correction `c`. The solid velocity comes from the cells'
volume balances: one algebraic row per cell, on the velocity of its node farther from the
pinned node, states that the solid velocity across the cell's faces accounts for the volume
change of its reactions (the strain rate `θ`, Technical Reference §10), so the rows are
swept from the back node outward. The positions follow `dx_k/dt = w_k`, and the cell volumes
are always computed from the positions, so the discrete geometric conservation law holds by
construction (Technical Reference §11). The velocities are consistent with the rows at the
start of the solve and after every deactivation event.

Without a correction (`c = 0`) the mesh moves with the solid: every component, pore gas
included, rides the mesh, and the gas moves relative to it only through its transport flux.
The mesh contracts as a pyrolyzing solid shrinks and expands for a swelling or intumescent
one. A correction moves the mesh relative to the solid, and the inventories then cross the
faces at the relative velocity `−c`. The correction a solve uses is decided by `setup`: on a
moving mesh with `deactivation = true` and a layer that can burn out, the equidistribution
correction, which thins a vanishing layer's cells together so that the layer leaves in one
deactivation event; otherwise none (§7.3.3, Chapter 10). Under the equidistribution
correction the interior nodes between cells that start with different condensed components,
the layer interfaces, are Lagrangian nodes that always move with the solid, and so are, under
any correction, the nodes of an interface with a finite contact conductance or a seal and the
nodes between regions that hold different components (§7.1.4); the `lagrangian` keyword of
`solve` names them explicitly.

```julia
sol = solve(problem; use_ale = true)         # the mesh follows the solid
```

The solve ends with return code `:Terminated` and outcome `:min_thickness` when the
thickness, from the back node to the outermost live node, falls below `min_thickness`
(default `1e-6` m); on a mesh of two or three dimensions the stop reads the shortest line
of nodes along the columns the mesh declares (§6.8.1), or the smallest extent of a live
cell where it declares none (§8.7). Use a moving mesh when surface regression or volume change is an output
you want resolved geometrically, and whenever a material recedes; a variable cross section
requires it (§6.4.3).

### 6.7.3 Node positions in the solution

A moving-mesh solution on a line records the geometry at every saved time:

| Field or accessor | Contents |
|---|---|
| `sol.z` | Node positions, `n_nodes × n_times` [m]; `NaN` beyond the outermost live node. `0 × 0` on a fixed mesh. |
| `get_profile(sol, :z, k)` | The node positions at saved time `k`; on a fixed mesh the mesh's positions. |
| `sol.cell_centers` | Cell centres, `n_cells × n_times` [m]; `NaN` in a deactivated cell. |
| `sol.cell_centers[:, k]` | The cell centres at saved time `k`. |
| `sol.correction_velocity` | The node corrections `c = w − v_s`, `n_nodes × n_times` [m/s]; zero without a correction, `0 × 0` on a fixed mesh. |
| `sol.extras.thickness_history` | The distance from the first node to the outermost live one [m]. |
| `sol.extras.min_cell_thickness` | The smallest extent of a live cell, on a line the thickness of the thinnest live cell [m]. |

On a mesh of two or three dimensions the arrays of positions and corrections are empty:
the node positions and cell centres of snapshot `k` are `snapshot(sol, k).x` and
`snapshot(sol, k).cell_centers`, and `sol.boundary_position[tag]` follows each boundary
tag (§9.2, §9.4). A moving mesh that declares its columns (§6.8.1) reports the thickness of
each of them in `sol.columns` and their mean in `thickness_history`, which is `NaN` on every
other mesh of two or three dimensions (§9.7).

```julia
sol = solve(problem; use_ale = true)
z_end  = sol.z[:, end]                    # node positions at the last saved time [m]
x_end  = sol.cell_centers[:, end]          # cell centres there, for a T(z) profile
x_0    = sol.cell_centers[:, 1]  # the initial centres
L_t    = sol.extras.thickness_history     # the sample thickness over time [m]
fields = sol(50.0)                        # the fields at t = 50 s, positions included
fields.z[end]                             # the surface position at 50 s [m]
```

Plot a temperature profile against `sol.cell_centers[:, k]` with `sol.T[:, k]`, so
the depth axis spans the thickness the sample had at that time. Chapter 9 describes the
solution object and its interpolation.

---

## 6.8 Meshes of more than one dimension

### 6.8.1 Constructors

Four constructors build meshes of quadrilaterals, and the first two meshes of hexahedra:

- `box_mesh(xs, ys[, zs]; transform = identity, coordinates = Planar(), cross_section,
  pinned = nothing, fixed = false, lagrangian = Int[], columns = nothing)` on the tensor
  product of strictly increasing node coordinates, each node optionally moved by
  `transform(x::SVector) -> SVector`, with the sides tagged `:left`/`:right` along x,
  `:bottom`/`:top` along the last axis and, in 3D, `:front`/`:back` along y;
- `cell_mesh(positions, cells; tag, coordinates = Planar(), cross_section,
  pinned = nothing, fixed = false, lagrangian = Int[], columns = nothing)` from node
  positions and each cell's corner nodes, the faces found by matching node sets, each
  boundary face tagged by `tag(i, k, s)` (cell `i`, axis `k`, side `s`);
- `annulus_mesh(r, n_θ; cross_section, pinned = nothing, fixed = false, lagrangian = Int[])`,
  a full annulus of `n_θ ≥ 3` cells around on the strictly increasing radii `r` [m]
  (§6.8.3);
- `sector_mesh(r, θ; cross_section, pinned = nothing, fixed = false, lagrangian = Int[])`,
  a sector of an annulus on the radii `r` and the strictly increasing node angles `θ`
  [rad] (§6.8.3).

They return a `Mesh{2}` or `Mesh{3}` whose metrics `geometry!` computes exactly for the
multilinear cells. `cross_section` is the measure of §6.4.1: by default the depth 1 m of a
planar mesh of quadrilaterals and the full turn `2π` of a meridian section (§6.8.2).
`pinned` lists the tags whose faces' nodes are pinned. The default, `nothing`, pins in
`box_mesh` the side the box's columns start from: `:bottom` for columns along the last axis
and for a box without columns, `:left` for columns along the first, and no node where that
side is the axis of revolution (§6.8.2). In `cell_mesh` it pins the faces tagged `:bottom`
where the mesh has that tag and no node otherwise, whatever `columns` says, and a polar
mesh, which has no `:bottom`, pins none. `fixed = true` pins every node.

`columns` declares the lines of nodes the solid moves along on a moving mesh. The column
closure, which a mesh of quadrilaterals that declares its columns takes by default, keeps
every node to its line (§8.7), and the thickness stop reads the lines' lengths. A box
declares its lines of nodes along its last axis by default, and those along its axis `k`
with `columns = k`. Under a `transform` a node's direction is that of the chord between its
neighbours on its line; a `transform` that bends the lines leaves the box without columns,
and a `columns = k` that asks for them is then refused. `cell_mesh` declares none unless
`columns` gives them, as the coordinate axis `k` they all run along or as one direction per
node (a nonzero vector, normalized by the constructor). They must be straight columns: in
every cell the sides that lie between two columns run along them, and only the two sides
the columns cross do not. A mesh that declares anything else is refused, naming the first
such cell (`the mesh's lines of nodes are not straight columns: at cell 1 a motion along the
columns declared would sweep a side that lies between two of them`; §15.2.4).
`node_lines(topology, positions)` of `Pyrolysis.Meshes` returns the lines of nodes as
`lines`, the boundary tags at the two ends of each as `tags`, and the columns of cells
between them as `cells`.

```julia
using Pyrolysis
using Pyrolysis.Meshes: boundary_tags, node_lines

slab = box_mesh(range(0.0, 0.02; length = 5), range(0.0, 0.01; length = 4))
boundary_tags(slab.topology)        # [:bottom, :left, :right, :top]
slab.topology.columns               # 2: the columns run along the last axis
node_lines(slab.topology, slab.positions).lines[1]   # [1, 6, 11, 16], from :bottom to :top
```

### 6.8.2 Axisymmetric meshes

With `coordinates = Cylindrical()` a mesh of quadrilaterals is the meridian section of a
body of revolution: the node positions are `(r, z)` with `r ≥ 0`, and the section is
revolved about the axis `r = 0` over the wedge angle `cross_section`, in `(0, 2π]`, the
full turn by default. A face's area is the surface its edge sweeps, `A L (r₁ + r₂)/2`, a
cell's volume the ring its section sweeps, and a cell's centre the centroid of its section
in the `(r, z)` plane, not weighted by the radius. A cell's value is the field at that
centre: an initial condition that varies with `r` gives the cell its value there, which
differs from the field's mean over the ring at second order in the cell size. A boundary
face whose nodes all lie on `r = 0` is tagged `:axis` without calling `tag`, and `tag` may
not return `:axis` for another face of such a mesh; on every other mesh `:axis` is an
ordinary tag name. The axis faces have zero area: the axis carries no flux and takes no
condition (§5.1.1). `box_mesh(r, z; coordinates = Cylindrical())` is a solid cylinder
where `r[1] = 0`, its faces on the axis tagged `:axis` in place of `:left`, and a hollow
one where `r[1] > 0`. Its columns (§6.8.1) run along `z` by default, for a body that shrinks
along its axis, its `:bottom` pinned; `columns = 1` declares them along `r`, for one that
shrinks along its radius. Radial columns start from `:left`, which a hollow cylinder pins,
or from the axis of a solid one, where the constructor pins no node: the closure holds
the nodes on the axis at `r = 0` (§5.1.1).
A node at negative radius is refused by name (`node 3 lies at the
negative radius -0.001: a meridian section lies in r ≥ 0`). The meridian section holds
what is symmetric about the axis: a material, a load or a motion that varies around the
axis has no representation on it, and a material that conducts along its axes keeps the
azimuth a principal direction of its frame (§6.8.5).

A solid cylinder of radius 2 cm and height 8 cm, heated by convection through its side and
its ends, solved on the upper half of its meridian section with the mid-plane declared a
symmetry plane:

```julia
using Pyrolysis
using Pyrolysis.Meshes: boundary_tags

rod = box_mesh(range(0.0, 0.02; length = 11), range(0.0, 0.04; length = 21);
               coordinates = Cylindrical())
boundary_tags(rod.topology)         # [:axis, :bottom, :right, :top]
rod.topology.cross_section          # 2π, the full turn

solid = Material(
    name = :inert,
    components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
)
problem = PyrolysisProblem(
    mesh = rod,
    material = solid,
    bc_set = BoundaryConditionSet(
        thermal = (right = ConvectiveBC(h = 20.0, T_inf = 600.0),
                   top = ConvectiveBC(h = 20.0, T_inf = 600.0)),
        symmetry = (:bottom,),      # the mid-plane z = 0
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 600.0),
)
sol = solve(problem)

sol.boundary_T[:right]              # the side's area-weighted temperature [K]
sol.boundary_T[:axis]               # the mean temperature of the cells on the axis [K]
sol.boundary_area[:right]           # the side's area, 2π × 0.02 m × 0.04 m [m²]
k = length(snapshot_times(sol))
probe(sol, :T, (0.001, 0.001); snapshot = k)   # the cell at the cylinder's centre [K]
```

### 6.8.3 Polar cross-sections

`annulus_mesh` and `sector_mesh` build polar meshes in planar coordinates, their measure the
depth: the nodes lie at `(r_i cos θ_j, r_i sin θ_j)`, joined by straight chords, the radial
index fastest, so every cell's reference axes are radial and counter-clockwise.
`annulus_mesh(r, n_θ)` spaces `n_θ` angles evenly and closes the last ring of cells on the
first, so it has no boundary along `θ`: its tags are `:inner` and `:outer`.
`sector_mesh(r, θ)` spans less than a full turn and adds `:start` on the ray at `θ[1]` and
`:stop` on the ray at `θ[end]`; a cell spanning more than π is refused as not valid. The
chords make the mesh's area `(n_θ/2) sin(2π/n_θ) (r_o² − r_i²)`, short of the annulus's
by a relative `O(n_θ⁻²)`; a cell's centre is the planar centroid of its trapezoid, and a
face's centre, where an `AtFace` parameter is evaluated, the midpoint of its chord, inside
the circle.

`sector_mesh` declares its rays as its columns (§6.8.1), unless a cell of it spans a half
turn, and pins no node unless `pinned` names a tag. A sector that moves under the column
closure therefore names the circle that stays at rest,
`sector_mesh(r, θ; pinned = (:inner,))`; without it `setup` refuses the problem (`the line
of nodes from node 1 (:inner) to node 5 (:outer) has no node at rest: under the column
closure one end of every line is held, by a pinned tag, a symmetry plane or the axis`).
`annulus_mesh` declares no columns: a closed ring has as many rays as cells around it, and
where that number is even the cells' volume balances do not determine a motion along the
rays. A full ring that moves takes the potential closure, under which gas transport and an
orientation are refused on a moving mesh (§6.8.4). To move a ring under the column
closure, model a sector of it between two symmetry planes: half of a ring that is
symmetric about a diameter is
`sector_mesh(r, range(0.0, π; length = 25); pinned = (:inner,))`, with
`symmetry = (:start, :stop)` in the problem's `BoundaryConditionSet` (§5.1.1).

Both polar meshes refuse an inner radius that is not positive (`a polar mesh needs a positive inner
radius: a solid disc is not a mesh of quadrilaterals about its centre`): a solid disc is
run as an annulus with a small insulated hole, its pith, which takes no condition. The hole
changes the field by a closed form that V-HC-09b to e verify: for a mode `cos pθ` the
change is largest on the hole's circle, about `(r_i/r_o)^p` of the mode's amplitude, and
falls away from it, so a hole of 5 % of the outer radius leaves 5 % of a uniform
gradient's amplitude (`p = 1`, the mode it represents worst) at its edge and 0.4 % at half
the outer radius.

```julia
ring = annulus_mesh(range(0.005, 0.05; length = 9), 48)   # 8 rings of 48 cells, 1 m deep
boundary_tags(ring.topology)        # [:inner, :outer]
problem = PyrolysisProblem(
    mesh = ring,
    material = solid,
    bc_set = BoundaryConditionSet(
        thermal = (outer = HeatFluxBC(AtFace((x, t) -> x[1] > 0 ? 2e4 : 0.0)),),
    ),                              # half the outer circle heated, the pith insulated
    T_initial = x -> 300.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 60.0),
)
sol = solve(problem; surface = :outer)
sol.surface_T                       # the outer circle's area-weighted temperature [K]
sol.boundary_area[:outer]           # the chords' length times the depth [m²]
sol.boundary_position[:outer].mean  # NaN: the circle closes on itself
```

### 6.8.4 What runs on these meshes

`solve` runs on a mesh of quadrilaterals, planar or a meridian section, and on a mesh of
hexahedra: conduction, isotropic or along the axes of a material whose conductivity is
given per axis under the problem's orientation (§6.8.5), the material's reactions, per-tag
thermal conditions (a tag the `BoundaryConditionSet` does not name is adiabatic), symmetry
tags (§5.1.1), and gas transport, with a mass condition on any tag (§5.3). The mesh is
fixed, or it moves with `use_ale = true` in one of three ways:

- **along its columns**, under the column closure (`closure = :column`, the default on a
  mesh of quadrilaterals that declares its columns, as `box_mesh` and `sector_mesh` do;
  §6.8.1): every node keeps to the direction of its column, so all of a cell's volume
  change goes along the columns, and every line of nodes along them is held at one end;
- **in every direction no wall holds**, under the potential closure
  (`closure = :potential`, the default on every other mesh of two or three dimensions,
  hexahedra included), which is meant for a slab between slip walls with one free surface;
- **by a prescribed mesh velocity**, `correction = PrescribedCorrection(w)` with `w(x, t)`
  returning each node's velocity vector, for verification (the material must neither react
  nor change phase).

Under either closure each cell has one multiplier, and the node velocities are those of
least lumped-volume norm that satisfy every cell's volume balance (§8.7). On a meridian
section the radial velocity component of every node on the axis is held at zero in each of
the three, a prescribed velocity included, whatever `w` returns there; a symmetry tag holds
its nodes' component along its normal likewise (§5.1.1).

```julia
sol = solve(problem; use_ale = true)                      # along the columns the mesh declares
sol = solve(problem; use_ale = true, closure = :potential,
            slip = (:left => 1, :right => 1))             # a slab between slip walls
```

While such a mesh moves, gas transport (Technical Reference §13.6.1), an orientation
(§6.8.5) and a lateral shrinkage law (§7.6.2) run on quadrilaterals under the column closure
alone: under the potential closure, under a prescribed mesh velocity and on hexahedra
`setup` refuses each of the three by name (§15.2.3).

The potential closure without slip walls runs as well, but it is not a model of a body
shrinking freely on several sides: it moves the free nodes by the velocity of least norm,
which no mechanics of the body decides. The column closure is the model of a body whose
nodes move along its columns; a body with no wall and no held end on several sides has no
model under either closure.

Where neighbouring columns shrink by different amounts, the least norm gives the rows of
the mesh a part that alternates from one column to the next. Its height falls as the mesh
is refined; its slope from one column to the next, which ends a solve that carries gas
(below), need not (§8.7, §15.1.1, Technical Reference §11.3.5). On a meridian section whose columns run along
the axis of revolution the cells count in the norm by the inverse square of their mean
radius at the start, so that the motion near the axis does not grow with the mesh; where
the columns are given node by node every cell counts alike.

**Gas transport.** On a fixed mesh (`use_ale = false`, the default) and on a mesh of two
dimensions that the column closure moves, a gas-bearing
material moves its gas as on a line, under its `LumpedTransfer` or `DustyGas` law (§7.5):
one conservative flux of each gas through each interior face between live cells, from the
line's interface law with each cell's coefficients along the face's normal and its
distance to the face along it, the gas carrying its enthalpy across the face; and through
each face of a tag under an open mass condition, by the surface solve of §5.4 (§5.11.6 opens
a section on three sides). The flux of an interior face is taken along the line between
its two cell centres, and that of a boundary face along the line from its cell's centre to
the face's centre. It is the flux along the face's normal where the coefficients carry the
gas along that line: the face is then K-orthogonal for the gas, as Technical Reference
§13.9.7 says of conduction. `setup` measures at the start, at every interior face between
live cells that carries gas and every boundary face under a reservoir, a hydraulic
resistance or a pressure gradient, the angle between the direction `K n` in which the
tensors of the Darcy mobility and of the wall transfer coefficient carry gas through the
face and that line, the largest over the face's two sides (a side whose tensor carries
nothing along the normal adds none). It refuses the problem where the largest angle
exceeds 1° (`the mesh is not aligned with the gas transport: at the face … of :… the flux
direction K n lies …° off the line the two-point flux is taken along (at most 1° is
accepted; mean …° over … faces)`), and logs one above `1e-8` rad (`setup(): the gas
transport is K-orthogonal to within …° (face …; mean …° over … faces)`). An isotropic
material on a mesh of rectangles, boxes, a meridian section of rectangles or an annulus,
and a material whose axes follow the mesh's directions there (`grain_along` along them,
rings about the centre of an annulus), have no angle beyond round-off; skewed or distorted
cells, or a per-axis material's frame turned against the mesh, have one. The part of the
flux the two-point form leaves out does not vanish as the mesh is refined: at 1° it is at
most `tan 1° = 1.7 %` of the flux a pressure gradient of the same size would drive along
the normal, and V-GT-10d, whose faces lie up to 0.75° off, holds each side's outflow
within 2 % of the exact one at every resolution, without an order.

On a fixed mesh, where the direction of `K n` changes with the state, under a frame that puts
axes of different transport laws at an angle to a face, `solve` reads the angle at every accepted
step: the first accepted state where it exceeds 1° ends the solve with return code
`:Terminated`, outcome `:misaligned` and a warning naming the time, the face and the angle
(§8.14). `sol.gas.orthogonality` holds the largest angle at each saved time [rad], and
`sol.gas.pressure_min` and `sol.gas.pressure_max` the extremes of the pore pressure (§9).

**Gas on a moving mesh.** Under the column closure, the default on a mesh of quadrilaterals
that declares its columns, the same flux moves the gas over the faces where they stand at
each state, under an orientation with the material's frame convected with the solid
(§6.8.5). The cells are the solid's, so only gas crosses a face: it leaves through the tags
whose mass condition passes it, as on a fixed mesh, and no solid crosses a boundary. `setup`
refuses gas transport on every other moving mesh of more than one dimension:

- under the potential closure, named or the default of a mesh that declares no columns, a
  full ring from `annulus_mesh` among them (`gas transport on a moving mesh is supported
  under the column closure alone (closure = :column, on a mesh that declares its columns)`);
- under a prescribed mesh velocity (`gas transport under a prescribed mesh velocity is a
  line's: the mesh has 2 dimensions`);
- on hexahedra that move (`gas transport on a moving mesh needs a line or a mesh of two
  dimensions: the mesh has 3 dimensions`).

On those meshes a gas-bearing material runs only where its gas cannot move (every mass condition
impermeable or a prescribed flux of zero, no transfer coefficient or permeability), and the
gas a reaction produces stays in its cell, at the cell's temperature. On a mesh that moves
with the solid no mass then crosses a boundary: `sol.boundary_outflow` is zero on every tag,
and `sol.mass_loss_rate` is zero where the mesh has a surface tag and `NaN` where it has none.
Under a prescribed mesh velocity the mesh moves over the solid, every component crosses a
moving boundary face with it, and the outflow is not zero.

A mesh that carries gas starts from level rows: its rows, the faces across its columns,
normal to its columns, and the grain along either. `setup` makes the test of 1° once, on the
mesh as built, and on a moving mesh its refusal ends `; a moving mesh carries gas from a start
that meets this, its rows normal to its columns and the grain along either`. A mesh whose rows
start tilted by more than 1° is refused even with the grain exactly along them, a tapered
sample or a mesh built from the end of an earlier run among them, though a solve may tilt its
rows further.

The two-point flux leaves out the part of the gas flux that runs along a tilted face, and the
error grows with the tilt. Two stops end the solve, each at the first accepted state past its
limit, with return code `:Terminated`, outcome `:misaligned` and a warning of its own that
names the time, the face and what the stop read (§15.1.1):

- **the dropped conductance**, the share of a face's gas conductance along the grain that the
  two-point flux leaves out, above 0.3. On rows tilted by `θ` with the grain along the rows or
  the columns it is `c₂ tan θ/c₁`, `c₁` and `c₂` the conductances along and across the grain:
  0.3 is a tilt of 17° for a material that passes gas alike in every direction, of 72° at a
  ratio `c₁/c₂` of 10 and of 1.7° at a ratio of 0.1;
- **the alternation of the rows**, the slope by which they zigzag from one column to the next,
  above 0.2. There the error follows the slope of the zigzag, which the dropped conductance
  does not show. A single bend and a smooth hump do not count as alternation.

The two stops end a solve whose flux may be far off; they do not bound the error of one that
runs on. On steady flows on 200 × 40 cells, against finite elements on two to four times the
mesh, the errors were these, the peak pressure read as the peak of `P² − P₀²` with `P₀` the
ambient pressure (Technical Reference §13.6.1):

- On rows that tilt smoothly, at a ratio of 10 between the conductances along and across the
  grain, the peak pressure was off by 2.5 % at a tilt of 24°, 5 % at 41°, 8 % at 53° and 10 %
  at 60°, tilts the limit of 0.3 admits, and by less at ratios of 30 and 100; on 100 × 20
  cells it was off by 5.2 % at 32° already. At ratios from
  100 to 10⁴ and tilts of up to 17° it was off by at most 0.22 %, and with sealed ends the
  share of the outflow through a quarter of the top by at most 0.35 percentage points
  (V-GT-14). With open ends the split of the outflow errs by more: at a ratio of 10⁴ the share
  through one half of the top was off by up to 0.38 points, against 0.11 with sealed ends.
- On rows that zigzag from one column to the next, at ratios of 10, 100 and 10⁴, the peak
  pressure was off by 1.6, 2.7 and 3.7 % at a slope of 0.2. A strongly or unevenly shrinking
  slab can reach that slope, and its run then ends early, where its flux may be off by a few
  percent only: a slab of wood 2 cm wide and 1 cm
  thick on 40 × 20 cells, its grain along its rows at a ratio of 100, heated from 450 K by
  80 kW/m² over half of its top, ends at 9.7 s of 60.
- Rows that rise over two columns and fall over the next two do not count as alternation, and
  the flux errs on them too: at a ratio of 100 the peak pressure was off by 9 % at a slope of
  0.6 and by 17 % at a slope of 1. Read the largest tilt beside the alternation.

Neither stop says anything of what a coarse mesh gets wrong with its rows level, nor of the
error of the frame, which is convected along the mesh's own edge (§6.8.5).

A solution reports the three measures, `extras.row_tilt` [rad], `gas.dropped_conductance` and
`extras.row_alternation` (§9.3): read them before a gas flux on tilted rows is relied on. The
stops read every accepted step and the series the output times, which can miss a transient.

Its grain keeps the Douglas fir section of §5.11.6 from the first stop. Moving with its solid
on 20 × 10 cells, over 600 s,

```julia
section = douglas_fir_section(20, 10; grain = true, fixed = false, t_end = 600.0)
sol = solve(section; DOUGLAS_FIR_SOLVE..., use_ale = true, pressure_tolerance = 10.0)
```

runs to the end: its rows tilt by up to 20.3°, the flux leaves out at most 0.037 of the
conductance along the grain, and the rows alternate by at most 0.040. On 40 × 20 cells the
three are 31.2°, 0.060 and 0.040. With `grain = false`, the isotropic wood, the solve on
20 × 10 cells ends `:misaligned` at 446.8 s, at a face tilted by 16.8°, where the flux leaves
out 0.30 of the conductance.

**Faces aligned with the transport.** On a fixed mesh whose every face that carries heat
or gas is K-orthogonal whatever the state, the conduction takes its two-point form. The
test is made once, at `setup`, on the frames: at every face, for each group of material
axes that share their conductivity law or, where gas moves, their transport laws
(§6.8.5), the face's normal projected on the group's axes (their parts in the mesh's
directions) is zero or lies along the line of the face's two-point flux, to `1e-10`;
adiabatic impermeable boundary faces and the axis's faces, which carry nothing, are not
read. On such a mesh no cell fits a temperature gradient, a face conducts with its two
cells' conductivities along its normal alone, a boundary face with its cell's `n·K·n`,
and the Jacobian's cell rows reach their face neighbours alone (§8.5). Every fixed problem
whose faces are aligned takes this form, whether gas moves or not; elsewhere, and on any
moving mesh, the conduction fits each cell a least-squares gradient and adds the cross
part it reads (§5.1.1, Technical Reference §13.6.4).

`setup` refuses on these meshes what is a line's alone: in-depth radiation, the
equidistribution correction and threshold deactivation (`… is a line's: the mesh has 2
dimensions`), the line's balance rows (`closure = :balance`), and an interface with a
finite contact conductance or a seal (`an interface with a finite contact conductance or a
seal is supported on a line only`; §15.2.3). It refuses `closure` and `slip` where no
closure moves the nodes, on a fixed mesh and under a prescribed mesh velocity, and a
`lateral_shrinkage_law` and `deformation = true` on a fixed mesh.

On a mesh that moves it refuses gas transport and an orientation under the potential
closure, under a prescribed mesh velocity and on hexahedra; a lateral shrinkage law in the
same three cases, and under the column closure where the columns do not run along a
coordinate axis, on a meridian section the axis of revolution, or where a slip wall or a
symmetry plane holds the section against the law's stretch (§7.6.2); a `PoolingFilm`
(§5.3.3); under a prescribed mesh velocity a material that reacts or changes phase, and a
symmetry tag that is not normal to a coordinate axis; under either closure a symmetry tag
or a slip wall `tag => :normal` whose faces share no normal (§5.1.1); and under the column
closure a mesh that declares no columns, a wall that a column crosses obliquely, and a line
of nodes along the columns that is not held at exactly one of its ends (§8.7).

Where gas moves it refuses a face more than 1° off the line of its two-point flux at the
start, on a moving mesh as on a fixed one, an orientation that turns by
more than 50° between the two cells of an interior face (`the orientation turns by more
than 50° between the two cells of the face …: a frame is shared by the two cells of a
face, so two layers whose axes differ cannot meet at one`; §6.8.5), and, whatever the
gas, a `PoolingFilm` on a tag whose faces do not all look along the mesh's last
coordinate direction (§5.3.3). It refuses a property per material axis (`PerAxis`) where
the problem gives no orientation, and a frame that is not a 3 × 3 matrix of finite real
numbers with orthonormal columns at some face, or is undefined there (a ring orientation on
its pith's line; §6.8.5); under an orientation it refuses, whichever form the conduction
takes, a face of a symmetry tag or of the axis whose normal is not a principal direction
of the material's frame there (of the conductivity laws and, where gas moves, of the
transport laws) or across which the conductivities at the start turn the flux off the
normal (§5.1.1). On a meridian section it refuses as well a material whose frame does not
keep the azimuth a principal direction of the axes that share a conductivity law or, where
gas moves, a transport law (§6.8.5), and a condition or a symmetry declaration on the axis.
The areas, volumes, masses, energies and flows of a mesh of two dimensions are those of
its cross-section measure (§6.4.2): per metre of depth on a planar mesh of the default
depth (under a lateral shrinkage law, of the depth in force, §6.4.3), of the whole body of
revolution on a meridian section of the full turn.

A moving mesh is checked cell by cell. A proposed state with a live cell whose map has a
non-positive Jacobian determinant at one of its corners is rejected, and a solve that fails
on such rejections ends with outcome `:invalid_cell`, the cell and corner named (§8.3); on a
quadrilateral the four corners decide the sign over the whole cell, so the test is exact.
On a moving meridian section a proposal with a node whose radius lies below minus its
position tolerance is rejected as well, and the outcome `:invalid_cell` then names the node
and its radius. `box_mesh` and `cell_mesh` refuse a cell that fails the corner test.

A solve also ends before a cell folds. The corner fraction of a cell, the smallest of the
Jacobian determinants at its corners over their mean, is one on a parallelogram and zero
where the map is singular at a corner; where that of a live cell falls to 0.05
(`Pyrolysis.Integration.CORNER_FRACTION_LIMIT`) the solve ends there, at a time located
inside the step, with return code `:Terminated`, outcome `:invalid_cell` and a warning
naming the cell (`solve(): the solve ends at t = …, where cell … is about to fold: the
Jacobian of its map at a corner is … of its mean over the corners (:invalid_cell)`). A
start with a live cell at or below that limit is refused, whichever moves the mesh, either
closure or a prescribed mesh velocity (`cell … starts about to fold: the Jacobian of its map
at a corner is … of its mean over the corners, not more than 0.05`). The stop is no early
warning: in three solves of shrinking wood that fold, on 20 × 10 cells, the fraction fell
from 0.5 to 0.05 within 7 to 34 accepted steps, 0.13 to 1.8 s (Technical Reference §11.8).
Nor does it see a tilt: a sheared parallelogram has a corner fraction of one, so rows that
tilt steeply pass it, and `extras.row_tilt` reports them (§9.3). The thickness stop reads
the shortest line of nodes along the columns the mesh declares, or the smallest extent of
a live cell where it declares none (§8.7), a length of the section on a meridian section.

Meshes of hexahedra run on the same code, gas transport on a fixed
one included, one verification case covering them, the steady conduction of a per-axis
material under a turned frame on distorted hexahedra (V-HC-13), and the test suite their
gas transport's Jacobian; their corner test is necessary but not sufficient, since a
trilinear cell can fold inside with every corner positive. A material's phase changes
(§4.14) run on these meshes as on a line, the Douglas fir section of §5.11.6, whose
moisture dries under the heater while its gas moves, being a test of the suite's full
tier. Regions that hold different components (§7.1.4) are not refused on a mesh of two
dimensions, planar, meridian or polar, either: they run on the same code, without a test
or a verification case on such a mesh.

The verification suite checks these meshes (Technical Reference §18): on planar meshes a
rectangle cooled on two sides, isotropic and with four times the conductivity along `x`
as along `z` under `grain_along(1; radial = 2)` (V-HC-06a/b), a box of columns against
its line (V-HC-07) and a per-axis conductivity under a frame turned by 30° on a distorted
mesh at its steady state (V-MMS-06); on meridian sections a finite cylinder cooled
through its side and its ends, against the product of the slab and cylinder series
(V-HC-08a/b), meridian sections uniform along one axis against the cylindrical and the
planar line after integration (V-HC-10a/b), and a hollow cylinder whose axial
conductivity is four times its radial one, the grain along its axis, at its steady state
(V-HC-12); on polar meshes an annulus at steady harmonic fields, the insulated pith hole
at two radii and two modes, and the annulus against the cylindrical line under joint
refinement (V-HC-09a to f), and growth rings about a pith at their steady states, on an
annulus about its centre at radial-to-tangential conductivity ratios of 4 and 1/4, on a
quarter sector whose pith lies outside it and on an annulus whose pith lies off its
centre (V-HC-11a to e), with a reacting per-axis material on the ring-oriented annulus
against the cylindrical line (V-HC-11f); on hexahedra a per-axis conductivity under a
turned frame on distorted cells at its steady state (V-HC-13). Its gas cases: the steady
Darcy flow of a gas produced uniformly in a rectangle, isotropic and with the permeability
along `x` ten and a thousand times that along `z`, against its series, and with the grain
tilted to put the faces up to 0.75° off their flux line (V-GT-10a to d); the steady Darcy
flow through a cylinder on its meridian section, isotropic and with the axial permeability
ten and a thousand times the radial one, against its Bessel series (V-GT-11a to c); a
species front carried obliquely across a square by a uniform Darcy flow, the mixing the
upwind composition adds converging at order one half (V-GT-12); and boxes and meridian
sections that pyrolyse and move gas under each transport law against their line
(V-GT-13a to e). On meshes that move: manufactured fields on a distorted meridian section,
under a prescribed motion and under the column closure with the columns along `z` and along
`r`, the order in time, and a reacting state that stays uniform (V-MMS-07a to h); a charring
planar box and meridian sections against their moving line, without and under a lateral
shrinkage law (V-CPL-07a to e); the Douglas fir of §5.11.6 as a slab of four columns that
dries, chars, moves gas and shrinks by 40 %, against its line, the wood passing gas alike in
every direction and with its grain along the slab (V-CPL-08, a case of the full tier alone);
and the steady Darcy flow through a slab shrunk with its grain along the rows of its mesh,
against finite elements at twice the mesh, for what the two-point flux leaves out on rows
that tilt and on rows that zigzag (V-GT-14a to f).

The solution of such a solve keeps its fields as snapshots and its series per boundary tag
(§8.12, §9.2), the pore pressure, the porosity and the partial pressures among the fields
of a gas-bearing material (`:P`, `:φ`, `:p`, `:pj`) and each tag's gas exchange in
`sol.gas.boundary`; `probe`, `line_profile`, `boundary_distribution` and `contour` read the
fields at points, along segments, on boundary faces and at level sets (§9.4), on a meridian
section in its `(r, z)` plane, and `write_vtk` writes the snapshots for ParaView, a
meridian section as a flat mesh to revolve there (§11.6). Of a moving mesh it reports the
smallest corner fraction of its cells (`extras.corner_fraction`) and, where the mesh
declares its columns, the thickness of each (`sol.columns`), the tilt of the rows
(`extras.row_tilt`) and how far they alternate from one column to the next
(`extras.row_alternation`); of a gas transport, on a fixed mesh too, the dropped conductance
(`gas.dropped_conductance`). These are read at the output times alone, and the largest
value of a run can lie between two of them (§9.7). Technical Reference §1.2.2, §11.3.5 and
§13 give the model.

### 6.8.5 The orientation of a material

A material whose conductivity, permeability or gas transfer coefficient is given per
material axis (`PerAxis`, §3.3.4) conducts and passes gas on a mesh of two or three
dimensions along its axes, in a frame the problem carries,
`PyrolysisProblem(...; orientation)`. At every position the frame is a 3 × 3 matrix whose
columns are the three material axes in the order of `PerAxis`'s entries (for wood the
grain, the radial and the tangential axis), each written in the mesh's directions
followed by the one the mesh does not resolve:

| Mesh | Its directions | Direction 3 |
|---|---|---|
| planar section (`box_mesh`, `cell_mesh`) | 1 and 2, its two coordinates | the depth |
| meridian section (`coordinates = Cylindrical()`) | 1 = `r`, 2 = `z` | the azimuth about the axis |
| polar cross-section (`annulus_mesh`, `sector_mesh`) | 1 and 2, `x` and `y` of the section | the depth, along the log for a log's cross-section |
| hexahedra | 1, 2 and 3, its three coordinates | its own third coordinate |

The orientation is a 3 × 3 matrix, the same frame everywhere; a function of the reference
position (the `SVector` of the mesh's coordinates) returning one; or one of two
constructors:

- `grain_along(d; radial)`, a uniform frame: the grain along direction `d`, the radial
  axis along direction `radial` and the tangential axis along the remaining one, `d` and
  `radial` two different directions among 1, 2 and 3 (`grain_along(1; radial = 2)` is
  the identity);
- `rings_about(pith; grain = 3)`, growth rings about a pith: the grain along direction
  `grain`, the radial axis pointing away from the line through `pith` along the grain,
  and the tangential axis along the rings. `pith` is a point of that line in the mesh's
  coordinates, two or three of them (on a mesh of two dimensions a third is the
  coordinate along the direction the mesh does not resolve). It is the centre of the
  growth rings, a point of its own: on an annulus it may lie in the hole (§6.8.3), off
  the annulus's centre, or outside the mesh, anywhere but at a face's centre.

On the pith's line itself the ring frame is defined only where the grain lies in the
plane of a mesh of two dimensions, its radial axis being the section's other direction
there: `rings_about((0.0, 0.0); grain = 2)` serves a meridian section from its axis.
Where the pith's line meets the section in a point, as it does under the default
`grain = 3`, or runs through a mesh of hexahedra, a face centred on it is refused
(`face …, tagged :…: the ring orientation is undefined on the pith's line, at …: no
direction points away from it`). `PyrolysisProblem` refuses an orientation on a line,
whose material runs along the axis its mesh declares (`a line takes no orientation: its
material runs along the axis its mesh declares, line_mesh(x; material_axis)`; §3.3.4).

`setup` evaluates the orientation once at every face, at the face's centre on the mesh
you built, and checks the frame there, for every material, a scalar one included: a 3 × 3
matrix of finite real numbers whose columns are orthonormal to `1e-8` in every entry of
`QᵀQ − I` (`Pyrolysis.Problem.FRAME_TOLERANCE`). It uses the frame as given, without
orthonormalising it, and a refusal names the face, its tag and the position (§15.2.3).

Each cell then has a conductivity along each axis, mixed from its components' by the
material's mixing rule (§3.5) axis by axis, and the flux through a face uses the cell's
conductivity tensor there, `K = Σₐ kₐ eₐ eₐᵀ` with `kₐ` the cell's conductivity along
axis `a` and `eₐ` the part of axis `a` in the mesh's directions at that face; the two
cells of a face form their tensors with the frame of that face (Technical Reference
§7.1.3). An axis along the direction the mesh does not resolve conducts nothing across
the section: the grain of a log's cross-section enters none of its fluxes. A boundary
face conducts with its cell's tensor in the frame of the face, `n·K·n` normal to it (the
`surface_conductivity` series, §9.2) and, where the cells fit gradients (§6.8.4), a part
along the face read with the cell's gradient. There, at a face held at a prescribed
temperature (`DirichletThermalBC`) the cells beside it fit their gradients to a
quadratic field, the prescribed temperature at the face's centre and at its nodes among
the data, where those data determine one (a column one cell wide or a box two cells wide
does not, and the fit passes smoothly to the linear one there); the face's flux reads the
derivative of the prescribed temperature along the face in place of the cell's gradient,
so a prescribed temperature given as `AtFace` must accept dual numbers (§5.9).

Where gas moves, each cell's permeability and gas transfer coefficient are mixed along
each axis in the same way, and each of a face's two cells enters the interface law of the
gas transport (§7.5) with each of its coefficients `c` along the face's normal,
`n·C n = Σₐ cₐ (eₐ·n)²` in the frame of that face: its wall transfer coefficients, the
molecular resistance of the dusty-gas law, its Darcy mobility `κₐ/μ` and the conductivity
the gas transport's upwinding reads (§7.7), floored after the sum. A boundary face that
exchanges gas reads its cell's coefficients along its normal in the same frame. The
direction in which such a tensor carries gas, `C n`, is the one `setup` measures against
the line of the face's two-point flux (§6.8.4).

**Which laws are one.** The axes are grouped by conductivity law, the laws compared as
objects: two axes share a law where every component has the same law along both. Equal
numbers are one law (each becomes a `Float64` constant), as are two `(a, b)` linear laws
or two tables with equal entries; a function is one law on two axes only where it is the
same function, and `ConstantProperty(1)` and `ConstantProperty(1.0)`, built by hand, are
two. A material with one law along every axis in every component, a scalar material
included, takes the conduction kernels of an isotropic material, orientation or not, with
one conductivity per cell (a `PerAxis` property still needs an orientation on these
meshes). Any other takes the oriented kernels, so a per-axis material
whose axes compute equal values under distinct function objects, three anonymous
functions of one formula say, takes them too: it conducts as the isotropic kernels do,
to round-off, except that where the cells fit gradients those beside a held face fit
theirs to second order. Where gas moves the axes are grouped by gas transport law in the
same way (`transport_groups`): two axes share one where every condensed component has
the same permeability law and the same transfer coefficient law along both, compared
with `===`, whatever the transport model reads of them; a material with one such law
along every axis gives each cell one set of gas transport coefficients, as an isotropic
one does. To state one law on two axes, pass the same object twice:

```julia
using Pyrolysis
using Pyrolysis.Materials: conductivity_groups

k_across(T) = 0.12 + 1e-4 * (T - 300.0)          # W/(m·K), one law across the grain
wood = SolidComponent(:wood; ρ = 450.0, c = 1500.0,
                      k = PerAxis(T -> 0.30 + 2e-4 * (T - 300.0), k_across, k_across))
material = Material(name = :wood, components = (wood,))
conductivity_groups(ntuple(a -> along_axis(material, a), 3))   # [[1], [2, 3]]
```

The conductivity's groups and, where gas moves, the transport's decide what a face that
takes the mirror datum requires of the frame (§5.1.1), what a meridian section requires,
whether the faces are aligned with the transport (§6.8.4) and, where gas moves, how far
the frame may turn across a face.

**A meridian section** holds a material symmetric about its axis: the azimuth must be a
principal direction of each group of axes that share a conductivity law or, where gas
moves, a transport law, to an absolute `1e-8` at every face. The grain may run along `z`
(`grain_along(2; radial = 1)`, or `rings_about((0.0, 0.0); grain = 2)`, the same axes up
to the sign of the tangential one)
or along `r` (`grain_along(1; radial = 2)`); a frame that turns axes of different laws
between the section and the azimuth is refused (`the material is not symmetric about the
axis at the face … of :…: a meridian section holds a material whose frame has the
azimuth as a principal direction (a body with the grain across its axis is a planar
section)`). The axis faces take the mirror datum, so the radial direction must be
principal there as well (§5.1.1), which the frames above keep.

**A continuous frame.** The frame is read at the faces, one per face for both of its
cells, so the orientation must be continuous across the material: where it jumps, two
layers whose axes differ say, a face on the jump gives both of its cells the frame the
orientation returns at its centre. A layered material whose axes change from one layer
to the next is not supported on meshes of two or three dimensions. Where gas moves,
`setup` compares the frames at the two cell centres of every interior face, group by
group of the axes that share a law, and refuses an orientation that turns by more than
50° between them (`the orientation turns by more than 50° between the two cells of the
face …: a frame is shared by the two cells of a face, so two layers whose axes differ
cannot meet at one`): rings about a pith turn 45° between neighbours on a ring of eight
cells around it, and two layers whose axes differ turn 90°.

**A moving mesh.** An orientation runs on a mesh of two dimensions that the column
closure moves (`use_ale = true`, `closure = :column`, the default of a mesh of
quadrilaterals that declares its columns; §6.8.4), and the material's axes then turn with
the solid. `setup` evaluates and checks the frames on the mesh you built, as for a fixed
mesh, and every evaluation of the residual convects the frame of each face with the mesh:
by the gradient of the mesh map at the face, formed from the face's edge and the line
between its two cells' centres, with the stretch of the direction the section does not
resolve beside it (the radius on a meridian section, the depth under a lateral shrinkage
law). The first axis follows the material line it starts on, so a grain along the rows
keeps to the edges of the rows' faces however they tilt; the second is kept normal to it,
and the third completes the frame. The conduction and the gas transport read the same
frames (Technical Reference §7.1.3).

The edge of a face is the chord of a material line that has curved, so on a face along a
curved grain the first axis is off by an angle that falls with the square of the cells'
width, and the flux through the face by that angle times the ratio of the conductivities
along and across the grain: under a linear temperature field on a square of 64 × 64 cells,
the grain along rows shrunk by up to 0.3 of their height, by at most 0.87 %, 8.9 % and
95 % of the largest flux through such faces at ratios of 10², 10³ and 10⁴.

`setup` refuses an orientation on any other moving mesh, whatever the material: under the
potential closure, named or the default of a mesh that declares no columns (`an orientation
on a moving mesh is supported under the column closure alone (closure = :column, on a mesh
that declares its columns)`), under a prescribed mesh velocity (`an orientation needs a
mesh that moves with the solid: a prescribed mesh velocity moves the mesh through a solid
at rest, whose frame the mesh's motion does not turn`) and on hexahedra (`an orientation on
a moving mesh needs two dimensions: the frame at a face is convected along the face's
edge`). A `PerAxis` property, which needs an orientation on these meshes, therefore runs on
a fixed mesh or under the column closure.

A cross-section of a log, its growth rings centred on its pith at the origin, heated
over half of its outer circle: the annulus of §6.8.3, its insulated hole standing for the
pith. The default `grain = 3` runs the grain along the log, normal to the section, which
then conducts with the radial conductivity across the rings and the tangential one along
them; the rings being centred on the annulus's centre, every face's normal is one of the
material's axes.

```julia
using Pyrolysis

wood = Material(
    name = :wood,
    components = (SolidComponent(:wood; ρ = 450.0, c = 1500.0, ε = 0.9,
                                 k = PerAxis(0.30, 0.15, 0.10)),),  # grain, radial, tangential
)
problem = PyrolysisProblem(
    mesh = annulus_mesh(range(0.005, 0.05; length = 9), 48),  # 8 rings of 48 cells, 1 m deep
    material = wood,
    bc_set = BoundaryConditionSet(
        thermal = (outer = HeatFluxBC(AtFace((x, t) -> x[1] > 0 ? 1e4 : 0.0)),),
    ),                              # half the outer circle heated, the hole insulated
    T_initial = x -> 300.0,
    ξ_initial = [x -> 450.0],
    tspan = (0.0, 120.0),
    orientation = rings_about((0.0, 0.0)),   # the rings about the pith at the origin
)
sol = solve(problem; surface = :outer)
k = length(snapshot_times(sol))
probe(sol, :T, (0.047, 0.002); snapshot = k)    # in the outer ring, under the heated half [K]
probe(sol, :T, (-0.047, 0.002); snapshot = k)   # the same place under the unheated half [K]
```

A solid wooden cylinder of radius 2 cm and height 8 cm, its grain along its axis, heated
by convection through its side and its ends, on the upper half of its meridian section
(the deck of §6.8.2). Direction 1 of a meridian section is `r`, direction 2 is `z` and
direction 3 the azimuth, so `grain_along(2; radial = 1)` puts the grain along the
cylinder's axis, the radial axis along `r` and the tangential axis around the axis. The
axis faces and the mid-plane take the mirror datum, and both pass `setup`'s check of it
(§5.1.1): the normal of the axis faces is the radial axis, that of the mid-plane the
grain. A grain across the cylinder's axis makes no body of revolution; its section runs
as a planar one.

```julia
using Pyrolysis

rod = box_mesh(range(0.0, 0.02; length = 11), range(0.0, 0.04; length = 21);
               coordinates = Cylindrical())      # 10 × 20 cells, the axis at r = 0
wood = Material(
    name = :wood,
    components = (SolidComponent(:wood; ρ = 450.0, c = 1500.0, ε = 0.9,
                                 k = PerAxis(0.30, 0.15, 0.10)),),  # grain, radial, tangential
)
problem = PyrolysisProblem(
    mesh = rod,
    material = wood,
    bc_set = BoundaryConditionSet(
        thermal = (right = ConvectiveBC(h = 20.0, T_inf = 600.0),
                   top = ConvectiveBC(h = 20.0, T_inf = 600.0)),
        symmetry = (:bottom,),      # the mid-plane z = 0
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 450.0],
    tspan = (0.0, 600.0),
    orientation = grain_along(2; radial = 1),  # the grain along z, the cylinder's axis
)
sol = solve(problem)
k = length(snapshot_times(sol))
probe(sol, :T, (0.001, 0.039); snapshot = k)   # on the axis, beside the end [K]
probe(sol, :T, (0.019, 0.001); snapshot = k)   # beside the side, at the mid-plane [K]
```

---

## 6.9 Summary and cross-references

- Build meshes with `uniform_mesh(L, n_cells; ...)`,
  `stretched_mesh(L, n_cells, stretch; stretch_from = :top, ...)` or
  `line_mesh(x; ...)`. Each returns a `Mesh{1}`: a topology and the reference
  node positions, with no component count and no initial state.
- `z = 0` is the back face (node 1, pinned, tagged `:bottom` by default), `z = L` the
  exposed surface (`:top` by default); cells number from the back to the surface. The
  `bottom` and `top` keywords tag the two ends otherwise, and no tag is required.
- Choose `n_cells` by resolving the near-surface front and confirm with a convergence study
  (§6.3; `examples/convergence_douglas_fir.jl`; Technical Reference §18). Stretch toward
  `:top` to concentrate cells at the exposed surface.
- `coordinates` (`Planar()`, `Cylindrical()`, `Spherical()`) and `cross_section` (`A₀`)
  are mesh properties. On a line `A₀` is the face area, the axial length or the solid
  angle (default `1.0`, `1.0`, `4π`); on a mesh of quadrilaterals it is the depth of a
  planar mesh (default `1.0` m) or the wedge angle of a meridian section (default `2π`).
  In planar geometry `A₀` is a gauge that cancels from intensive results; on a moving mesh
  a material's lateral shrinkage law makes the area of a planar line vary as `A₀·law(χ̄)`
  and the depth of a planar mesh of quadrilaterals as `A₀·√law(χ̄)`, while a meridian
  section keeps its wedge angle and its radii follow the law (§7.6.2).
- Inspect a mesh through `mesh.topology` with the functions of `Pyrolysis.Meshes`
  (`n_cells`, `n_nodes`, `n_faces`, `boundary_tags`, `boundary_faces`), its positions through
  `mesh.positions`, and its metrics with `MeshGeometry` and `geometry!`.
- The state interleaves node and cell blocks. A moving line, and a mesh of two or three
  dimensions under a prescribed velocity, add each node's position and velocity; a mesh of
  two or three dimensions that a closure moves adds each node's position and one multiplier
  per cell. Read it through the layout's index functions (Chapter 11).
- `use_ale = false` (default) keeps every node pinned; `use_ale = true` moves the nodes with
  `w = v_s + c`, the correction installed by `setup` for burnout (§7.3.3, Chapter 10).
- Meshes of quadrilaterals and hexahedra (`box_mesh`, `cell_mesh`), the meridian sections
  of axisymmetric bodies (`coordinates = Cylindrical()`, the faces on `r = 0` tagged
  `:axis`) and polar cross-sections (`annulus_mesh`, `sector_mesh`) run through `solve`:
  conduction and reactions, and gas transport, with a mass condition on any tag, where the
  faces at the start carry the gas within 1° of the line between the cell centres. Their
  extensive outputs are for the mesh's cross-section measure (§6.8, §6.8.4).
- With `use_ale = true` such a mesh moves in one of three ways: under the column closure
  (`closure = :column`, the default on a mesh of quadrilaterals that declares its columns),
  every node keeping to the direction of its column; under the potential closure
  (`closure = :potential`, the default on every other), meant for a slab between slip walls
  with one free surface; or with a prescribed velocity, for verification. Gas transport, an
  orientation and a lateral shrinkage law run on a moving mesh of two dimensions under the
  column closure alone (§6.8.4).
- On a moving mesh with gas transport read the rows' tilt, the dropped conductance and the
  rows' alternation beside a pressure or a gas flux: a solve ends where either of the last
  two passes its limit, and neither limit bounds the flux's error (§6.8.4).
- On a fixed mesh whose faces are aligned with the transport the conduction takes its
  two-point form, no cell fitting a gradient (§6.8.4).
- On a fixed mesh of two or three dimensions, and on one of two dimensions that moves under
  the column closure, a material whose conductivity, permeability
  or transfer coefficient is given per axis conducts and passes gas along its axes in the
  frame of the problem's `orientation`, a 3 × 3 matrix, a function of the position,
  `grain_along(d; radial)` or `rings_about(pith; grain)`, evaluated at every face at the
  start and turning with the solid (§6.8.5).

For the finite-volume discretization built on the mesh, see Technical Reference §13; for the
moving mesh and the geometric conservation law, Technical Reference §11; for how the mesh
enters a problem and what `setup` decides, Chapter 7; for the boundary conditions on the
tagged faces, Chapter 5; for deactivation and the correction, Chapter 10.

---

# 7. Building a Problem: Simulation Modes

By this point you can build the three ingredients of a simulation: a mesh (Chapter 6), a
material with components, reactions and properties (Chapters 3–4), and a
`BoundaryConditionSet` (Chapter 5). This chapter shows how to assemble them into a
`PyrolysisProblem` and how the *physics* the solver integrates is selected. Pyrolysis.jl is
a generalized model with optional physics: one problem can be solved on a fixed or a moving
mesh, with either radiation model, with no gas transport, lumped transport or
pressure-driven gas transport, with a fixed or a variable cross section, and with the
temperature or the enthalpy inventory as the energy state. Some of these choices are `solve`
keywords; the others follow from the material and the boundary conditions. `setup`, which
`solve` calls first, reads them all and builds the state and the residual they need. This
chapter explains every choice, its default, and what `setup` decides from it. The physics and
the derivations live in the Technical Reference; here the focus is on configuring a run
correctly.

---

## 7.1 The `PyrolysisProblem` object

A `PyrolysisProblem` couples a mesh, a material, boundary conditions, initial conditions and
the time span. It is the only thing you pass to `solve`.

### 7.1.1 Constructor

The constructor takes keywords only:

```julia
PyrolysisProblem(;
    mesh,                       # a Mesh{1} from uniform_mesh and its siblings, or a Mesh{2} (§6.8)
    material,                   # Material with components and reactions
    bc_set::BoundaryConditionSet,
    T_initial = z -> 300.0,     # initial temperature, z -> T [K]
    ξ_initial = nothing,        # initial concentrations; defaulted when nothing
    regions = nothing,          # Regions in place of ξ_initial (§7.1.4)
    interfaces = nothing,       # Contacts between the regions (§7.1.4)
    orientation = nothing,      # the frame of the material's axes, two or three dimensions (§6.8.5)
    tspan,                      # (t_start, t_end) [s], required
    dt_initial = 1e-4,          # the first step [s]
    output_times = Float64[],   # saved times [s]; generated when empty
)
```

A complete, minimal example (one solid that decomposes into a gas, a constant heat flux on
the exposed surface, an adiabatic and impermeable back):

```julia
using Pyrolysis

# --- Material: one solid that decomposes into a gas ---
virgin = SolidComponent(:virgin; ρ = 1190.0, φ=.3, c = 1500.0, k = 0.20, λ = 1e-6)
gas    = GaseousComponent(:MMA;  M = 0.100, c = 1500.0, k = 0.02,)

decomp = Reaction(:pyrolysis, :virgin => :MMA;
                  A = 8.5e12, E = 188e3, h = 870e3)   # h > 0 = endothermic

pmma = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),
    name = :PMMA,
                components = (virgin, gas),
                reactions  = (decomp,))

# --- Mesh: 1 cm thick, 100 cells ---
mesh = uniform_mesh(0.01, 100)

# --- Boundary conditions ---
bc_set = BoundaryConditionSet(
    thermal = (top    = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),
               bottom = AdiabaticBC()),
    mass    = (top    = AmbientGasBC(GasReservoir(P=0., T=300.)),   # gas escapes to the specified vacuum
               bottom = ImpermeableBC()),
)

# --- Problem ---
problem = PyrolysisProblem(
    mesh      = mesh,
    material  = pmma,
    bc_set    = bc_set,
    T_initial = z -> 300.0,
    tspan     = (0.0, 100.0),
)

sol = solve(problem)
```

The mesh knows nothing about the material: the component count comes from the material
alone, and the validator (§7.9) checks that `ξ_initial` has one closure per component. The
declared coefficient `λ = 1e-6` specifies superficial wall transport through
the illustrative porous solid (§7.5).

`orientation` is the frame of the material's three axes on a mesh of two or three
dimensions, which a material whose conductivity, permeability or transfer coefficient is
given per axis (`PerAxis`, §3.3.4) needs there: a 3 × 3 matrix, a function of the
position returning one, `grain_along(d; radial)` or `rings_about(pith; grain = 3)`
(§6.8.5). A line takes none,
its material running along the axis its mesh declares, and the constructor refuses one
(`a line takes no orientation: its material runs along the axis its mesh declares,
line_mesh(x; material_axis)`). The problem's display names it (`Orientation:
grain_along(2; radial = 1)`).

### 7.1.2 Initial conditions

`T_initial` and `ξ_initial` are functions of the position (a number on a line, an
`SVector` on a mesh of more dimensions). `setup` evaluates them at the
centre `x_i` of every cell of the mesh, at its reference positions: `T0[i] = T_initial(x_i)`
and `ξ0[j, i] = ξ_initial[j](x_i)` (`initial_fields(problem)` returns
both). The initial state then holds the masses `m_{i,j} = ξ0[j, i]·V_i` and the energy state
from `T0[i]`. On a meridian section `x_i` is the centroid `(r, z)` of the cell's section
(§6.8.2) and `V_i` the volume of its ring, so a field that varies with `r` starts with
the inventory of its values at the centroids, which differs from its volume integral at
second order in the cell size.

- `T_initial :: z -> T` returns the initial temperature [K]. Default `z -> 300.0`.
- `ξ_initial` holds one function per component, each returning the initial mass
  concentration `ξ_j` [kg/m³]. You may pass:
  - `nothing` (default): the constructor fills the first component, **if it is a solid**, at
    its reference density `ρ(300 K)`, and sets every other component to zero;
  - a single function, used for every component;
  - an explicit `Vector` of functions, one per component.

```julia
# Explicit, per-component initial concentrations:
problem = PyrolysisProblem(
    mesh = mesh, material = pmma, bc_set = bc_set,
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1190.0,   # virgin at full density
                 z -> 0.0],     # gas starts empty
    tspan = (0.0, 100.0),
)
```

The `Problem` submodule exports profile helpers for non-uniform initial states (§5.10.3):
`step_profile`, `linear_profile`, `gaussian_profile` and `tanh_profile`. A sample preheated
toward the exposed surface (`z = L`):

```julia
using Pyrolysis.Problem: linear_profile

problem = PyrolysisProblem(
    mesh = mesh, material = pmma, bc_set = bc_set,
    T_initial = z -> linear_profile(z; z_min = 0.0, z_max = 0.01,
                                       value_min = 300.0, value_max = 400.0),
    tspan = (0.0, 100.0),
)
```

Under a lateral shrinkage law (§7.6) the initial state also holds each cell's conversion
history, `G_i = 0` and `M_i` the cell's initial solid mass, the denominator of the column
conversion `χ̄`. A lumped gas
transport material's pore gas is initialized through `ξ_initial` as well (§7.5.1). See Technical Reference §12 for the initial and boundary conditions.

### 7.1.3 Time span and output times

- `tspan = (t_start, t_end)` in seconds. The validator requires `t_start < t_end` and
  `t_start ≥ 0`.
- `dt_initial` [s] is the first step the integrator tries (the default of `solve`'s `dt`
  keyword) and, on a moving mesh, the time scale of the tolerances of the node velocities
  or of the closure's multipliers (default `1e-4` s). It must be positive and no larger
  than the time span.
- `output_times` is the vector of times at which the solution is saved. Left empty (the
  default), the constructor generates between 11 and 101 evenly spaced times over `tspan`. To
  control the output explicitly:

```julia
problem = PyrolysisProblem(
    mesh = mesh, material = pmma, bc_set = bc_set,
    tspan = (0.0, 120.0),
    output_times = collect(0.0:10.0:120.0),   # every 10 s
)
```

`solve` saves at these times by default (they are its `saveat`), and always saves the state
it ends on; the `saveat` keyword of `solve` overrides them (Chapter 8). On a mesh of two or
three dimensions they are the times of the solution's series and, by default, of its
snapshots (§8.12).

### 7.1.4 Regions and interfaces

A sample made of parts, a coating on a substrate or a specimen on an insulation board, can be
described by **regions** in place of `ξ_initial`. The deck below lays 10 mm of a charring
sample on 10 mm of a non-porous board, with a node on the interface at `z = 10` mm:

```julia
using Pyrolysis

virgin = SolidComponent(:virgin, ρ = 500.0, ρ_intrinsic = 1500.0, c = 1500.0, k = 0.15,
                        ε = 0.9, λ = 1e-5, κ = 1e-14)
char   = SolidComponent(:char, ρ = 150.0, ρ_intrinsic = 1800.0, c = 1100.0, k = 0.08,
                        ε = 0.95, λ = 1e-5, κ = 1e-12)
gas    = GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03)
board  = SolidComponent(:board, ρ = 800.0, c = 1000.0, k = 0.5, ε = 0.9, λ = 0.0)  # no pores
material = Material(
    name = :sample_on_board,
    components = (virgin, char, gas, board),
    reactions = (Reaction(:pyrolysis, :virgin => (:char, :gas);
                          A = 1e10, E = 1.5e5, h = -3e5, yields = (0.3, 0.7)),),
)

mesh = line_mesh([range(0.0, 0.01; length = 11); range(0.01, 0.02; length = 21)[2:end]])
ξ_gas = background_gas_concentration(material, :gas, (500.0, 0.0, 0.0, 0.0), 300.0)

problem = PyrolysisProblem(
    mesh = mesh,
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (top = RadiativeFluxBC(3e4) + RadiativeBC(T_inf = 300.0) +
                         ConvectiveBC(h = 10.0, T_inf = 300.0),),
        mass = (top = AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0,
                                                mole_fractions = (gas = 1.0,))),),
    ),
    regions = (
        sample = Region(cells = z -> z > 0.01, ξ_initial = (virgin = 500.0, gas = ξ_gas),
                        components = (:virgin, :char, :gas)),
        board = Region(cells = z -> z < 0.01, ξ_initial = (board = 800.0,),
                       components = (:board,)),
    ),
    interfaces = (glue = Contact(:sample, :board; conductance = 500.0, gas = :sealed),),
    tspan = (0.0, 120.0),
)
sol = solve(problem)
```

`regions` is a named tuple of `Region(; cells, ξ_initial = (;), components = :all)`:

- `cells(x)` says whether the cell whose centre is `x` at the reference positions belongs to
  the region (`x` a number on a line, an `SVector` on a mesh of more dimensions). Every cell
  lies in exactly one region; a cell in none or in two is refused when the problem is built.
- `ξ_initial` gives the region's initial concentrations [kg/m³] by component name, each a
  number or a function of the position; a component the region does not name starts at zero
  there.
- `components` names the components the region's cells hold, `:all` or a tuple of names.

A problem with regions takes its initial concentrations from them and refuses a `ξ_initial`
of its own; `problem.ξ_initial` holds the per-component functions composed from the regions.

**Interfaces.** `interfaces` is a named tuple of `Contact(a, b; conductance = Inf, gas =
:open)`, keyed by the interface's name: the interior faces between a cell of region `a` and a
cell of region `b`. Heat crosses them through the contact conductance `h` [W/(m²·K)] in
series with the two half cells, the face conducting `(T_o − T_n)/(d_o/k_o + d_n/k_n + 1/h)`
from the owner cell `o` to its neighbour `n` (`d` the centre-to-face distances); the default
`Inf` is perfect contact. Gas crosses them with `gas = :open` and not with `gas = :sealed`.
The problem's mesh is the mesh you gave with the interface's interior faces tagged with its
name: `interior_faces(problem.mesh.topology, :glue)` is `[11]` above (§6.5.1). Faces between
two regions that no interface names are in perfect contact and open, as is every other
interior face. The constructor refuses `interfaces` without `regions`, an interface named as a
boundary tag of the mesh or `:interior`, one naming a region the problem lacks, two
interfaces between the same two regions, and two regions that share no face.

A finite contact conductance and a seal are supported on a line only. They are refused with
`deactivation = true` and under a `PrescribedCorrection`; under any other correction the
interface's nodes move with the solid, so that no inventory crosses it relative to the mesh,
and an explicit `lagrangian` list must include them (§7.3.3).

**Components a region holds.** A component a region does not hold has no mass in its cells at
any time: its mass there reads as exactly zero, its rows are identity rows, and its entries
leave the Jacobian, so the board above carries no coupled rows for the sample's virgin solid,
char or gas, and the sample none for the board. The held components must be closed under the
material's changes, which the constructor checks:

- a region gives initial concentrations only of components it holds;
- a region that holds a reaction's reactant holds its products;
- a region holds the liquid and the vapour of a phase change together, or neither;
- a region holds every gas of the material or none.

A reaction whose reactant a cell does not hold, and a phase change whose liquid it does not
hold, contribute nothing there.

A region that holds no gas is closed to gas. Its cells have no pore state, so the initial
pore-volume check, the domain test, the pressure-error norm and the transport-support check
skip them, and a board with no pores, like the one above, is a supported substrate. No gas
crosses a face beside one of its cells, and a boundary face of one of its cells takes its
thermal condition alone, whatever its mass condition. A region that holds gas and one that
holds none meet only across a sealed interface: without one the constructor refuses the
regions, naming the `Contact(…; gas = :sealed)` to declare. A seal being supported on a
line only (`an interface with a finite contact conductance or a seal is supported on a
line only`, from `setup`), on a mesh of two or three dimensions a region that holds gas
cannot meet one that holds none.

Regions that hold different components are refused with `deactivation = true`, under a
`PrescribedCorrection` and with external mass sources (`sources`, §8.11); under any other
correction the nodes between cells that hold different components move with the solid.
`integrate` refuses an initial state `u0` with mass of a component in a cell that does not
hold it.

**Rebuilding a problem.** A problem rebuilt from the fields of another, as a parameter sweep's
`modify` does (Chapter 12), passes `regions = problem.regions` and `interfaces =
problem.interfaces` in place of `ξ_initial`, and `orientation = problem.orientation`:

```julia
rebuilt = PyrolysisProblem(
    mesh = problem.mesh, material = problem.material, bc_set = problem.bc_set,
    T_initial = problem.T_initial,
    regions = problem.regions, interfaces = problem.interfaces,
    orientation = problem.orientation,
    tspan = problem.tspan, dt_initial = problem.dt_initial,
    output_times = problem.output_times,
)
```

`problem.mesh` carries the interface tags. `setup` refuses a mesh whose interior faces carry
the name of an interface the problem does not hold, so a problem rebuilt with `ξ_initial =
problem.ξ_initial` and without its interfaces is refused before it runs.

---

## 7.2 What `setup` decides

`solve(problem; kwargs...)` validates the problem, calls `setup(problem; ...)` to build the
problem the integrator runs (a `PreparedProblem`), and integrates it (Chapter 8). `setup` reads
every modelling choice once and builds the state layout and the residual's kernels to match;
nothing is dispatched on during the integration. The choices:

| Choice | Selected by | Values | Default |
|---|---|---|---|
| Mesh motion | `use_ale` keyword | fixed (`false`), moving (`true`) | fixed |
| Radiation | `radiation_model` keyword | `SURFACE_ABSORPTION`, `RADIATIVE_TRANSFER` | `SURFACE_ABSORPTION` |
| Gas transport | material model and complete mass conditions | `LumpedTransfer` or `DustyGas`; EOS for every gas-bearing material, including sealed gas; on a mesh of two or three dimensions gas moves on a fixed mesh, and on a moving mesh of two dimensions under the column closure (§6.8.4) | from the problem |
| Cross section | the material's `lateral_shrinkage_law` | fixed, variable | fixed |
| Energy state | `energy_state` keyword | `:temperature`, `:enthalpy` | `:temperature` |
| Deactivation | `deactivation` keyword | off, on | off |
| Mesh correction | `correction` keyword, or installed | none, equidistribution | from the problem |
| Material axis | the line's `material_axis` | the material along that axis, where a property is given per axis (`PerAxis`, §3.3.4) | none declared |
| Mesh closure (a moving mesh of two or three dimensions) | `closure` and `slip` keywords | `:column`, every node keeping to the direction of its column; `:potential`, every node free in the directions no wall holds; both with one multiplier per cell, and with slip walls (§8.7) | `:column` on a mesh of quadrilaterals that declares its columns, `:potential` on every other |
| Orientation (two or three dimensions; on a moving mesh two, under the column closure) | the problem's `orientation` | the frame of the material's axes at every face, on a moving mesh convected with the solid; conduction along the axes where the material's conductivity laws differ between them, gas transport along them where its permeability or transfer coefficient laws do, isotropic otherwise (§6.8.5) | none: isotropic conduction and gas transport |
| Conduction form (two or three dimensions, fixed mesh) | the mesh, the orientation and the material | two-point where every face that carries heat or gas is aligned with the transport; a gradient fit per cell otherwise (§6.8.4) | from the problem |

Three choices are made at solve time (mesh motion, radiation, energy state), with the closure
of a mesh of two or three dimensions (§6.8), five follow from
the problem (gas transport, cross section, material axis, orientation, the conduction's form), and deactivation and the correction combine
both: you turn deactivation on, and `setup` installs the correction where the mesh moves and a
layer can burn out (§7.3.3). The coordinate system and the cross-section measure are the
mesh's (§6.4). A combination the implementation does not support is refused with an
`ArgumentError` before anything is integrated (§15.2.3). §7.8 shows how the choices shape the
state and the residual, and how to inspect what `setup` built.

---

## 7.3 Mesh motion: fixed or moving (`use_ale`)

### 7.3.1 What it controls

- **Fixed** (`use_ale = false`, default): every node is pinned. The node positions are not
  part of the state, the geometry is constant, and a cell carries its component masses and
  its energy state. A reaction whose condensed products hold a different volume from its
  reactant then changes the porosity, not the thickness, and `setup` says so once a
  session.
- **Moving** (`use_ale = true`): the node positions are part of the state, and on a line the
  node velocities with them. The back node is pinned; every other node moves with
  `w = v_s + c`, the solid velocity that the
  cells' reaction strain rates `θ` give through one volume-balance row per cell, plus the
  correction `c` (zero unless one is installed, §7.3.3). On a mesh of two or three
  dimensions the pinned faces stay at rest (under a lateral shrinkage law they follow it
  across the columns, §7.6.2) and the closure of §8.7 gives the velocities from
  one multiplier per cell, which the state holds in their place; a prescribed mesh velocity
  keeps the velocities in the state. This lets the domain shrink as the
  solid is consumed (charring, ablation) or expand (swelling, intumescence) without a
  moving-boundary equation. Every component, pore gas included, rides the mesh; on a line,
  and on a mesh of two dimensions under the column closure, the gas moves relative to it
  through its transport flux, and no other moving mesh carries gas transport (§6.8.4). Each
  solid's and liquid's bulk density must be a constant, and the initial concentrations
  should fill every cell, `Σ ξ_j/ρ_j = 1` over the solids and liquids (§3.2.2): the mesh
  integrates the volume change from the initial volumes.

```julia
# Fixed mesh (default)
sol = solve(problem)

# Moving mesh that tracks recession and expansion
sol = solve(problem; use_ale = true)
```

### 7.3.2 When to use a moving mesh

Use a moving mesh whenever the through-thickness extent of the material changes
appreciably: charring wood, ablating or gasifying polymers, intumescent coatings, any case in
which surface recession matters for the surface temperature and the mass-loss rate, and every
solve that burns cells out at the surface. For a TGA-like or thin-film case whose geometry
change does not matter, the fixed mesh is cheaper: it has no node unknowns (§7.8).

On a moving mesh the cell volumes follow from the node positions at every evaluation, so the
geometric conservation law holds by construction; the solve ends with outcome
`:min_thickness` when the thickness falls below `min_thickness` (default `1e-6` m). See
Chapter 6 for the node positions in the solution (§6.7) and for meshes stretched toward the
surface (§6.2.2), which pair well with it, and Technical Reference §11 for the moving-mesh
formulation.

### 7.3.3 Deactivation and the correction

`deactivation = true` deactivates, during the solve, every cell whose reactive inventory,
the mass of each reaction's condensed reactant, falls below `threshold` (default `1e-2`;
at a reaction order other than one a tenth of the limiter's `conversion_threshold`,
`1e-4` by default) of its reference, in an event located inside the step; its inventories
go to the live cell beneath it, and the last live cell goes on its condensed mass. On a
moving mesh a cell can go from under live cells, which move down a slot, while the gap it
leaves is thin; on a fixed mesh from the exposed side only. Chapter 10 describes the
burnout path, its parameters and the envelope in which it is verified.

On a moving mesh with deactivation on, `setup` installs the **equidistribution correction**
(`EquidistributionCorrection()`, its layer time estimated at each layer's first activation
and again near its end, `ActivationTime()`) when some layer can vanish: its components, converted completely, leave
less condensed mass than `threshold` of what it started with (`Pyrolysis.Closures.residues`
gives the fraction each component leaves). The correction moves the mesh relative to the
solid, thinning a vanishing layer's cells together so that the layer leaves in one or two
events;
the near-threshold band then defaults to `0.1`. Otherwise (a fixed mesh, deactivation off,
or a charring layer whose residue stays above the threshold) the solve has no correction
and a moving mesh moves with the solid. A reaction of order other than one gets no
correction and refuses one (§4.16).

| Keyword | Effect |
|---|---|
| `correction = NoCorrection()` | Keeps the mesh with the solid whatever `setup` would install. |
| `correction = EquidistributionCorrection(; ...)` | Configures the correction (Chapter 10); needs `use_ale = true`; refused at a reaction order other than one. |
| `correction = PrescribedCorrection(w)` | Prescribes the mesh velocity `w(x, t)` over a solid at rest, for verification (§8.7); needs `use_ale = true`, a non-reacting material and no deactivation, and is refused with regions that hold different components and with an interface of finite contact conductance or a seal (§7.1.4). |
| `lagrangian = [nodes...]` | Nodes that always move with the solid. Under the equidistribution correction every interior node between cells that start with different condensed components must be among them, and under any correction so must the nodes of an interface with a finite contact conductance or a seal and the nodes between regions that hold different components (§7.1.4); by default they are exactly those nodes. |
| `band` | The near-threshold band of a moving mesh, in `[threshold, 1)`. |

---

## 7.4 Radiation model (`radiation_model`)

![Two matching slabs: surface absorption deposits the absorbed flux at the face; radiative transfer carries downward and upward fluxes at every face, a dashed beam into the depth, and a mirror at the back; a chart of the two fluxes against depth.](assets/figures/07_radiation.svg)

**Figure 7. Where radiation is absorbed (schematic).** Under `SURFACE_ABSORPTION` the absorbed flux `a·q_inc` enters the surface energy balance and no cell absorbs radiation. Under `RADIATIVE_TRANSFER` each face carries the hemispherical fluxes `I⁻` (toward the back) and `I⁺` (toward the exposed face); the exposed face transmits the fraction `ε` of the cell beside it in both directions, a collimated or cone heater travels as beams, every cell absorbs and emits, and a back without a radiative condition reflects everything. The chart gives `I⁻` and `I⁺` of the worked slab of Technical Reference §8.8 at its consistent start, over the absorbed heater flux `εq`: they meet at the mirror.

Where radiation is absorbed, and whether the solid emits from its depth, is selected by the
`radiation_model` keyword, which takes a `RadiationModel` value:

| Value | Meaning | Unknowns added |
|---|---|---|
| `SURFACE_ABSORPTION` (default) | The incident flux of a `RadiativeFluxBC` is absorbed at the exposed surface, through the surface energy balance, and a `RadiativeBC` exchanges radiation there (opaque material). Component `α` values are not read. | none |
| `RADIATIVE_TRANSFER` | Radiation travels through the solid as two hemispherical fluxes, every cell absorbing and emitting at `α_eff = Σ_j ξ_j α_j` from the components' mass absorption coefficients `α` [m²/kg] and at its temperature; a collimated or cone heater travels as beams. | two fluxes per face plus one per beam direction, algebraic |

```julia
# Opaque material: absorb the cone flux at the surface
sol = solve(problem; radiation_model = SURFACE_ABSORPTION)

# Semi-transparent material: radiative transfer through the solid (needs α on the
# components, no ε on a RadiativeBC, no absorptivity on a diffuse RadiativeFluxBC)
sol = solve(problem; radiation_model = RADIATIVE_TRANSFER)
```

### 7.4.1 How radiation enters the energy equation

The *incident* radiative flux comes from a `RadiativeFluxBC` in a thermal condition (a cone
heater on the `:top` tag, for instance), the surroundings' radiation from a `RadiativeBC`.
The `radiation_model` keyword decides where they act:

- With `SURFACE_ABSORPTION`, the absorbed flux `a·q_inc` enters the surface energy balance at
  the exposed face, raising `T_s`; `a` is the condition's own `absorptivity` when it gives
  one, otherwise the exposed cell's effective absorptivity (Kirchhoff's law, the emissivity,
  unless a component sets its own `absorptivity`). A `RadiativeBC` exchanges
  `ε·σ·(F·T_∞⁴ − T_s⁴)` at the face. Nothing is absorbed or emitted in depth.
- With `RADIATIVE_TRANSFER`, the radiation enters the line at one end, the column's entry:
  the end whose condition carries beams, otherwise the one end whose condition radiates, and
  with both ends radiating diffusely the line's last face (§5.6). That exposed face is a gray
  interface that transmits the exposed cell's `ε_eff` in both directions: the diffuse
  radiation arriving (each diffuse
  `RadiativeFluxBC`'s flux and each `RadiativeBC`'s `F·σ·T_∞⁴`) crosses it inward at
  `ε_eff`, a collimated or cone heater enters as beams carrying `a·q_inc`, and the solid's
  upward flux crosses it outward at `ε_eff`. Inside, each cell absorbs what reaches it and
  emits `σT⁴` at its absorption coefficient, the rows integrating the transfer across every
  cell exactly. The other end is the back: with no radiative condition a mirror, with a
  `RadiativeBC` an open gray face. The radiative conditions contribute nothing to the surface balance, which
  keeps convection, prescribed fluxes and conduction. The fluxes are algebraic rows of the
  state, so the Jacobian stays banded.

Under every model a `ConvectiveBC` acts at the boundary, and a time-varying incident flux
is evaluated at the time of every residual evaluation, so a ramped or stepped cone flux is
tracked exactly.

### 7.4.2 Restrictions and choosing a model

- `RADIATIVE_TRANSFER` needs a planar line and a `RadiativeBC` or `RadiativeFluxBC` on an
  end of the line; it refuses a `RadiativeBC` with its own `ε`, a diffuse `RadiativeFluxBC`
  with its own `absorptivity` or on a material where a component sets one, beams on both
  ends, and with `deactivation = true` an entry at the line's first face (§5.6).
- `RADIATIVE_TRANSFER` with `α = 0` on every component absorbs nothing in depth: what crosses
  the exposed face reaches the back, where a mirror returns it and an open back lets it go.
  No warning is given; check `sol.extras.radiation_absorbed`, `radiation_emitted` and
  `radiation_back`.
- `SURFACE_ABSORPTION` ignores the components' `α`, without a warning.

Choose the model by the optical thickness `τ = α_eff·L`: `SURFACE_ABSORPTION` for opaque
chars (`τ ≫ 1`), `RADIATIVE_TRANSFER` for semi-transparent polymers and foams, with a mesh
that resolves the emission (`α_eff·Δz ≤ 0.5`, §6.3). See Technical Reference §8 for the
models.

---

## 7.5 Gas transport and pore-state control

`Material(...;gas_transport=LumpedTransfer())` uses the default superficial
partial-pressure law plus Darcy transport. Participating condensed components
require an explicit `λ` [m²/s]; `κ` [m²] defaults to zero. Gas components have
no matrix coefficients.

```julia
matrix = SolidComponent(:matrix;ρ=500.,ρ_intrinsic=1500.,c=1500.,k=.2,
                        λ=1e-5,κ=1e-14)
air = GaseousComponent(:air;M=.02897,c=1006.,k=.026)
material = Material(name=:PorousSlab,components=(matrix,air))
ξ_air = background_gas_concentration(material,:air,(500.,0.),300.)
reservoir = GasReservoir(P=101325.,T=300.,mole_fractions=(air=1.,))
problem = PyrolysisProblem(mesh=uniform_mesh(.01,10),material=material,
    bc_set=BoundaryConditionSet(thermal=(top=HeatFluxBC(1000.),bottom=AdiabaticBC()),
        mass=(top=AmbientGasBC(reservoir),bottom=ImpermeableBC())),
    T_initial=z->300.,ξ_initial=[z->500.,z->ξ_air],tspan=(0.,.1))
sol = solve(problem;pressure_tolerance=.1,reltol=1e-7)
pressure = sol.gas.pressure
exchange = get_boundary_exchange(sol,:top)
```

### 7.5.1 Dusty-gas transport

```julia
dusty = DustyGas(tortuosity=2.,D_ref=2e-5,T_ref=300.,P_ref=101325.,
                 pore_diameter=1e-6)
material = Material(name=:DustySlab,components=(matrix,air),gas_transport=dusty)
```

The common molecular-diffusion reference data and tortuosity are explicit.
An explicit pore diameter may be a temperature law. If omitted, the diameter
comes from effective permeability, `sqrt(32τκ_eff/φ)`. A path crossing zero
permeability needs an explicit diameter or a positive, zero-preserving
`capillary_regularization` whose sensitivity is checked for that problem.
Per-component pore-diameter averaging is not used.

### 7.5.2 Domain, endpoints and tolerances

Pore pressure, intrinsic density and fractions are computed for all gas-bearing
materials, including sealed ones, in every cell that holds gas (a region that
holds no gas has no pore state, §7.1.4). Physical initial and accepted pore
volumes must remain above the trial floor with a resolved error margin. The default
`pressure_tolerance=1.0` Pa is an absolute local error budget shared among gas
species. Proposed-state control includes changing temperature, condensed masses
and geometry; it is not a bound on accumulated global error. Tighten it along
with mesh/time tolerances when qualifying pressure-sensitive predictions.

Matrix transport weights use the bulk occupancy `ξ/ρ_bulk` of the transport
matrix (every solid, plus each liquid that declares `λ` or `κ`); skeletal volume
is a separate sum over every condensed component. Retained cells that lose their matrix need a declared
endpoint, for example `LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-5,κ=0.,
max_skeletal_occupancy=1e-3))`. The finite coefficients and supported occupancy
are physical data. A matrix that converts continuously still holds skeleton
where its occupancy reaches `blend[2]`, and `max_skeletal_occupancy` must cover
it: the default, zero, describes an empty channel such a cell never reaches.
Without an endpoint the solve ends where a cell's matrix occupancy reaches
`blend[2]`, with return code `:Terminated` and outcome `:matrix_exhausted`; with
one, where a cell holds more skeleton than the endpoint supports
(`:unsupported_endpoint_occupancy`, §10.7).

An endpoint describes a cell that stays: one whose volume something still holds
up, such as a condensed phase outside the matrix, or an interior channel. The
surface cell of a material that leaves no residue does not stay; it recedes,
which is deactivation (§10). Kept as an emptied cell under an endpoint, it
would hold a layer of stagnant gas between the heated face and the solid.
A nominal porosity for a dense melt must be tested jointly with mesh and
pressure tolerance; it cannot be inferred from the numerical floor.

The single conservative face flux matches total species flow through the two
half paths. Wall-only and Darcy-only layers may therefore conduct in series.
On a mesh of two or three dimensions every face takes the same law along its
normal, each half with its cell's coefficients along the normal and its distance to the
face along it, the coefficients of a per-axis material in the frame of the face. A moving
mesh of two dimensions carries gas under the column closure alone, and a moving mesh of
hexahedra carries none (§6.8.4).

---

## 7.6 Variable cross section (automatic)

![Initial, axially shrunken, laterally shrunken and swollen one-dimensional samples, showing volume as area times thickness and two MLR normalizations.](assets/figures/11_shrinkage.svg)

**Figure 11. Axial versus lateral volume change (schematic).** A planar cell has $V=A\Delta z$ and total strain rate $\theta=\theta_L+\theta_A$. The axial balance uses $\theta-\theta_A$, so lateral volume change is counted once. The drawn height stands for cross-sectional area, not a resolved lateral mesh. For the same total outward mass rate, `mass_loss_rate` divides by the current exposed area and `extras.MLR_gauge` by its initial area. Shrinking area makes the former larger than the latter.

The cross section also follows from the material. If the material's
`lateral_shrinkage_law` is `nothing` (the default), the cross-section measure is fixed at
the mesh's `A₀`. If you supply a law, a function of the body's conversion `χ̄`, the area
varies as `A(t) = A₀ · law(χ̄)` (§6.4.3): the cross-section measure of a planar line, and
on a section of quadrilaterals the state's unknown `A`, from which the section's lateral
stretch `√(A/A₀)` follows (§7.6.2).

### 7.6.1 Defining a shrinkage or swelling law

```julia
# Linear lateral shrinkage: the area shrinks to 80% as pyrolysis completes
shrink_law = χ̄ -> 1.0 - 0.2 * χ̄

# Linear lateral swelling (intumescence): the area grows by 50%
swell_law  = χ̄ -> 1.0 + 0.5 * χ̄

pmma_shrinking = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),
    name = :PMMA,
                          components = (virgin, gas),
                          reactions  = (decomp,),
                          lateral_shrinkage_law = shrink_law)
```

The conversion is `χ̄ = Σ_i G_i / Σ_i M_i` over the body, `G_i` the cumulative dry pyrolysis
gas cell `i` has produced and `M_i` its initial solid mass; only "dry" gases contribute: the
gases the solids give off through the reaction graph. Starting from the solids, every reaction
with a reactant already reached adds its products, and the gases reached are dry. Water that
the wood releases on decomposition counts, whatever its name; the vapour of evaporating
moisture (a liquid) does not, and neither does a background gas that no reaction makes
(`Pyrolysis.Materials.dry_gas_flags(material)` lists them). A gas that both a solid and a
non-solid lineage produce is refused when the law is set up; model it as two species. The
law must be smooth (its derivative is taken by automatic differentiation, so a
piecewise law with a kink gives an ill-defined lateral rate), positive and finite on
`[−0.001, 1.001]`, and equal to one at `χ̄ = 0`; `setup` checks the last two and refuses a law
that fails them. Without a law, no cross-section unknowns enter the state.

### 7.6.2 Interaction with the moving mesh

A variable cross section requires `use_ale = true`: `setup` refuses a lateral shrinkage law
on a fixed mesh with an `ArgumentError` naming the fix. The mesh is a planar line, or a mesh
of quadrilaterals under the column closure. With the law, `setup` adds to the state each
cell's conversion-history pair `(G_i, M_i)`, carried with the solid, and two algebraic rows
for the body: the area `A = A₀·law(χ̄)` and its lateral strain rate `θ_A = d ln law(χ̄)/dt`.
On a line each cell's volume balance uses the axial strain `θ_i − θ_A`, so
the lateral and the axial channels share the volume change without counting it twice.

```julia
problem = PyrolysisProblem(mesh = mesh, material = pmma_shrinking, bc_set = bc_set,
                           tspan = (0.0, 100.0))

sol = solve(problem; use_ale = true)

sol.extras.cross_section_area_history     # on a line, A(t) at the saved times [m²]
sol.extras.MLR_gauge                      # mass-loss rate per unit initial area
```

On a mesh of quadrilaterals the call is the same: a mesh that declares its columns moves
under the column closure by default (§8.7). The two rows are the line's, their sums over
every cell of the mesh, and `A/A₀ = λ²` is the ratio of the area across the columns, `λ`
the uniform stretch of each of its two directions. Along the axis the columns do not run
along, every node moves at `(x − x₀) θ_A/2`, so its distance from `x₀` is `λ` times that of
the start. A pinned node is held along its column alone: the pinned base of a sample narrows
with the rest of it. The cells' balances leave the rest of each cell's volume change to the
motion along the columns, so its volume changes at its own strain rate, as on a line.

- On a planar section the other direction is the depth, a state of the solve: it is
  `A₀ λ`, and every area, volume and flow is that of the depth in force. The section shrinks
  towards the symmetry plane or the slip wall on one of its sides (`symmetry = (:left,)` in
  the `BoundaryConditionSet`, or `slip = (:left => 1,)`; one wall is enough), and towards the
  middle of its width at the start where it has neither.
- On a meridian section the columns run along the axis of revolution, the radii carry both
  directions and the wedge angle stays. The section shrinks towards the axis whether or not
  the mesh reaches it, so the inner and the outer radius of a tube are both `λ` times those of
  the start: a tube of radii 4 and 14 mm whose `λ` has fallen to 0.8845 has the radii 3.538
  and 12.383 mm.

```julia
# a planar section: the depth, and the law's ratio A/A₀ from it
depth = sol.extras.cross_section_area_history       # A₀ λ at the saved times [m]
ratio = (depth ./ mesh.topology.cross_section) .^ 2

# a meridian section: λ from the radius of its outer side, 14 mm at the start
radius = sol.boundary_position[:right].mean         # [m]
ratio = (radius ./ 0.014) .^ 2
```

On a meridian section `cross_section_area_history` is the wedge angle, constant, and no
series reports the law's ratio: the radius of a side gives it, as here, or the node positions
of a snapshot, `snapshot(sol, k).x`.

No other mesh or motion takes the law. `setup` refuses it by name on hexahedra, under
`closure = :potential` and under a prescribed mesh velocity; on columns given node by node,
as those of a `sector_mesh` or of a box whose `transform` turns them off the axes, and on a
mesh that declares none, such as an `annulus_mesh`; and on a meridian section whose columns
run along the radius. Every slip wall and symmetry plane must be normal to a coordinate axis,
and one across the lateral axis must lie in one plane of it. Two such planes at different
places, between which the section cannot shrink, are refused, and on a meridian section so is
one across the radius anywhere but on the axis (§15.2.3).

A slip wall says how the mesh moves and nothing about heat. Where it stands on a plane of
symmetry of the problem, declare the plane as well, `symmetry = (:left,)` beside
`slip = (:left => 1,)`, so that the conduction gradients beside it take the mirror datum.
Without the declaration the cells on the wall fit their gradients from one side, and once the
rows tilt the half body differs from the whole one by a discretization error that falls with
the width of the columns. For one half of a slab 20 mm wide and 10 mm thick, of 20 rows, under
a law and a flux that varies by 30 % to either side of 50 kW/m² across the half, the
temperatures over 60 s depart from the whole slab's by up to 0.98 K with 2 columns in the
half and 0.044 K with 4, and by up to 1.5e-5 K with 2 columns and the plane declared, at
`reltol = 1e-6`.

See Technical Reference §10 for volume change, swelling and the lateral shrinkage law, and
§11 for how `θ_A` enters the mesh motion.

---

## 7.7 The energy equation and the energy state

The energy equation is the same in every mode; the choices above change how its terms are
evaluated, not which terms appear:

```
ρc_p ∂T/∂t = −∇·q − Σ_g J_g·∇h_g + Q_rad + Q_rxn
```

Here `ρc_p = Σ_j ξ_j c_p,j` sums every component, pore gas included; `q = −k∇T` is the
conducted flux; `J_g` are the gas mass fluxes relative to the mesh and `h_g` the gas sensible
enthalpies, so the second term is the sensible heat the moving gas exchanges with the matrix
it crosses (`−Σ_g c_p,g J_g·∇T`); `Q_rad` is the radiation a cell absorbs less what it
emits (`RADIATIVE_TRANSFER` only); and `Q_rxn = −Σ_r h_r r_r` is the reaction heat (`h_r > 0` endothermic).

The solver assembles it in flux form. Every face carries the conducted heat and the sensible
enthalpy `Σ_j J_j h_j(T_f)` of the gas crossing it at the face temperature; every cell's row
subtracts the enthalpy `Σ_j h_j(T_i)·Ṁ_{i,j}` that its net gas inflow brings at the cell's own
temperature, which leaves exactly the exchange term above. Where the gas flux outweighs
conduction across a cell (for constant heat capacities, a cell Péclet number above 2), the
face also adds just enough conduction that gas flow cannot create a hot or cold spot; there
the face is upwind and first-order accurate, elsewhere second order. The solution saves, on
every interior face of a line, the cell Péclet number (`sol.gas.peclet`) and that added
conductivity over the face conductivity (`sol.gas.numerical_diffusion`); a positive value marks a face the
mesh does not resolve, and refining the mesh there restores second order (Technical
Reference §7.4.2). The gas that leaves through a boundary outflow carries surface enthalpy, while inflow carries its specified
incoming enthalpy with the control-surface heat conversion of §5.4. On a moving mesh under a
correction the mass and enthalpy inventories also cross the faces at the relative velocity
`−c`. The gas temperature-advection term corresponds to ThermaKin Eq. 17;
matching a complete model also requires its other closures (Technical Reference §7.8).

**Reaction heats use the local reaction-temperature convention.** The kernel
evaluates `h` at the cell temperature. Before importing a DSC or calibrated
ThermaKin/Gpyro V2 value, check its sign, units, reaction basis and temperature datum
(Technical Reference §6.10). A heat consistent with this convention already
accounts for the products' enthalpies at that temperature. The energy equation therefore has no separate gas-generation enthalpy term. Such
a term, `−Σ_g Δh_g(T, T_ref)(∇·J_g)`, belongs only with heats referenced to the
`T_ref ≈ 298.15 K` ambient datum (formation-enthalpy style); with DSC-style heats it would
subtract the gas products' sensible enthalpy a second time (≈0.7–1.2 MJ per kg of volatiles
at 900 K, comparable to the heat of pyrolysis itself). If your heats are referenced to the
ambient datum, convert them to the reaction temperature before use (Technical Reference §6).

When matching a Gpyro V2 deck, check whether pressure and gas-species
transport are enabled and whether its equilibrium exchange includes gas
heat storage. In the pinned source these controls are `SOLVE_PRESSURE`,
`SOLVE_GAS_YJ`, `THERMAL_EQUILIBRIUM`, `SOLVE_GAS_ENERGY` and `FULL_QSG`;
the V2 user guide's `QSG_MODEL` name is not an accepted input in that
revision. Its driver has no separate gas-temperature solve. Match boundary
exchange and radiation as well as these switches (Technical Reference
§§7.8.2, 8.9.2 and 9.12.2); copying coefficients alone does not establish
the same thermal problem.

### 7.7.1 Boundary energy control surface

Boundary species carry signed donor enthalpy. Outflow uses the surface
caloric enthalpy and inflow the specified reservoir enthalpy. A wall thermal
film is converted to the reservoir control surface as described in §5.4,
so incoming energy is counted exactly once. Thermal-film temperature and its
reservoir stream temperature must agree; radiative surroundings are separate.
The energy-state choice below retains the package's sensible-enthalpy storage
convention. A pressure-work/internal-energy-storage redesign is outside this model.

---

### 7.7.2 The energy state (`energy_state`)

The integrator carries one energy unknown per cell, chosen with the `energy_state` keyword:

| `energy_state` | Unknown | Row | Conservation |
|---|---|---|---|
| `:temperature` (default) | the cell temperature `T_i` [K] | `(Σ_j m_{i,j} c_p,j) dT_i/dt = E_i − Σ_j h_j(T_i) Ṁ_{i,j}` | energy to the integrator's order |
| `:enthalpy` | the sensible-enthalpy inventory `H_i = Σ_j m_{i,j} h_j(T_i)` [J] | `dH_i/dt = E_i + Σ_j ω_{i,j} V_i h_j(T_i)` | the summed inventory, a linear invariant, to round-off |

`E_i` is the cell's energy sources plus the energy its faces bring in, `Ṁ_{i,j}` the face
part of its mass rate and `ω_{i,j}` its reaction mass rates. In the inventory form the
temperature is recovered from `H_i` and the masses by a regularized inversion of the caloric
laws at every evaluation. Both forms run on every path (fixed and moving meshes,
deactivation), and the burnout envelope of Chapter 10 holds for either. On the problem of
§7.1.1 at the default tolerances the two forms' temperatures differ by at most 0.016 K over
the 100 s (measured by solving it in both forms). Any other value is refused with an
`ArgumentError`.

```julia
sol = solve(problem; energy_state = :enthalpy)
```

---

## 7.8 How the choices shape the state and the residual

The choices of §7.2 determine which unknowns the state holds and which kernels the residual
runs. The rows of the state:

| Rows | Present when | Kind |
|---|---|---|
| component masses `m_{i,1} … m_{i,NC}`, per cell | always | differential |
| energy state (`T_i` or `H_i`), per cell | always | differential |
| node position `x_k`, per node | moving mesh | differential |
| node velocity `w_k`, per node | moving line, or a prescribed mesh velocity | algebraic (the volume-balance rows, or the prescribed values) |
| multiplier `φ_i`, per cell, in place of the node velocities | mesh of two or three dimensions moved by the column closure or the potential closure (§8.7) | algebraic (the cells' volume balances) |
| radiative fluxes `I⁻_f`, `I⁺_f`, per face, and one beam per heater direction | `RADIATIVE_TRANSFER` | algebraic (the transfer rows) |
| conversion history `G_i`, `M_i`, per cell | lateral shrinkage law, or `setup`'s `history = true` on a mesh of two or three dimensions | differential |
| deformation gradient `F_i`, `D × D` entries per cell | `setup`'s `deformation = true` on a moving mesh of two or three dimensions | differential |
| cross section `A` and lateral rate `θ_A`, one each | lateral shrinkage law | algebraic |

With `n` cells and `NC` components the state has `n(NC + 1)` rows, plus `2(n + 1)` on a
moving line (on a moving mesh of `D` dimensions `D` coordinates per node, and one multiplier
per cell under either closure or `D` velocities per node under a prescribed mesh velocity),
`(n + 1)(2 + B)` under `RADIATIVE_TRANSFER` with `B` beam directions (zero for a
diffuse heater), `2n + 2` under a lateral shrinkage law (`2n` under `history = true` without
one) and `D² n` with the deformation gradient. Regions that hold different
components (§7.1.4) change no count: the mass row of a component a cell does not hold stays
in the state as an identity row whose mass is zero. The
system is a mass-matrix differential-algebraic system `M du/dt = f(u, t)`, the algebraic rows
having no time derivative, and `setup` makes the algebraic unknowns consistent with their rows
before the solve starts (Chapter 8, Technical Reference §15). Because the masses are the
states, the discretization conserves mass exactly.

The residual runs its kernels in a fixed order, each present only when the problem needs it:
the reactions (when the material has reactions), the gas transport (lumped or dusty-gas transport),
the radiative transfer (`RADIATIVE_TRANSFER`), the conduction, the thermal boundary conditions,
and, under a correction, the relative fluxes of the inventories across the moving faces;
then, on a moving mesh, the volume-balance rows. You do not choose a path through the code;
you make the choices and `setup` builds the residual that implements them. To see what it
built:

```julia
cp = setup(problem; use_ale = true)
cp.def.setup.gas                            # LumpedTransfer(): the declared gas model
map(k -> nameof(typeof(k)), cp.def.kernels) # the kernels, in order
length(cp.u0)                               # 502 for the problem of §7.1.1
```

`setup` takes the keywords of `solve` that shape the problem (`energy_state`, `reltol`,
`abstol`, `threshold`, `pressure_tolerance`, `use_ale`, `radiation_model`, `deactivation`,
`band`, `correction`, `lagrangian`, `closure`, `slip`, `sources`);
`integrate(cp; ...)` then runs it with the integrator's keywords. Chapter 11 covers this custom-loop path, and Technical Reference §13
and §15 the assembly and the integration.

---

## 7.9 Validating a problem

```julia
validate_problem(problem)
```

`solve` runs this first; it returns `true`, or throws an error listing every check
that failed.

Validation checks geometry, reaction indices, boundary tags, initial fields
and the time span. The boundary conditions may name only boundary tags of the
mesh (`the boundary conditions name :left, which the mesh does not have as
boundary tags (mesh tags: :bottom, :top)`); a tag they leave unnamed is
adiabatic and impermeable, and no tag is required. Gas-bearing initial states
must have positive physical pore volume in every cell that holds gas. Setup
strengthens this to a resolved margin using the actual mass, thermal and
geometry tolerances, including sealed gas. Named reservoir fractions must
refer to gases in the material and sum to one; non-vacuum reservoirs require
complete temperature and composition data, checked at the start of the time
span and, for a condition with `AtFace` parameters, at each face of its tag
(§5.9). Incoming prescribed species fluxes require their temperatures.

A material with a property per material axis (`PerAxis`, §3.3.4) is validated
along the axis the problem's line declares, and on a mesh of two or three
dimensions along the first axis of the problem's orientation (the conduction and
the gas transport read all three, §6.8.5); the component constructors have checked
every axis's entries already (§3.3.4). It is refused on a line that declares
none (`component :wood of material wood has a property per material axis, and the
line declares no material axis: line_mesh(x; material_axis = 1, 2 or 3)`), and on a
mesh of more dimensions whose problem gives no orientation (`component :wood of
material wood has a property per material axis, and on a mesh of more than one
dimension the problem gives the material's orientation: PyrolysisProblem(...;
orientation = ...)`). The orientation itself is evaluated and checked by `setup`,
at every face (§6.8.5), which also checks the transport support along each material
axis that lies in the mesh's directions (§3.3.4), that a cell that holds gas starts
inside its transport domain along each material axis (§3.3.4), and the alignment of the
faces with the gas transport (§6.8.4).

The regions and interfaces of a problem (§7.1.4) are checked when the problem
is built, before validation: the constructor refuses a cell in no region (`cell
3 (centre 0.0025) lies in no region`) or in two, a region's initial
concentration of a component it does not hold, held components that are not
closed (`region :sample holds :virgin, the reactant of reaction :pyrolysis, but
not its product :char`; `a region holds every gas or none`; a phase change's
liquid without its vapour), and a region that holds gas meeting one that holds
none across anything but a sealed interface (`the regions :board and :sample
meet, and one holds gas and the other none: declare the interface between them
sealed, Contact(:board, :sample; gas = :sealed)`).

Participating condensed components require explicit lumped `λ`, and
transport support changes must have a valid constitutive path. A matrix
endpoint declares its remaining skeletal-occupancy domain. Step acceptance
and post-event checks enforce pore and endpoint admissibility as the state
evolves.

---

## 7.10 Choosing modes for common scenarios

The table below is a quick recipe lookup. "auto" marks a choice that follows from the
material, not from a `solve` keyword.

| Scenario | `use_ale` | `radiation_model` | gas transport (auto) | cross section (auto) | `deactivation` |
|---|---|---|---|---|---|
| TGA-like thin sample, no recession | `false` | `SURFACE_ABSORPTION` | lumped | fixed | `false` |
| Cone calorimeter, opaque charring solid | `true` | `SURFACE_ABSORPTION` | lumped or dusty-gas transport | fixed or variable | `false` |
| Cone calorimeter, semi-transparent polymer to burnout | `true` | `RADIATIVE_TRANSFER` (set `α`) | lumped | fixed | `true` |
| Intumescent coating (swelling) | `true` | `SURFACE_ABSORPTION` | lumped gas transport (`κ > 0`) | variable (swelling law) | `false` |
| Pressure-driven char, pressure-treated wood | `true` | `SURFACE_ABSORPTION` | lumped gas transport (`κ > 0`) | fixed or variable | `false` |

### 7.10.1 Worked example: TGA-like, minimal mode

A thin sample whose two faces follow a furnace program of 10 K/min, with no incident flux and
diffusion-only gas escape through the top, on a fixed mesh:

```julia
using Pyrolysis

virgin = SolidComponent(:virgin; ρ = 1190.0, φ=.3, c = 1500.0, k = 0.20, λ = 1e-6)
gas    = GaseousComponent(:MMA;  M = 0.100, c = 1500.0, k = 0.02,)
decomp = Reaction(:pyrolysis, :virgin => :MMA; A = 8.5e12, E = 188e3, h = 870e3)
pmma   = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),
    name = :PMMA, components = (virgin, gas), reactions = (decomp,))

mesh = uniform_mesh(1e-4, 10)                  # 0.1 mm, 10 cells

heating = t -> 300.0 + t / 6                          # 10 K/min
bc_set = BoundaryConditionSet(
    thermal = (top = DirichletThermalBC(heating), bottom = DirichletThermalBC(heating)),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)

problem = PyrolysisProblem(mesh = mesh, material = pmma, bc_set = bc_set,
                           tspan = (0.0, 2400.0))

sol = solve(problem)        # fixed mesh, SURFACE_ABSORPTION, lumped, fixed cross section

# Mass-loss fraction against the furnace temperature
loss = 1 .- sol.extras.total_mass ./ sol.extras.total_mass[1]
T_furnace = heating.(sol.t)
```

### 7.10.2 Worked example: cone calorimeter, opaque, recession and Darcy flow

A charring wood under a cone heater, with surface absorption, a moving mesh and
pressure-driven gas escape (the default lumped model with nonzero permeability), its pore
space filled with air at 1 atm:

```julia
using Pyrolysis

virgin = SolidComponent(:virgin; ρ = 500.0, c = 2000.0, k = 0.15, λ=2e-5, κ = 1e-15,
                        ρ_intrinsic = 1500.0)
char   = SolidComponent(:char;   ρ = 150.0, c = 1500.0, k = 0.10, λ=2e-5, κ = 1e-12,
                        ρ_intrinsic = 1950.0)
gas    = GaseousComponent(:volatiles; M = 0.030, c = 1100.0, k = 0.02,)
air    = GaseousComponent(:air; M = 0.02897, c = 1006.0, k = 0.026,)
decomp = Reaction(:pyrolysis, :virgin => (:char, :volatiles);
                  A = 1e10, E = 150e3, h = 300e3, yields = (0.25, 0.75))

wood = Material(name = :CharringWood,
                components = (virgin, char, gas, air),
                reactions  = (decomp,),
                mixing = MaterialMixing(k = MixingSpec(PARALLEL, 0.5),
                                        κ = MixingSpec(WEIGHTED, 0.5)))

# Pore air at 1 atm in the virgin solid
ξ_air = background_gas_concentration(wood, :air, (500.0, 0.0, 0.0, 0.0), 300.0)

mesh = uniform_mesh(0.02, 80)                  # 2 cm, 80 cells

# Top: incident cone flux (absorbed at the surface), re-radiation, convection.
# Mass: diffusive escape and atmospheric pressure (drives the Darcy outflow).
bc_set = BoundaryConditionSet(
    thermal = (top = RadiativeFluxBC(50e3, absorptivity = 0.9) +
                     RadiativeBC(ε = 0.9, T_inf = 300.0) +
                     ConvectiveBC(h = 10.0, T_inf = 300.0),
               bottom = AdiabaticBC()),
    mass    = (top = AmbientGasBC(GasReservoir(P=101325., T=300., mole_fractions=(air=1.,))),
               bottom = ImpermeableBC()),
)

problem = PyrolysisProblem(mesh = mesh, material = wood, bc_set = bc_set,
                           ξ_initial = [z -> 500.0, z -> 0.0, z -> 0.0, z -> ξ_air],
                           tspan = (0.0, 120.0))

sol = solve(problem;
            use_ale         = true,                 # the mesh follows the solid
            radiation_model = SURFACE_ABSORPTION)   # opaque: absorb at the surface
# Lumped gas transport uses the condensed-phase λ and κ; cross section is fixed.
```

To add lateral intumescent swelling, give `wood` a `lateral_shrinkage_law`
(`χ̄ -> 1.0 + 0.5 * χ̄`, say): the cross section becomes variable and the `solve` call stays
the same, since it already moves the mesh. This char keeps a quarter of the virgin mass, more
than the deactivation threshold, so a burnout solve of it would get no correction (§7.3.3).

---

## 7.11 Summary

- A `PyrolysisProblem` bundles the mesh, the material, `bc_set`, the initial conditions and
  `tspan`/`output_times`. The mesh carries no component count; the initial conditions,
  evaluated at the cell centres by `setup`, must give one function per component.
- The active physics is a set of choices that `setup` reads once:
  - *mesh motion* (`use_ale`, default `false`), *radiation* (`radiation_model`, default
    `SURFACE_ABSORPTION`) and the *energy state* (`energy_state`, default `:temperature`) are
    chosen at solve time;
  - *gas transport* (none, lumped or dusty-gas transport) and the *cross section* (fixed or
    variable) follow from the material: its gas components and transfer coefficients, the
    mass conditions, the component permeabilities `κ`, and its `lateral_shrinkage_law`. On
    a mesh of two or three dimensions gas moves on a fixed mesh, or on one of two dimensions
    that moves under the column closure, the one closure that takes a lateral law there; on
    a fixed one the conduction's form follows from the alignment of the faces with the
    transport;
  - on a moving mesh of two or three dimensions the *closure* (`closure`) is by default the
    column closure where a mesh of quadrilaterals declares its columns and the potential
    closure elsewhere;
  - *deactivation* is a keyword, and on a moving mesh `setup` installs the equidistribution
    correction when a layer can burn out.
- The choices fix the rows of the state (masses and energy per cell; on a moving mesh the
  node positions, with the node velocities on a line and under a prescribed mesh velocity
  and one multiplier per cell where a closure moves a mesh of two or three dimensions; the
  radiative face fluxes under `RADIATIVE_TRANSFER`; the conversion history
  and the cross section under a lateral law) and the kernels of the residual.
- There is one energy equation, assembled in flux form with the gas enthalpy carried across
  the faces and DSC-style reaction heats. Outflow carries surface enthalpy; inflow
  carries its specified incoming enthalpy. Thermal-film heat is converted to the
  same reservoir control surface before assembly (§5.4), accounting for incoming
  energy once.
- `validate_problem`, which `solve` always runs, catches structural errors, and `setup`
  refuses unsupported combinations, before integration.

The next chapter, "Running the Solver", covers the rest of the `solve` keyword surface: the
integrator policies and linear solvers, tolerances and step limits, deactivation, callbacks
and the progress bar, output control and the return codes and outcomes.

---

# 8. Running the Solver

Once you have a `PyrolysisProblem` (Chapters 5–7), the single function that
integrates it forward in time is `solve`. Every keyword below is a real
`solve` keyword: an unknown keyword is an ordinary Julia `MethodError`, so a
typo never passes silently. The physics behind the options is derived in the
Technical Reference, and the temporal integration, the differential-algebraic
system and the Jacobian in Technical Reference §15.

---

## 8.1 The `solve` entry point

`solve` takes the problem as a positional argument and everything else as
keywords:

```julia
using Pyrolysis

solution = solve(problem)   # all defaults: Rodas5P, the mesh's linear solver, fixed mesh, surface absorption
```

That call validates the problem (`validate_problem`), builds the problem the
integrator runs (`setup`: the initial inventories at the cell centres, the
kernels, the per-row tolerances and the colored Jacobian), integrates it
(`integrate`) and reconstructs a `PyrolysisSolution` at the saved times (on a
mesh of two or three dimensions an observer of the accepted steps records the
series and the snapshots as the solve reaches their times instead, §8.12). The
two halves are exported, so a script can set a problem up once and integrate
it several times (§8.11). `solve` leaves `problem` unchanged: the mesh is never
modified, every node position the solve moves lives in the state vector, and
the solution holds the geometry at each saved time (`solution.z`,
`solution.cell_centers`; on a mesh of two or three dimensions in its snapshots). The same problem can therefore be solved again, or
shared by the points of a parameter sweep, and always starts from the mesh you
built. The problem is kept as `solution.problem`.

`solve` is a method of the SciML ecosystem's common `solve` function, so
`using Pyrolysis` together with `using OrdinaryDiffEq` names one function and
raises no ambiguity.

The full keyword set, with defaults, is:

| Keyword | Default | What it controls |
|---|---|---|
| `integrator_policy` | `default_policy()` (`Rodas5P` with the mesh's linear solver: `StructuredKLU()` on a line; on two or three dimensions `SplitUMFPACK()` where a closure moves the mesh, `StructuredUMFPACK()` on a fixed mesh and under a prescribed mesh velocity) | Integrator with its restart and flag rules and its linear solver; §8.2, §8.4 |
| `abstol` | `1e-8` | Temperature tolerance [K]; the other rows derive theirs (§8.3) |
| `reltol` | `1e-6` | Relative tolerance of every row but the node positions; §8.3 |
| `pressure_tolerance` | `1.0` | Absolute local pressure-error budget [Pa] of the gas rows; §7.5.2 |
| `threshold` | `1e-2`; with `deactivation` at an order other than one `conversion_threshold/10` | `ε_m`, the deactivation threshold as a fraction of a cell's reference; also scales the tolerances of the condensed masses, the conversion history, the enthalpy and the lateral rate, and, on a line and under a prescribed mesh velocity, of the node positions and velocities (not of the positions and multipliers of a mesh of two or three dimensions that a closure moves); §8.3, §8.9 |
| `maxiters` | `1_000_000` | Maximum number of integrator steps; §8.3 |
| `dt` | `problem.dt_initial` | First step [s] (the fixed step with `adaptive = false`); also the time scale of the node-velocity and multiplier tolerances; §8.3 |
| `adaptive` | `true` | Adaptive step-size control; §8.3 |
| `dtmin` | `1e-12` | Minimum step [s]; §8.3 |
| `dtmax` | `Inf` | Maximum step [s]; §8.3 |
| `energy_state` | `:temperature` | Energy variable per cell, `:temperature` or `:enthalpy`; §8.6 |
| `use_ale` | `false` | Moving mesh (where gas moves, a line, or a mesh of two dimensions under the column closure, §6.8.4); §8.7 |
| `min_thickness` | `1e-6` | End a moving-mesh solve when the live thickness falls below it [m] (on a mesh of two or three dimensions the length along its column of the shortest line of nodes, or, where the mesh declares no columns, the smallest extent of a live cell); §8.7, §8.9 |
| `correction` | `nothing` → by rule | Mesh correction (`NoCorrection()`, `EquidistributionCorrection(...)`, `PrescribedCorrection(w)`); §8.7, Chapter 10 |
| `lagrangian` | `nothing` → the layer interfaces (and the interface and mask nodes of §7.1.4 under a correction) | Node ids that always move with the solid; §8.7 |
| `closure` | `nothing` → `:balance` on a line, `:column` on a mesh of quadrilaterals that declares its columns, `:potential` on every other mesh of more dimensions | The closure of a moving mesh of two or three dimensions, `:column` or `:potential`; refused on a fixed mesh and under a prescribed mesh velocity; §8.7 |
| `slip` | `()` | The walls a moving mesh of two or three dimensions slides along: `tag => k` holds velocity component `k` at zero on a tag's nodes, `tag => :normal` the component along the normal the tag's faces share, a plane wall at any angle (the axis of a meridian section and the symmetry tags hold theirs without an entry); refused on a line, on a fixed mesh and under a prescribed mesh velocity; §8.7 |
| `radiation_model` | `SURFACE_ABSORPTION` | `SURFACE_ABSORPTION` or `RADIATIVE_TRANSFER`; §8.8 |
| `deactivation` | `false` | Deactivate burned-out cells during the solve; §8.9 |
| `band` | `nothing` → `max(threshold, 0.1)` under a moving correction and on a fixed mesh, else `threshold` | `ε_band`, the near-threshold band; §8.9 |
| `callback` | `nothing` | Your callbacks and `ConservationRecorder`s; §8.10 |
| `progress` | `false` | Draw a progress bar; §8.10 |
| `saveat` | `problem.output_times` | Saved times (a vector, or a spacing); on a mesh of two or three dimensions the times of the series; §8.12 |
| `sources` | `NoSources()` | External volumetric sources (verification); §8.11 |
| `surface` | `nothing` → `:top` where the mesh has it | The boundary tag whose faces the solution's surface series read; §9.2 |
| `back` | `nothing` → `:bottom` where the mesh has it | The boundary tag whose faces the solution's back series read; §9.2 |
| `outflow` | `nothing` → every boundary tag | The boundary tags whose outflow `mass_loss_rate` counts; §9.2 |
| `snapshots` | `nothing` → the output times | On a mesh of two or three dimensions, the times at which the state is kept; §8.12 |
| `snapshot_file` | `nothing` → in memory | On a mesh of two or three dimensions, the file the snapshots are written to; §8.12 |
| `probes` | `(;)` → none | On a mesh of two or three dimensions, named points whose cell is recorded at every output time; §9.1 |

`surface`, `back` and `outflow` change nothing in the solve, only which faces the solution
reports as its surface, its back and its mass loss; a tag the mesh does not have is refused (`surface = :top is not a
boundary tag of the mesh (its tags: :front, :rear)`).

An unknown keyword is an ordinary Julia `MethodError`:

```julia
solve(problem; jacobian = 1)   # MethodError: solve has no keyword `jacobian`
```

`solve` always returns a `PyrolysisSolution`; see Chapter 9 for its fields and
accessors.

---

## 8.2 Choosing the integrator policy

Pyrolysis problems are **stiff**: Arrhenius rates change by orders of magnitude
across a narrow temperature band, and conduction over fine cells imposes a
small explicit stability limit. With a moving mesh or radiative transfer they
are also differential-algebraic: the node velocities (or, on a mesh of two or three
dimensions, the closure's multipliers) and the radiative face fluxes
are algebraic rows of the state, so the integrator receives a mass-matrix
system. `solve` hands the integrator that system together with the colored
Jacobian (§8.5), the per-row absolute tolerances (§8.3), a state whose
algebraic rows are already consistent (so the integrator runs no
initialization of its own) and the domain test (§8.3).

The integrator is chosen through an **integrator policy**: the
OrdinaryDiffEq algorithm together with two rules that belong to its contract.

- **The restart rule** fixes the step proposed after an event that modifies the
  state (a deactivation, §8.9): `:solver_chosen` keeps the integrator's own
  proposal, `:forced_dt` proposes `DT_AFTER_EVENT = 1e-6` s, and `:heuristic`
  proposes the integrator's initial-step estimate at the state the event left
  (two right-hand-side evaluations).
- **The observer-flag rule** fixes what happens to the integrator's
  derivative-discontinuity flag, which the callback machinery raises before
  every callback: `:keep` leaves it raised, `:clear` clears it. Under either
  rule a read-only observer (the progress bar, the conservation recorder, a
  discrete callback of yours) leaves the steps unchanged (§8.10).

Four policy constructors are exported. Each takes the linear solver as its
optional argument `ls`. Without it the policy takes the linear solver of the mesh
and of its state when the integrator is built,
`default_linear_solver(topology, layout)`: `StructuredKLU()` on a line; on a mesh
of two or three dimensions `SplitUMFPACK()` where it moves with the solid, and
`StructuredUMFPACK()` where it is fixed or moves with a prescribed mesh velocity
(§8.4). A policy built with `ls` keeps that solver on every mesh.

| Constructor | Method | Restart | Observer flag |
|---|---|---|---|
| `default_policy(ls)` | `rodas5p_policy(ls)` | `:heuristic` | `:clear` |
| `rodas5p_policy(ls; restart = :heuristic)` | `Rodas5P`, a Rosenbrock method | any of the three | `:clear` |
| `fbdf_policy(ls)` | `FBDF`, variable-order backward differentiation | `:forced_dt` | `:clear` |
| `kencarp4_policy(ls)` | `KenCarp4`, an ESDIRK method, raw error estimate | `:solver_chosen` | `:keep` |

```julia
solve(problem)                                                     # default_policy(): Rodas5P, the mesh's solver
solve(problem; integrator_policy = fbdf_policy())
solve(problem; integrator_policy = kencarp4_policy())
solve(problem; integrator_policy = rodas5p_policy(; restart = :forced_dt))
solve(problem; integrator_policy = fbdf_policy(StructuredKLU()))   # KLU on every mesh
```

The policies are exported by `using Pyrolysis`; no `using OrdinaryDiffEq` is
needed to select one.

How the methods differ in use:

- **`Rodas5P`** (the default) is linearly implicit: it evaluates the colored
  Jacobian at every step and solves linear systems, with no Newton iteration
  and therefore no Newton failures. Its heuristic restart rejects fewer steps
  after an event than keeping the step and keeps the mass ledger closer than
  either other restart. The verification suite runs on it, and the precompile
  workloads compile it on lines, so on a line it is also the policy with the
  shortest time to first solve.
- **`FBDF`** reuses its Jacobian across steps and iterates Newton on each. It
  restarts at order one after an event, hence its forced small restart step;
  with the flag raised it would restart at order one on every step, hence the
  flag is cleared. It refreshes the Jacobian only after a Newton failure, so the
  policy stops Newton at `κ = 1e-4`, tighter than the method's own default
  (Technical Reference §15.5.2). At matched accuracy it took about half
  `Rodas5P`'s time on the burnout and PMMA cone decks at tight tolerance and about
  three quarters at loose tolerance, about 0.7 on the white pine deck, and level
  on the Douglas fir deck. Its largest errors sit just past a jump in a property
  law, in a cell that has just crossed it: at the deck's tolerance they match
  `Rodas5P`'s, at looser tolerances they reach about twenty times `Rodas5P`'s, so
  keep the tolerance where a property law jumps. `Rodas5P` is the default:
  the verification suite is qualified on it.
- **`KenCarp4`** iterates Newton on each stage, so the Newton-failure step cap
  of §8.3 applies to it, as it does to `FBDF`.

On a mesh of two dimensions `Rodas5P` is the default as well. The three were
compared on the Douglas fir section with its grain along the section
(`douglas_fir_section(100, 50; grain = true)`, 5,000 cells, 600 s of exposure,
`DOUGLAS_FIR_SOLVE`'s tolerances, `pressure_tolerance = 10` Pa), each run's
errors in the peak mass-loss rate and its time, the back-surface temperature and
the fourteen components' inventories measured against `Rodas5P` at a hundredth
of those tolerances:

- **`Rodas5P`** took 1,666 accepted and 24 rejected steps, as many Jacobians and
  1,690 factorizations.
- **`KenCarp4`** does not reach `Rodas5P`'s accuracy at the deck's tolerances or
  at a tenth of them: at a tenth its errors in one pyrolysis gas's inventory, in
  air's and in the peak mass-loss rate are still 5.2, 2.4 and 1.2 times
  `Rodas5P`'s at the deck's tolerances, and the two inventories' errors do not
  fall with the tolerance.
- **`FBDF`** reaches `Rodas5P`'s accuracy at 2.7 times the deck's tolerances
  (water vapour's inventory sets the scale), and there takes 2,603 accepted and
  64 rejected steps, 243 Jacobians and 567 factorizations and runs the 600 s in
  0.63 of `Rodas5P`'s wall time (1,151 s against 1,833 s, each alone on one core
  with one BLAS thread). There its energy and water-vapour ledgers close to
  1.9e-6 and 1.7e-6 (in the enthalpy form, with the conservation recorder,
  §8.10), above the 1e-6 to which the package's tests hold this deck's ledgers.

The time derivative of the right-hand side, where the method needs one, is zero
for a residual that does not read the time and otherwise a difference that stays
inside the time span; a function of the temperature, such as `RadiativeBC`'s `ε`,
does not read it. The Jacobian with respect to the state is the colored one. On
a line a policy other than the default compiles its integrator on first use in
a session; on a mesh of two or three dimensions every policy does, the default
included, with its linear solve (§15.13.2). Chapter 11 describes building an `IntegratorPolicy`
around another OrdinaryDiffEq algorithm, and Technical Reference §15 the
methods and the matrix `W` they factor.

---

## 8.3 Tolerances and step control

The integrator adapts its step to keep the local error estimate of every row
within `abstol_row + reltol · |u_row|`. `reltol` applies to every row but the
node positions of a moving mesh, which are held to their absolute tolerance
alone; the absolute tolerances are set **per row** by `setup` from `abstol`, `reltol`,
`threshold`, `pressure_tolerance` and each cell's initial condensed mass `m_s,i(0)`:

| Row | Absolute tolerance |
|---|---|
| Temperature (temperature form) | `abstol` [K] |
| Enthalpy inventory (enthalpy form) | `threshold · m_s,i(0) · c_p,ref · abstol` [J], so a cell at the threshold resolves its temperature to `abstol` |
| Condensed component mass of cell `i` | `reltol · threshold · m_s,i(0)` [kg] (every solid and liquid of the cell, a product included) |
| Gas component mass of cell `i` | an equal share of the pressure budget for each of the `N_g` gases, `pressure_tolerance · M_j · φ_i · V_i/(N_g R T_i)` [kg] at the start; a proposed state is held to the same budget (§16.7.1) |
| Node position (moving mesh) | for coordinate `k`, `reltol · threshold · h_n,k` on a line and under a prescribed mesh velocity, `reltol · h_n,k` under the column and the potential closure; `h_n,k` the smallest initial extent along axis `k` of the cells around node `n` (on a line the node distance); no relative share |
| Node velocity (a moving line, a prescribed mesh velocity) | the position tolerance over the time scale `dt` |
| Multiplier of cell `i` (column and potential closure, two or three dimensions) | `reltol · h_i² / dt`, `h_i` the cell's smallest initial extent |
| Conversion-history pair of cell `i` (lateral shrinkage, or `history = true` of `setup`) | the tolerance of the cell's condensed masses |
| Deformation gradient of a cell (`deformation = true` of `setup`) | `reltol`, each entry |
| Radiation row (`RADIATIVE_TRANSFER`) | `reltol` times `q_scale`: the largest radiation arriving from outside over the time span (heaters and the surroundings' `F·σ·T_∞⁴`) or `σT⁴` of the hottest initial cell, whichever is larger, and at least 1 W/m²; the whole time span is read, so a run extended to a later end can take a larger scale and differs from the shorter run within that tolerance |
| Cross-section area and its lateral rate (lateral shrinkage) | `reltol · A₀`; the smallest `reltol · threshold · h_n,k / dt` of the mesh, a velocity, over the initial length the rate stretches: a line's thickness, a planar section's extent across its columns, a meridian section's largest radius |

A cell that starts with no condensed mass takes its total initial mass for
`m_s,i(0)`, or 1 kg/m³ times its volume when it starts empty. The extent of a
cell along axis `k` is its mean chord `|Ω|/P_k`, its measure over half the sum of
its faces' areas projected normal to that axis, both taken in the cell's section
whatever the coordinate system and the measure: `Δx` and `Δy` on a rectangle, `Δr`
and `Δz` on a rectangle of a meridian section (the cell on the axis included), the
node distance on a line, so a thin direction of a cell gets a tight tolerance. The
masses of a meridian section's cells carry the radius, so a cell on the axis, which
sweeps a disc of radius `Δr`, holds about `Δr/(2r)` of the inventory of a cell of the
same section at radius `r` and takes the tightest mass tolerances of the mesh.
Five consequences follow:

- **`abstol` is a temperature tolerance in kelvin.** It is never compared with
  a concentration or a mass; those rows take their tolerances from `reltol`
  and `threshold`, the gases' from `pressure_tolerance`.
- **The mass tolerances follow `reltol` and `threshold`.** A cell keeps its
  masses resolved to the relative accuracy `reltol` of what it holds at the
  deactivation threshold, so tightening `reltol` tightens the mass rows too.
  Changing `threshold` changes the tolerances even when `deactivation` is off.
- **`dt` scales the node-velocity and multiplier tolerances** on a moving mesh,
  besides being the first step.
- **A node position is held to its absolute tolerance alone.** Its value is a
  coordinate, whose size depends on where the origin lies, so a relative share
  `reltol · |x|` would let a thin cell far from the origin change by a large
  fraction of its own thickness within one step's error.
- **`threshold` does not enter the position and multiplier tolerances of a mesh that the
  column or the potential closure moves.** With it these unknowns, two or three
  coordinates a node and one multiplier a cell, would be held `1/threshold` times tighter
  than the masses present in quantity whose concentrations they carry, and would set the
  step. Without it a moving mesh takes about as many steps as a fixed one: the section of
  `examples/douglas_fir_deck.jl` with its grain, at `reltol = 1e-7` and
  `pressure_tolerance = 10` over 600 s, attempts 1,308 steps moving and 1,294 fixed at
  20 × 10 cells, 1,448 and 1,427 at 40 × 20.

The defaults are:

```julia
solve(problem; abstol = 1e-8, reltol = 1e-6)
```

Guidance:

- **Loosen** `reltol` (to `1e-5` or `1e-4`) for exploratory runs and parameter
  sweeps where you need trends.
- **Tighten** (`reltol = 1e-7`, `abstol = 1e-9`) for convergence studies and
  comparisons against reference codes or exact solutions. The Douglas-fir
  example (`examples/07_douglas_fir_cone.jl`) uses `abstol = 1e-9,
  reltol = 1e-7`.
- Drive accuracy through `reltol`. On a temperature row the error allowance is
  `abstol + reltol · T`, and at pyrolysis temperatures `reltol · T` (3e-4 K at
  300 K with the default `reltol`) dominates the default `abstol`.

### Step-size limits

```julia
solve(problem;
      dt       = 1e-4,        # first step [s] (default problem.dt_initial)
      dtmin    = 1e-14,       # allow tiny steps through a rapid reaction front
      dtmax    = Inf,         # no upper cap (default)
      maxiters = 2_000_000)
```

If a solve stops with `retcode == :DtLessThanMin`, read the warning `solve`
prints with it (below) before lowering `dtmin`. If it stops with `:MaxIters`,
raise `maxiters` or loosen the tolerances. `dtmax` caps the step; use it when
a boundary condition changes abruptly (a step or a short pulse in a flux
function), which an adaptive integrator can otherwise step over.

With `adaptive = false` the solve takes fixed steps of `dt`. The domain test
below does not run on fixed steps; instead the solve ends with return code
`:Failure` at the first accepted state that leaves the physical domain.

### The domain test

Besides its error test, the integrator applies a **domain test**
(`DomainCheck`) to every proposal its error test accepts. A proposal is
rejected, and the step cut by the controller's smallest factor, when

- it is inadmissible: a live component mass more negative than its absolute
  tolerance, a live cell at or below absolute zero, or on a moving mesh a live
  cell that is not valid (the Jacobian determinant of its map not positive at a
  corner; on a line, crossed nodes), on a moving meridian section a node whose
  radius lies below minus its position tolerance, or a non-positive
  cross-section area;
- under gas transport a live cell's porosity leaves `[0, 1]` by more
  than the skeletal volume of its mass tolerances (outcome `:pore_closure`), a
  pore gas is more negative than its pressure tolerance
  (`:negative_gas_pressure`), or a reconstructed boundary pressure is negative
  (`:negative_surface_pressure`);
- an algebraic row (a node velocity, a cell's multiplier, a radiative face flux,
  the cross-section area or its lateral rate) misses its own equation by more than
  `reltol` times the equation's scale plus the unknown's absolute tolerance.

The test is part of every policy and has no keyword. Its counters are in
`solution.statistics`: `domain_rejections` (the proposals it rejected) and
`largest_constraint_residual` (the largest scaled algebraic-row residual of the
accepted states, where one or below passes; zero for a fixed-step solve). After
more than `MAX_CONSTRAINT_REJECTIONS = 50` consecutive rejections on an
algebraic row the solve ends with return code `:Failure` and a warning naming
the residual. When a solve stops while its last proposal took a cell to or
below absolute zero, `solve` warns

```
solve(): stopped at t = …: the last proposed state, at t = …, takes cell 12 to or below absolute zero
```

which names the cell whose energy balance the step could not keep positive;
Chapter 15 discusses the causes. When it stops while the gas-transport tests
above were rejecting its proposals, the outcome is recorded in `sol.outcome`
and `solve` warns with the cell:

```
solve(): stopped at t = …: the domain test rejected the proposals after the last accepted state, pore_closure: cell 8: raw porosity … is outside the resolved pore domain (uncertainty …)
```

On a moving mesh of two or three dimensions a cell that is not valid is
recorded the same way, outcome `:invalid_cell`:

```
solve(): stopped at t = …: the domain test rejected the proposals after the last accepted state, invalid_cell: cell 7 is not valid: the Jacobian of its map is not positive at its corner node 12
```

and on a moving meridian section whose last proposals took a node beyond its
radial tolerance while every live cell stayed valid, with the node and its radius:

```
solve(): stopped at t = …: the domain test rejected the proposals after the last accepted state, invalid_cell: node 4 lies at the negative radius …, beyond its position tolerance
```

A node on the axis is held at `r = 0` by its row; the tolerance admits the
rounding a factorization can leave there.

The integrator's own `dt <= dtmin` warning, printed with it, does not know the
domain test and points at the model or its stability.

A moving mesh of two or three dimensions also ends a solve before a live cell
folds. Where a cell's corner fraction falls to 0.05 (§6.8.4) the solve ends at
that crossing, located inside the step, with the state there saved, and `solve`
warns:

```
solve(): the solve ends at t = …, where cell 7 is about to fold: the Jacobian of its map at a corner is … of its mean over the corners (:invalid_cell)
```

The outcome is `:invalid_cell` here too, and the return code tells the two apart:
`:Terminated` at this crossing, the integrator's own, as a rule
`:DtLessThanMin`, where the domain test was rejecting the proposals.

The end of the transport model's supported domain is not a rejection. Where a
live cell's matrix occupancy reaches `blend[2]` of a model without an
`endpoint`, or a cell holds more skeleton than its endpoint supports
(§7.5.2), the solve ends at that crossing, located inside the step, with return
code `:Terminated`, outcome `:matrix_exhausted` or
`:unsupported_endpoint_occupancy`, and the state at the crossing saved:

```
solve(): the solve ends at t = …, where cell 8 leaves its transport domain (matrix_exhausted): matrix occupancy … and skeletal occupancy …, against blend[2] = 0.001
```

### The Newton-failure step cap

Policies that solve their stages by Newton iteration (`FBDF`, `KenCarp4`) carry
a step cap: when an accepted step needed Newton retries, the next
`FAILURE_MEMORY_STEPS = 20` accepted steps are held at or below
`FAILURE_MEMORY_GROWTH = 1.25` times that step, so the controller cannot regrow
the step straight back into the range where Newton failed. A run without
Newton failures is unaffected, and `Rodas5P` has none. Compare
`solution.statistics.nonlinear_failures` with `solution.statistics.accepted`
to see how often Newton fails.

---

## 8.4 The linear solver

Each implicit step solves sparse linear systems in the matrix `W = J − M/(γΔt)`
built from the Jacobian `J` and the mass matrix `M`. The Jacobian's prototype
holds every entry the residual's connectivity allows, most of which are zero at
any one step. The package's three structured linear solvers keep the union of the
entries of `W` that have counted so far (a nonzero above the round-off of its row,
§11.4.1), copy each fresh `W` into a matrix
of that structure and factor it there, analysing the structure afresh only when
the union grows. The union only grows, so the analyses stop once every entry
the solve reaches has appeared. Behind the union they differ:

- **`StructuredKLU()`**, the default on a line: KLU, on one fill-reducing
  ordering of the prototype taken once, with KLU's block triangular form of
  each union; a fresh `W` within the union is refactored numerically.
- **`StructuredUMFPACK()`**, the default on a mesh of two or three dimensions
  that is fixed or moves with a prescribed mesh velocity:
  UMFPACK, which orders each grown union by AMD under its symmetric strategy and
  factors every fresh `W` in full, its pivots chosen afresh, freeing the factors
  it supersedes at once. It has no block triangular form and no option.
- **`SplitUMFPACK()`**, the default on a mesh of two or three dimensions that
  moves with the solid: UMFPACK on two blocks of the union apart, the physics'
  unknowns and the mesh's, whose factors precondition a short iteration (GMRES)
  on the whole union. A solution is kept only where its own residual is within
  `1e-8` of the right-hand side; the whole union is factored otherwise
  (§11.4.3).

A policy built without a linear solver takes the default of the mesh and of its
state when the integrator is built (`default_linear_solver(topology, layout)`); a
policy built with one keeps it on every mesh, so `fbdf_policy(StructuredKLU())`
runs KLU on a mesh of two dimensions too. On the Douglas fir section with its
grain (§8.2) and its mesh fixed, KLU factors the early unions faster, since its
block triangular form splits them into many blocks, and UMFPACK the later ones,
in which one block holds most of the
unknowns (§11.4.2): at 5,000 cells KLU refactors the union at 1 s of the
exposure in 0.35 s against UMFPACK's 2.05 s and the union at 10 s in 0.57 s
against 0.73 s, and from 30 s on UMFPACK is 2.4 to 3.8 times faster (4.0 to 5.9
times at 2×10⁴ cells). Name `StructuredKLU()` on a fixed mesh of two
dimensions for a run that ends within the first seconds of heating; over a
longer run the default is the faster.

Two sparse direct factorizations from LinearSolve.jl are also accepted and
tested: `UMFPACKFactorization()` and `KLUFactorization()`. Passed as a policy's
argument, either factors `W` on the whole prototype, with no union: on the same
section at 5,000 cells, at the 600 s state, `UMFPACKFactorization()`
takes about twice the time of the union's factorization and
`KLUFactorization()` about six times.

```julia
using LinearSolve: UMFPACKFactorization

solve(problem; integrator_policy = default_policy(UMFPACKFactorization()))   # the default integrator
solve(problem; integrator_policy = fbdf_policy(UMFPACKFactorization()))      # another policy
```

`StructuredKLU`, `StructuredUMFPACK` and `SplitUMFPACK` are exported by `using
Pyrolysis`; the LinearSolve factorizations are imported from LinearSolve. Under
each of the five, repeating a solve gives bit-identical results. UMFPACK's dense
kernels run on the BLAS, and its last bits follow the BLAS thread count:
`StructuredUMFPACK` and `SplitUMFPACK` hold the process's BLAS at one thread
while they factor and restore the count they found, so their results do not
depend on the machine's thread count or on the process's pinning, while
`UMFPACKFactorization()` runs at the process's count and its last bits change
with it. KLU calls no BLAS. The closure of a mesh of two or three dimensions
that moves with the solid (§8.7) factors and solves its
multipliers' system on one BLAS thread the same way. While such a factorization
runs, the process's other BLAS calls run on one thread too.

---

## 8.5 The Jacobian

The Jacobian of the residual is assembled by **colored sparse forward-mode
automatic differentiation** on a sparsity pattern built from the mesh
connectivity (`ColoredJacobian`): every row reads its cell, its faces and the
cells within one face of it, or within two where a kernel reads a neighbour's
neighbour (on a mesh of two or three dimensions that moves, or whose faces are not
all aligned with the transport, the conduction, whose cross part reads the neighbours'
fitted gradients, §6.8.4; under a correction, the relative fluxes, which
reconstruct a face's state from two cells upwind). On a line without a
correction, and on a fixed mesh of two or three dimensions whose faces are
aligned with the transport, gas transport included, a cell's rows reach its face
neighbours alone. The pattern holds exactly those entries, a column coloring
groups columns that have no row in common, and one dual-number evaluation of
the residual per batch of up to 24 colors fills the matrix (the two dense rows
of a variable cross section are assembled from column sums afterwards). On a
fixed mesh of two or three dimensions whose cells form a lattice the colors are
a periodic tiling of the cells, where a cell's rows reach its face neighbours
five colors for each row of a cell on quadrilaterals and seven on hexahedra; on a
lattice of quadrilaterals that moves with the solid they are a tiling of the cells
and one of the nodes (§11.2.2). Elsewhere a greedy coloring finds them, as on
hexahedra that move and where the state carries the deformation gradient. The
Jacobian covers every configuration exactly, to round-off: the reactions,
conduction, gas transport, the boundary balances, the node velocities or the
closure's multipliers and the correction on a moving mesh, the radiative
face fluxes under `RADIATIVE_TRANSFER`, the cross-section rows under a lateral
shrinkage law, and the identity rows of deactivated cells. The one exception is a
node's coordinate that the closure of a mesh of two or three dimensions never moves:
it keeps its value through the solve, so its column multiplies nothing and is stored
as zero. `dense_jacobian` differentiates it like the others, so leave its column out
of a comparison. There is no Jacobian
keyword and no strategy to choose; every policy receives this Jacobian, and
`Rodas5P` evaluates it at every step.

The test suite holds the colored Jacobian against a dense forward-mode
reference (`dense_jacobian`). You can run the same check on your own problem at
its initial state through `Pyrolysis.Internal`:

```julia
using Pyrolysis.Internal: jac_prototype, jacobian!, dense_jacobian, compare_entries

cp = setup(problem; use_ale = true, radiation_model = RADIATIVE_TRANSFER)  # the solve's set-up keywords
t0 = cp.problem.tspan[1]
J = jac_prototype(cp.jacobian)
jacobian!(J, cp.jacobian, cp.u0, t0)
J_ref = dense_jacobian(cp.def, cp.ws, cp.u0, t0)
compare_entries(J, J_ref)    # (passed = true, max_abs_dev = …, worst_ratio = …, worst_index = …)
```

`compare_entries` tests each entry against a floor of its row's largest
magnitude, so a missing small block cannot hide behind a large one. Chapter 11
describes these building blocks; Technical Reference §15 derives the pattern
and the coloring.

---

## 8.6 The energy state

Each cell carries its component masses and one energy variable. The keyword
`energy_state` selects which:

```julia
solve(problem)                            # energy_state = :temperature (default)
solve(problem; energy_state = :enthalpy)  # the sensible-enthalpy inventory
```

| `energy_state` | Per-cell unknown | Conservation |
|---|---|---|
| `:temperature` | the cell temperature `Tᵢ` | energy conserved to the integrator's order |
| `:enthalpy` | the sensible-enthalpy inventory `Hᵢ = Σⱼ mᵢⱼ hⱼ(Tᵢ)` | a linear invariant every Runge–Kutta step conserves to round-off; `Tᵢ` recovered by a regularized caloric inversion |

Both forms solve the same equations and agree within the tolerances; the
solution reports temperatures either way. The temperature form is the default
and the one most configurations are precompiled for; the enthalpy form suits
energy-ledger studies where the energy closure must not depend on the
tolerance. Any other symbol is refused:

```julia
solve(problem; energy_state = :energy)
# ERROR: ArgumentError: energy_state must be :temperature or :enthalpy, got :energy
```

The energy equation behind both forms is described in Chapter 7 and derived in
Technical Reference §3 and §7.

---

## 8.7 Moving-mesh integration

By default every node is pinned and the mesh never moves. For charring,
ablating, swelling or intumescent materials whose surface recedes or expands,
`use_ale = true` moves the mesh with the material:

```julia
solve(problem; use_ale = true)
```

With `use_ale = true`:

- The node positions join the state, and on a line the node velocities with them as
  algebraic rows (the balance rows): the back node (`z = 0`) stays at rest,
  and every other node moves with the solid velocity plus a correction,
  `w = v_s + c`. The solution of a line reports the node positions in `solution.z`, the
  corrections `c` in `solution.correction_velocity` and the live thickness in
  `solution.extras.thickness_history`; that of a mesh of two or three dimensions
  keeps the positions in its snapshots, `snapshot(solution, k).x` (§9.4).
- The solve ends with return code `:Terminated` and outcome `:min_thickness`
  when the live thickness (from the back node to the outermost live node)
  falls below `min_thickness` (default `1e-6` m). Set it to your physical
  stopping criterion, for example `min_thickness = 0.5e-3`. It must be
  positive, and it is read on a moving mesh only. On a mesh of two or three
  dimensions that declares its columns (§6.8.1) the thickness is the length of
  its shortest line of nodes, from one end of the line to the other along its
  column, a thickness of the sample whatever the size of its cells; on one that
  declares none it is the smallest extent of a live cell (§8.3). The stop reads it
  at the ends of the steps and ends the solve where it reaches `min_thickness`,
  with a warning naming the line or the cell (`solve(): the solve ends at t = …,
  where the line of nodes from node 3 (:bottom) to node 15 (:top) is … m long, at
  min_thickness = … m (:min_thickness)`, or `… where cell 3 is … m across, at …`).
  `integrate` refuses a start that is not thicker (`the line of nodes from node 3
  (:bottom) to node 15 (:top) is … m long at the start, not more than
  min_thickness = … m`, or `cell 3 is … m across at the start, …`).
- If the material carries a lateral-shrinkage law, the conversion-history pair
  and the cross-section area with its lateral rate join the state, and the
  area `A(t)` varies (§8.12, Technical Reference §10). A lateral-shrinkage law
  requires `use_ale = true`, on a planar line or on a mesh of quadrilaterals
  under the column closure (§7.6.2); `solve` refuses it otherwise.

A typical opaque charring cone run:

```julia
solve(problem;
      use_ale         = true,
      radiation_model = SURFACE_ABSORPTION,
      min_thickness   = 0.5e-3)          # stop below 0.5 mm
```

On a mesh of two or three dimensions (§6.8) the nodes move by one of two
closures, chosen by `closure`. Both carry one multiplier per cell in place of the
node velocities: the velocities are those of least lumped-volume norm that
satisfy every live cell's volume balance, with the pinned nodes at rest. They
differ in the directions a node may take:

- **`:column`**, the default on a mesh of quadrilaterals that declares its columns
  (§6.8.1): every node keeps to the direction of its column, so all of a cell's
  volume change goes along the columns, but for what a lateral shrinkage law takes
  across them (§7.6.2). Every line of nodes along the columns is held at exactly one
  end, by a pinned tag, by a symmetry plane or a slip wall normal to the columns, or
  by the axis of a meridian section; `setup` refuses a mesh with a line held at
  neither end or at both, and a wall that crosses the columns obliquely (§15.2.3).
- **`:potential`**, the default on every other mesh of two or three dimensions,
  hexahedra included: a node moves in every direction no wall holds. It models a
  slab between slip walls with one free surface; without walls it runs, but it is
  not a model of a body shrinking freely on several sides.

`slip` names the walls the mesh slides along. A pair `tag => k` holds the velocity
component `k` of the tag's nodes at zero, and `tag => :normal` the component along
the normal every face of the tag shares, a plane wall at any angle (`the slip wall
:… is not a plane: …` where they share none). A symmetry tag of the set holds its
nodes' component along its normal without a `slip` entry, and the axis of a
meridian section the radial component of its nodes, which stay at `r = 0`
(§5.1.1). A slip wall says how the mesh moves and nothing about heat: where it is
a plane of symmetry of the problem, declare it a symmetry plane too
(`symmetry = (:right,)` in the `BoundaryConditionSet` beside
`slip = (:right => 1,)`), so that the cells beside it take the mirror datum in
their gradient fits.

```julia
solve(problem; use_ale = true)                          # along the columns the mesh declares
solve(problem; use_ale = true, closure = :potential,
      slip = (:left => 1, :right => 1))                 # a slab between slip walls
```

`closure` and `slip` are refused where no closure moves the nodes (§15.2.3): on a
fixed mesh and under a `PrescribedCorrection`, which gives every node's velocity.
`closure = :balance`, the balance rows, is a line's alone, and what a moving line
takes where no closure is named.

Where neighbouring columns shrink by different amounts, the least norm gives the
rows of the mesh a part that alternates from one column to the next: a slab 1 cm
thick of 20 × 10 cells, started at 450 K and
heated by 80 kW/m² over the left half of its top, has after 60 s neighbouring lines
of nodes 9.53 and 9.27 mm long under the heated half (Technical Reference §11.3.5).
The part's height falls as the mesh is refined; its slope from one column to the
next, the alternation of the rows that ends a solve carrying gas above 0.2 (§6.8.4),
need not (§15.1.1).

Two keywords shape the motion:

- **`correction`** sets how the mesh moves relative to the solid. With the
  default `nothing`, `setup` installs the equidistribution correction
  (`EquidistributionCorrection()`) where the mesh moves, `deactivation` is on
  and some cell can vanish (its components, converted completely, leave less
  condensed mass than `threshold` of it), and `NoCorrection()` (the mesh moves
  with the solid, `c = 0`) otherwise. Pass either explicitly to override the
  rule. The correction exists to make a burning layer's cells thin together
  and leave together; Chapter 10 describes it and its parameters. A
  correction other than `NoCorrection()` requires `use_ale = true`.
  `PrescribedCorrection(w)`, with `w(x, t)` [m/s] a function of the node position
  and time (on a mesh of two or three dimensions `x` and the velocity are
  `SVector`s), prescribes every node's velocity, moving the mesh over a solid
  at rest; the components the axis of a meridian section and the symmetry tags
  hold are zero whatever `w` returns there, at every time. It is a verification
  hook: the material must neither react nor change phase, cells are not
  deactivated under it, and it is refused with regions that hold different
  components or an interface of finite contact conductance or a seal (§7.1.4),
  over which it would move the mesh.
- **`lagrangian`** lists node ids that always move with the solid, beside the
  mesh's own. Under an equidistribution correction every interior node
  between cells that start with different condensed components (a layer
  interface) must be among them, and under any correction so must the nodes
  of an interface with a finite contact conductance or a seal and the nodes
  between regions that hold different components (§7.1.4); by default they
  are exactly those nodes, and a list that leaves one out is refused with an
  `ArgumentError` naming it.

For fixed-mesh problems (`use_ale = false`) the thickness is constant until
cells are deactivated, and `solution.z` is a `0 × 0` matrix. Mesh-motion
theory and the geometric conservation law are in Technical Reference §11.

---

## 8.8 Radiation model selection

The `radiation_model` keyword selects where the radiation of the `RadiativeFluxBC` and
`RadiativeBC` conditions (Chapter 5) is absorbed and emitted:

| Value | Physics | State and Jacobian |
|---|---|---|
| `SURFACE_ABSORPTION` (default) | The absorbed flux `a·q` and the re-radiation `ε·σ·(F·T_∞⁴ − T_s⁴)` act in the surface energy balance (opaque materials); component absorption coefficients are not read | no extra rows |
| `RADIATIVE_TRANSFER` | Radiation travels through the solid, every cell absorbing and emitting at its absorption coefficient and temperature (semi-transparent materials) | two algebraic flux rows per face, plus one per beam direction; the Jacobian stays banded, each family adding two colors |

```julia
solve(problem; radiation_model = SURFACE_ABSORPTION)   # opaque char, wood
solve(problem; radiation_model = RADIATIVE_TRANSFER)   # semi-transparent polymer
```

Under `SURFACE_ABSORPTION` the absorptivity `a` is the condition's own `absorptivity`
when given, otherwise the effective absorptivity of the exposed cell (Kirchhoff's law
unless a component sets its own).

Under `RADIATIVE_TRANSFER`:

- The radiation enters at one end of the line, the column's entry: the end whose condition
  carries beams, otherwise the one end whose condition radiates, and with both ends radiating
  diffusely the line's last face (§5.6). The other end is the back. The exposed face
  transmits the exposed cell's `ε_eff` in both directions. Diffuse
  radiation (each diffuse `RadiativeFluxBC` and each `RadiativeBC`'s `F·σ·T_∞⁴`) crosses
  it at `ε_eff`; a `Collimated()` or `Cone` heater enters as beams carrying `a·q(t)`.
  Each cell absorbs and emits exactly across its own thickness, with the cells'
  absorption coefficients `α` (m²/kg, at the cell's concentrations). The radiation
  crossing the exposed face inward is `solution.extras.radiation_absorbed`, outward
  `radiation_emitted`, and the net radiation leaving through the back `radiation_back`;
  absorbed less emitted less back is what the cells take in. A material with no
  absorption coefficient lets the radiation cross the slab to the back.
- `setup` refuses a deck the rows cannot represent, with an `ArgumentError`: no
  `RadiativeBC` or `RadiativeFluxBC` on either end (`radiative transfer needs a RadiativeBC
  or a RadiativeFluxBC on an end of the line (:bottom or :top): radiation enters and leaves
  the solid through an end`); beams on both ends (`give one end's RadiativeFluxBC a
  Diffuse() distribution`); a `RadiativeBC` with its own `ε` (`give the RadiativeBC on :top
  no ε`); a diffuse `RadiativeFluxBC` with its own `absorptivity`, or on a material where a
  component sets `absorptivity`; and, with `deactivation = true`, an entry at the line's
  first face (`with deactivation the radiation must enter the line at its last face, where
  cells leave it`). On the back a `RadiativeBC` or a diffuse `RadiativeFluxBC` makes it an
  open gray face; without one the back is a mirror.
- The model needs a planar line; on a cylindrical or spherical mesh it is refused.
- After surface cells are deactivated, the exposed face is the upstream face of the first
  live cell, and the radiation rows are solved afresh there.

### Time-varying radiation flux is always tracked

The incident flux `q(t)` of a `RadiativeFluxBC` is evaluated at every
right-hand-side evaluation, so a ramped, delayed or modulated cone flux is
tracked whenever it starts varying. Make the `flux` a function of `t` for a
time-dependent source:

```julia
top_bc = RadiativeFluxBC(t -> 25e3 + 250.0 * t, absorptivity = 0.9) +
         RadiativeBC(ε = 0.9, T_inf = 300) +
         ConvectiveBC(h = 10, T_inf = 300)
```

That condition is for `SURFACE_ABSORPTION`; under `RADIATIVE_TRANSFER` drop the
`absorptivity` and the `ε`. There the radiation rows' tolerances scale with the largest
radiation arriving over the time span (§8.3). Convective losses (`ConvectiveBC`) are an
ordinary thermal boundary condition under every `radiation_model`. The radiation
physics and the surface energy balance are derived in Technical Reference §8
and §12.

---

## 8.9 Deactivation and termination

When a layer burns out, its cells empty (and on a moving mesh, thin) toward a
state whose equations the integrator cannot resolve. **Deactivation** removes
such a cell from the live mesh: when its reactive inventory, the mass of each
reaction's condensed reactant, falls below the fraction `threshold` (`ε_m`) of
its reference (§10.4), it goes, its
inventories pass to the live cell beneath it, its rows become identity rows,
and the boundary conditions move to the face of the outermost live cell. The
state length and the Jacobian's pattern never change.

```julia
solve(problem;
      use_ale       = true,
      deactivation  = true,      # deactivate burned-out surface cells
      threshold     = 1e-2,      # ε_m: 1 % of the cell's reference inventory (default)
      min_thickness = 0.01e-3)   # end when the live thickness < 0.01 mm
```

The keywords:

| Keyword | Default | Effect |
|---|---|---|
| `deactivation` | `false` | Deactivate cells during the solve |
| `threshold` | `1e-2`; `conversion_threshold/10` at an order other than one | `ε_m`; a cell that starts with no condensed mass or with none of a reaction's reactant, or that keeps 1 % or more of its volume, never deactivates |
| `band` | `max(threshold, 0.1)` when the equidistribution correction moves a layer and on a fixed mesh, else `threshold` | `ε_band` in `[threshold, 1)`: on a moving mesh, the contiguous cells below this fraction around a cell that crosses `ε_m` go with it; on a fixed mesh, the spent cells above it, each below this fraction, when they reach the exposed face |
| `correction` | by rule (§8.7) | On a moving mesh with `deactivation`, the equidistribution correction makes a layer's cells thin together and leave in one or two events |

Cells leave a line at its last face, the face at its last node, so with
`deactivation = true` the boundary condition there is the one that moves inward
with the live cells, and `setup` refuses a radiative-transfer column that enters
at the first face (§8.8). It also refuses regions that hold different components
and an interface with a finite contact conductance or a seal (§7.1.4), which
deactivation does not support.

Each event is located inside the step at the first time a live cell reaches its
threshold and applied at the interpolated state there. At the end of every step,
cells below the threshold go in one event, the safety net for a crossing the
location does not see.

How the two meshes differ:

- **Moving mesh.** The run of cells goes in one merge into the live cell
  beneath it, which also absorbs their volume; mass and sensible enthalpy are
  transferred, and nothing is lost.
- **Fixed mesh.** The outermost live cell goes while it is below the threshold,
  and a cell that crosses it beneath spent cells goes with them (§10.8).
  The receiver keeps its volume and takes the condensed inventories; the dead
  cell's gas is vented, and its masses and sensible enthalpy are recorded on
  the event as lost (`solution.events`, Chapter 9), so the conservation audit
  still closes (§9.8). A material that recedes belongs on the moving mesh.

The ways a deactivating solve ends:

| Outcome (`solution.outcome`) | Return code | Meaning |
|---|---|---|
| `:none` | `:Success` | Reached the end of the time span; cells may have been deactivated on the way |
| `:burned_out` | `:Terminated` | The last live cell went |
| `:min_thickness` | `:Terminated` | A moving mesh thinned below `min_thickness` |
| `:interior` | `:Terminated` | A cell below the threshold lies beneath live cells it cannot leave through, a cavity; `solve` warns, naming the cell |

A fixed mesh's geometry stays with its slots, so a run leaves from the exposed side
only, and a material gasifying from within (for example a slab heated from its back
face) stops with the warning `solve(): cell 1 is below its threshold beneath live
cells it cannot leave through at t = …; the solve ends with outcome :interior`. On a
moving mesh a cell under live cells goes into the live cell beneath it, or a bottom
cell into the live cell above it, and the cells above move down, while the gas it
holds beyond its own pores is below `VOID_VOLUME` of its initial volume; a wider gap
stops the solve the same way (§10.7).

An event can also end the solve with return code `:Failure`, with a warning:
when the state after the merge is inadmissible (the receiver held to its own
mass tolerances, as the domain test holds every later proposal), or when no
consistent node velocities exist after it.

Deactivated cells read `NaN` in `solution.T`, `solution.ξ`,
`solution.cell_centers`, and beyond the outermost live node in `solution.z`;
`solution.extras.live_cells` gives the live count at each saved time,
`solution.extras.deactivation_times` the time of each deactivated cell, and
`solution.events` the full record of every event.

`examples/06_cone_calorimeter.jl` uses `deactivation = true` with the default
threshold. `examples/07_douglas_fir_cone.jl` leaves deactivation off and stops
on `min_thickness`. Chapter 10 is the full treatment: the threshold, the band,
the correction and its layer time, event location, the outcomes and the
supported envelope of the burnout path. Technical Reference §14 derives the
transfer and the event.

---

## 8.10 Callbacks and observers

`solve` assembles its own callback set: a per-step observer (it records the
domain test's residuals, ends the solve when the domain test gave up, applies
the Newton-failure step cap and the policy's flag rule), the deactivation
events (`deactivation`), the layer-time event of the equidistribution
correction (moving mesh), the thickness stop (moving mesh), the stop where a
live cell is about to fold (moving mesh of two or three dimensions, §6.8.4),
the end of the transport domain (§7.5.2), the check of the gas transport's
two-point flux (§6.8.4: on a fixed mesh of two or three dimensions the
K-orthogonality defect, where the flux direction changes with the state; on a
moving mesh of two dimensions the dropped conductance and the rows'
alternation), the readers of any
conservation recorders, the progress bar (`progress = true`), your callback,
and last a recorder of the accepted state, which on a mesh of two or three
dimensions also records the solution's outputs (§8.12). You supply only your
callback, with any conservation recorders, and the choice of a progress bar,
through `callback` and `progress`.

### Your callback

`callback` accepts any OrdinaryDiffEq callback (a `DiscreteCallback`, a
`ContinuousCallback` or a `CallbackSet`), a `ConservationRecorder`, or a tuple
of recorders and callbacks.

- **A discrete callback is a read-only observer.** It may read the integrator
  (`integrator.u`, `integrator.t`, `integrator.dt`), record what it sees, and
  call `terminate!`; it must not modify the state. `solve` applies the policy's
  flag rule after its `affect!`, so adding it leaves the trajectory unchanged
  under every policy: the steps, the saved states and the statistics are
  identical with and without it.
- **A continuous callback is an event.** Its root is located inside the step
  and its `affect!` runs there; the integrator re-evaluates its derivative at
  the event as at any event, so the steps after it differ from a solve without
  it.

Recording the accepted step sizes, a read-only observer:

```julia
using OrdinaryDiffEq: DiscreteCallback, terminate!   # the callback types

dts = Float64[]
record_dt = DiscreteCallback((u, t, integrator) -> true,
                             integrator -> push!(dts, integrator.dt);
                             save_positions = (false, false))
solve(problem; callback = record_dt)
```

Stopping a run after a wall-clock budget, for example in a sweep:

```julia
started = time()
budget = DiscreteCallback((u, t, integrator) -> time() - started > 600, terminate!)
solution = solve(problem; callback = budget)
```

A solve your callback terminates returns `:Terminated` with outcome
`:none`, and `succeeded(solution)` is `false` for it (§8.14), so a
termination of yours is never read as a burnout. A callback that tests a
condition on a cell needs the state's layout; §8.11 shows how to reach it.

### The conservation recorder

`ConservationRecorder()` is a read-only observer that integrates the live
region's boundary mass outflow and enthalpy rate over each accepted step (in
the inventory form under KenCarp4 and Rodas5P by the integrator's own
quadrature over the step's stages, otherwise by three-point Gauss–Legendre
quadrature on the step's interpolant, up to the time where an event ends the
step early) and records the live inventories at the start and after every
step. Pass it as the callback, alone or with others,
and close the ledger afterwards with `conservation_audit`:

```julia
recorder = ConservationRecorder()
solution = solve(problem; use_ale = true, deactivation = true,
                 callback = (recorder, record_dt))
audit = conservation_audit(solution, recorder)
audit.mass.relative, audit.energy.relative      # the closures' relative defects
```

A step a callback of yours ends early is one the recorder cannot account for;
its integrals become `NaN`. §9.8 explains the audit and its fields.

### Progress bar

`progress = true` draws a percent-of-time-span progress bar, advanced after
accepted steps; it is a read-only observer and leaves the steps unchanged. It
is off by default. Leave it off for batch runs and parameter sweeps.

---

## 8.11 Setting up once: `setup` and `integrate`

`solve(problem; kwargs...)` is `validate_problem`, then `setup`, then
`integrate`. The two halves are exported for scripts that integrate one set-up
problem several times, or that need the state layout:

```julia
cp = setup(problem; use_ale = true, radiation_model = SURFACE_ABSORPTION)  # a PreparedProblem
sol1 = integrate(cp; saveat = collect(0.0:1.0:300.0))
sol2 = integrate(cp; saveat = collect(0.0:1.0:300.0))   # bit-identical to sol1
```

`setup` takes the keywords that define the problem the integrator runs
(`energy_state`, `reltol`, `abstol`, `threshold`, `pressure_tolerance`, `use_ale`, `radiation_model`,
`correction`, `lagrangian`, `deactivation`, `band`, `closure`, `slip`, `sources`,
and `time_scale`, the time scale of the velocity and multiplier tolerances that `solve` sets
from `dt`); `integrate` takes those of the integration (`maxiters`, `dt`,
`adaptive`, `dtmin`, `dtmax`, `saveat`, `callback`, `min_thickness`,
`integrator_policy`, `progress`, `surface`, `back`, `outflow`, `snapshots`,
`snapshot_file`, `probes`, and an initial state `u0`, by default the set-up one). Every call of `integrate`
starts with every cell live and from the set-up temperatures, so repeated
integrations of one problem are bit-identical. An initial state `u0` of your
own must have consistent algebraic rows; an inadmissible one is refused, and so
is one with mass of a component in a cell whose region does not hold it
(§7.1.4).

The set-up problem exposes the layout of the state, which a callback testing a
cell's value needs. In the temperature form the energy row of a cell is its
temperature; this stops the integration when the back cell reaches 500 K:

```julia
using OrdinaryDiffEq: ContinuousCallback, terminate!
using Pyrolysis.Internal: energy_index

cp = setup(problem; use_ale = true, radiation_model = SURFACE_ABSORPTION)
k = energy_index(cp.def.layout, 1)                    # cell 1, at the back face
stop = ContinuousCallback((u, t, integrator) -> u[k] - 500.0, terminate!)
sol = integrate(cp; callback = stop)                  # ends where T₁ = 500 K
```

`solve` always runs `validate_problem(problem)` first, which refuses an
inconsistent problem with a list of its errors (Chapter 7); `setup` and
`integrate` never validate.

One further `solve` keyword belongs here: **`sources`** is the external-source
hook for verification by manufactured solutions: `VolumetricSources(mass, energy)`
(from `Pyrolysis.Internal`), with `mass(z, t)` returning a tuple of volumetric
mass sources per component [kg/(m³·s)] and `energy(z, t)` a temperature-rate
source [K/s], either `nothing`, evaluated at the cell centres. The default
`NoSources()` leaves the physics alone. A mass source is refused on a problem
whose regions hold different components (§7.1.4), since it would add mass to
components a cell does not hold.

Chapter 11 describes `setup`, `integrate` and the building blocks
`Pyrolysis.Internal` exposes (the residual, the Jacobian cache, the layout).

---

## 8.12 Output times, saving, and MLR for variable cross-section

By default `solve` saves the solution at `problem.output_times` (set when you
built the problem; generated over the time span when you gave none). Override
with `saveat`:

```julia
solve(problem; saveat = collect(0.0:1.0:600.0))   # every second over a 600 s run
solve(problem; saveat = 5.0)                      # every 5 s from the start
```

`saveat` accepts a vector of times or a spacing. The state a solve ends on is
always saved, whether or not `saveat` names its time, so a terminated solve's
last saved time is its termination time. A vector `saveat` saves the start
time only if it lists it. `saveat = Float64[]` saves every accepted step.
Each saved state costs one residual evaluation when the solution is
reconstructed, and its fields' memory; for values between saved times, use
`solution(t)` (Chapter 9).

### Saving on a mesh of two or three dimensions

On a mesh of two or three dimensions the integrator keeps only the state it
ends on (`solution.raw_solution`), and an observer of the accepted steps
records the rest without changing a step. `saveat` names the times of the
solution's series (`solution.t`, `surface_T`, `mass_loss_rate`, the per-tag
series, `extras` and `probes`), read as on a line: a spacing `Δ` gives the start,
every `t₀ + kΔ` in the span and the end; a vector gives its times inside the
span, and the start only if it lists it; `Float64[]` gives the start and every
accepted step. The series include `solution.gas`'s exchange per tag and, at each
time, the extremes of the pore pressure, the K-orthogonality defect and the
dropped conductance of the gas transport (§6.8.4), and of a moving mesh the
thickness of its columns, the tilt and the alternation of its rows and the
smallest corner fraction (§9.7). The state the solve ends on is always
recorded, and no time
twice. At each time the observer takes the state a line's solve would save
there (the step's interpolant inside it, the step's end state at its end),
evaluates the residual once, in a definition and a workspace of its own, and
appends one entry to every series; where that evaluation fails, the entry is
unknown (`NaN`) and a warning names the time.

The fields are kept as **snapshots**, the state vector at each time of the
`snapshots` keyword, by default the output times and read by the same rules:

```julia
sol = solve(problem; saveat = 1.0, snapshots = [0.0, 30.0, 60.0])  # series every second, fields three times
snapshot_times(sol)               # [0.0, 30.0, 60.0] over tspan = (0, 60); the end state is always kept
```

A snapshot costs one state vector, 8 bytes per row; `integrate` reports the
store's size before it integrates when it exceeds 1 GB (with `Float64[]`, at the
end). With `snapshot_file = path` the snapshots go to that file as they are
taken, each record flushed, and only their times stay in memory; a path that
exists is refused, and `parameter_sweep` refuses the keyword, since one path
cannot serve its points. The file is a header, the format name `PYROSNAP`, its
version, a byte-order mark, the state length, the energy form, the dimension,
the counts of cells, nodes and components and a 64-bit fingerprint of the state
layout, the reference node positions, the mesh's coordinate system and its
cross-section measure, followed by one record per snapshot,
its time and its state, every number little-endian. `open_snapshots(path, cp)`
reads it back for the problem `cp = setup(problem; …)` set up as the solve set it
up, refusing a file of another problem, format or version (a planar file under a
meridian section of the same layout and positions, or a file of another depth or
wedge angle, is another problem's); a truncated last
record, from a run that died while writing it, is dropped with a warning naming
the records read. `snapshot(store, cp, k)` then gives the fields of snapshot `k`
without a solution (§9.4).

### Mass-loss-rate gauge normalization

The mass-loss rate is reported two ways:

- `solution.mass_loss_rate[i]`: the mass leaving through every boundary face
  (or through the tags `solve`'s `outflow` names), per unit **current** area
  `A(t)` of the surface faces (`:top` unless `solve` names another `surface`,
  §9.2), in kg·m⁻²·s⁻¹ (the back face's share is zero for the default
  impermeable holder).
- `solution.extras.MLR_gauge[i]`: the same mass per unit **initial** area
  `A₀`, that is `mass_loss_rate × A(t)/A₀`. This is the cone-calorimeter
  convention, since a cone gauge measures mass loss per fixed sample
  footprint.

On a fixed mesh, and on a planar line without a lateral-shrinkage law, the two
coincide, because `A(t) = A₀`. Use `MLR_gauge` when comparing to
cone-calorimeter data on a shrinking or swelling sample. The total mass in
`solution.extras.total_mass` is likewise per unit initial area. On every mesh
`solution.boundary_area[:top]` is the present area of the surface faces.
`solution.extras.cross_section_area_history` reports the cross-section measure:
`A(t)` itself on a planar line, on a planar section the depth [m], which a
lateral-shrinkage law moves, and on a meridian section the wedge angle [rad],
which it does not (§7.6.2). See Technical Reference §10 for the gauge
convention.

---

## 8.13 Performance tips

A short checklist for fast, reliable solves:

1. **Keep the default policy and linear solver.** `Rodas5P` with the mesh's
   linear solver is what the verification suite exercises, and on a line, with
   `StructuredKLU`, what the precompile workloads compile, so it starts fastest
   (§8.2, §8.4).
2. **Right-size the mesh.** Smaller cells force smaller diffusion-limited
   steps, so cost grows faster than the cell count. Use a mesh graded toward
   the surface (`stretched_mesh(L, n, 1.1)`, finest cells at the
   exposed top by default) instead of a uniformly fine mesh; see Chapter 6 and
   the `convergence_douglas_fir` example. A mesh of two dimensions that moves
   gas takes more steps as it is refined and as `pressure_tolerance` is
   tightened; §15.13.3 gives the figures to size such a run, and §15.13.4 those of a
   run whose mesh moves with the solid.
3. **Loosen `reltol` for sweeps** and exploratory runs, and confirm the trend at
   the default tolerance before you rely on it.
4. **Save only what you need.** Fewer saved times mean fewer reconstructions
   (§8.12); a `ConservationRecorder` gives an accurate ledger without dense
   saving (§9.8). On a mesh of two or three dimensions keep fewer snapshots
   than output times (`snapshots`), or write them to a file
   (`snapshot_file`).
5. **Disable the progress bar** (`progress = false`, the default) and keep the
   `extract` closures small in parameter sweeps (Chapter 12).

Chapter 15 covers slow and failing solves in more depth.

---

## 8.14 Return codes and outcomes

`solve` always returns a `PyrolysisSolution`. Two fields say how it ended:
`solution.retcode`, the integrator's return code, and `solution.outcome`, which
of the solve's own events ended it or what its domain test was rejecting when it
stopped, `:none` otherwise (§15.1.1). `succeeded` and `completed` combine them:

```julia
solution = solve(problem; use_ale = true, deactivation = true)
solution.retcode        # e.g. :Terminated
solution.outcome        # e.g. :burned_out
succeeded(solution)     # true: :Success, or a burnout / min_thickness termination
completed(solution)     # false: true only for :Success
```

Common return codes:

| `retcode` | Meaning | Typical response |
|---|---|---|
| `:Success` | Integrated to `tspan[2]` | — |
| `:Terminated` | Stopped by the deactivation (`:burned_out`, `:interior`), the thickness stop (`:min_thickness`), a live cell about to fold on a moving mesh of two or three dimensions (`:invalid_cell`, §6.8.4), the end of the transport domain (`:matrix_exhausted`, `:unsupported_endpoint_occupancy`, §7.5.2), the gas transport's two-point flux past a limit on a mesh of two or three dimensions (`:misaligned`, §6.8.4: on a fixed mesh a flux direction more than 1° off the line of a face's flux, on a moving one a dropped conductance above 0.3 or rows that alternate by a slope above 0.2) or a callback of yours (`:none`) | Read `solution.outcome`; lower `min_thickness` if the stop is premature; for `:invalid_cell` see §15.8.1 and for `:misaligned` §15.1.1 |
| `:Failure` | The domain test gave up (§8.3), a fixed step left the physical domain, or a deactivation event left an inadmissible or inconsistent state (§8.9); `solve` warns with the reason | Read the warning; see Chapter 15 |
| `:MaxIters` | Hit `maxiters` before the end | Raise `maxiters` or loosen the tolerances |
| `:DtLessThanMin` | The step fell below `dtmin` (with outcome `:invalid_cell` on a moving mesh of two or three dimensions whose last proposals folded a cell or, on a meridian section, took a node to negative radius, §8.3); a boundary's surface solve that fails in every proposal ends a solve so too (§5.5) | Read the warning that names the cell, the node or the transport failure; check the problem before lowering `dtmin` |

`succeeded(solution)` is `true` for `:Success` and for `:Terminated` with the
outcome `:burned_out` or `:min_thickness`; it is `false` for `:interior`, for the
other outcomes of `:Terminated`, for `:Failure`, and for a termination by your own
callback. `completed(solution)` is the strict test, `:Success` only. A failed solve ends on the last state it
accepted, which is saved.

`solution.statistics` holds the solve's counters: `accepted` and `rejected`
steps, `rhs_evaluations`, `jacobians`, `linear_solves`, `nonlinear_failures`,
`domain_rejections`, `transport_rejections` (the evaluations of the residual and
of its Jacobian in which a face's transport solve failed, each of which rejected
its step, §5.5), `largest_constraint_residual`,
`invocations` (the deactivation callback's invocations that deactivated cells),
and two counts of the split linear solve (`SplitUMFPACK`, §11.4), zero under any
other: `linear_products`, its products with the integrator's matrix `W`, and
`whole_factorizations`, the matrices it factored whole.
`solution.solve_time` is the wall time in seconds. For `:Failure`,
`:MaxIters` or `:DtLessThanMin`, see the troubleshooting guidance in
Chapter 15.

---

## 8.15 A complete annotated `solve` call

Putting the pieces together, here is a fully specified solve for an opaque,
receding cone-calorimeter sample whose surface cells deactivate as they burn
out, with the conservation ledger recorded:

```julia
using Pyrolysis

recorder = ConservationRecorder()
solution = solve(
    problem;
    # accuracy
    abstol    = 1e-8,                     # temperature tolerance [K]
    reltol    = 1e-6,
    threshold = 1e-2,                     # ε_m; also scales the mass tolerances
    dtmin     = 1e-14,                    # allow tiny steps through the reaction front
    # integrator and linear solver (the defaults on a line, spelled out)
    integrator_policy = default_policy(StructuredKLU()),
    # physics
    use_ale         = true,               # moving mesh: the surface recedes
    radiation_model = SURFACE_ABSORPTION, # opaque: absorb the incident flux at the surface
    deactivation    = true,               # burned-out surface cells leave the live mesh
    min_thickness   = 0.01e-3,            # stop when the live thickness is < 0.01 mm
    # observers and output
    callback = recorder,                  # conservation ledger over the accepted steps
    saveat   = collect(0.0:1.0:600.0),    # save once per second
    progress = true,
)

@assert succeeded(solution)
audit = conservation_audit(solution, recorder)
```

From here, Chapter 9 covers the `PyrolysisSolution` object: profiles, surface
and back-face temperatures, the mass-loss rate, the conservation audit and
plotting.

---

# 9. The Solution Object and Plotting

Every call to `solve` returns a single `PyrolysisSolution`. This chapter is a complete
reference for that object: the fields it always carries, the `extras` series, the
deactivation events and the solver statistics, the accessor functions for pulling out
profiles and reconstructing the fields at arbitrary times, the conservation recorder and
audit, and the `Plots.jl` recipes shipped with the package. It closes with practical
post-processing recipes: surface temperature and mass-loss rate, moving meshes, and
curves for comparison against cone-calorimeter or TGA data. The numerics that produce
these quantities are derived in the Technical Reference (energy assembly in Technical
Reference §7, the surface energy balance in §12, deactivation in §14, the conservation
ledgers and the audit in §16).

A note on coordinates that governs every array below: `z = 0` is the **bottom /
substrate** (the face tagged `:bottom` by default) and `z = L` is the **top / exposed
surface** (the face tagged `:top` by default). Heat enters from the top and the material
recedes downward. "Surface" means the faces of the tag `solution.surface`, `:top` unless
`solve` names another; "back face" the faces of `solution.back`, `:bottom` unless `solve`
names another (§9.2).

---

## 9.1 What `solve` returns

`solve(problem; ...) -> PyrolysisSolution`. The return type is an immutable struct defined
in `src/Outputs/solution.jl`. You never construct it yourself: after the integration,
`solve` reconstructs the fields at every saved time from the saved states (one residual
evaluation per saved state, under the deactivation mask of that time) and hands the
result back. On a mesh of two or three dimensions the series are recorded during the
integration and the fields kept as snapshots instead (§8.12).

The examples in this chapter use a 2 mm PMMA layer on 20 cells under 50 kW/m², on a
moving mesh with deactivation and a conservation recorder:

```julia
using Pyrolysis

pmma = Material(
    name = :PMMA,
    components = (
        SolidComponent(:virgin, ρ = 1190.0, φ=.3, c = 1420.0, k = 0.19, ε = 0.95, λ = 1e-6),
        GaseousComponent(:MMA, M = 0.100, c = 1500.0, k = 0.02,),
    ),
    reactions = (Reaction(:decomposition, 1 => 2, A = 8.5e12, E = 188e3, h = 870e3),),
)
problem = PyrolysisProblem(
    mesh = uniform_mesh(2e-3, 20),
    material = pmma,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(50e3) + RadiativeBC(ε = 0.95, T_inf = 300.0) +
                  ConvectiveBC(h = 10.0, T_inf = 300.0),
            bottom = AdiabaticBC(),
        ),
        mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
    ),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1190.0, z -> 0.0],
    tspan = (0.0, 300.0),
    output_times = collect(0.0:2.0:300.0),
)

recorder = ConservationRecorder()
solution = solve(problem; use_ale = true, deactivation = true,
                 radiation_model = SURFACE_ABSORPTION, callback = recorder)
```

Its summary, printed at the REPL:

```julia
solution
# PyrolysisSolution(:Terminated, outcome :min_thickness, 55 saved times, 12.774 s)

display(solution)
# PyrolysisSolution
#   Return code: Terminated
#   Outcome: min_thickness
#   Saved times: 55
#   Time range: [0.0, 107.92160864026599] s
#   Live cells: 1 of 20
#   Invocations: 1
#   Accepted steps: 325
#   Solve time: 12.774 s
```

The layer burned through in about 108 s: one deactivation invocation removed 19 of the 20
cells together, and the thickness stop ended the solve when the last cell thinned below
the default `min_thickness`. The solve time depends on the machine.

`PyrolysisProblem`, `PyrolysisSolution`, `solve`, every accessor of §9.4 and the
conservation recorder and audit of §9.8 are exported by `using Pyrolysis`.

### On a mesh of two or three dimensions

The solution of a solve on a mesh of two or three dimensions is the same
`PyrolysisSolution`. Its series (`t`, `surface_T`, `mass_loss_rate`, the per-tag
series of §9.2, `extras`) are at the output times; its line-shaped fields `T`, `ξ`, `m`,
`z`, `correction_velocity` and `cell_centers` are empty, and the states are kept in
`solution.snapshots`, read through `snapshot(solution, k)` at
`snapshot_times(solution)` (§8.12, §9.4). The columns of a moving mesh are
`solution.columns` (§9.7). `probes = (name = point, …)` names points of
the reference mesh, each `D` coordinates [m] (`(r, z)` of the section on a meridian
section): each is located once in the cell that
holds it (a point in no cell is refused), and `solution.probes[name]` records that
cell's temperature and concentrations at every output time, with the `point`, the
`cell` and the point's local `coordinates` in it. On a fixed mesh and under the closures,
which move the mesh with the solid, the cell holds the same material throughout, so a
probe follows it; under a prescribed mesh velocity, which moves the mesh over a solid at
rest, `probes` is refused.

A 2 cm × 1 cm inert slab on 20 × 10 cells, heated over the left half of its top:

```julia
using Pyrolysis

slab = Material(
    name = :inert,
    components = (SolidComponent(:solid, ρ = 800.0, c = 1200.0, k = 0.2, ε = 0.9),),
)
problem = PyrolysisProblem(
    mesh = box_mesh(range(0.0, 0.02; length = 21), range(0.0, 0.01; length = 11)),
    material = slab,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = HeatFluxBC(AtFace((x, t) -> x[1] < 0.01 ? 2e4 : 0.0)),
            bottom = AdiabaticBC(),
            left = AdiabaticBC(),
            right = AdiabaticBC(),
        ),
    ),
    T_initial = x -> 300.0,
    ξ_initial = [x -> 800.0],
    tspan = (0.0, 60.0),
    output_times = collect(0.0:5.0:60.0),
)
sol = solve(problem; probes = (heated = (0.0055, 0.0095), unheated = (0.0155, 0.0095)))

sol.probes[:heated].T              # the temperature of the probe's cell at each output time [K]
sol.boundary_T[:top]               # the top's area-weighted surface temperature [K]
sol.boundary_area[:top]            # the top's area for the mesh's depth, 1 m by default [m²]
sol.boundary_heat_flux[:top].net   # its area-weighted applied flux [W/m²]

k = length(snapshot_times(sol))    # the last snapshot, at 60 s
s = snapshot(sol, k)               # (; t, T, ξ, m, x, cell_centers, active, P, φ, p, cross_section)
probe(sol, :T, (0.0105, 0.0095); snapshot = k)                      # the cell's temperature
probe(sol, :T, (0.0105, 0.0095); snapshot = k, interpolate = true)  # with its gradient
lp = line_profile(sol, :T, (0.0, 0.0095), (0.02, 0.0095); n = 41, snapshot = k)
lp.distance, lp.values             # along the segment [m], the temperatures [K]
d = boundary_distribution(sol, :top; snapshot = k)
d.center, d.T, d.heat_flux         # per face of the top: centre, surface temperature, applied flux
lines = contour(sol, :T, 320.0; snapshot = k)   # the 320 K isotherm, as polylines [m]
```

With `WriteVTK` loaded, `write_vtk(sol, "out/slab")` writes the same snapshots for
ParaView (§11.6).

The slab holds no gas, so its snapshots' pore pressure `P`, porosity `φ` and partial
pressures `p` are `NaN` in every cell. A solve that moves gas on a mesh of two or
three dimensions keeps the same outputs, its pore state among them: each snapshot's `P`
[Pa], `φ` and `p` [Pa] (§9.4), which `probe` and `line_profile` read as `:P`, `:φ`, `:p`
or `:pj`, `contour` as `:P`, `:φ` or `:pj`, and `write_vtk` as `:P`, `:φ` and `:p`;
every tag's outflow and exchange series, the sides' as the top's (§9.2,
`get_boundary_exchange`); the species ledger of `gas_species_audit` (§9.8); and in
`solution.gas` the smallest and the largest pore pressure, the K-orthogonality defect and
the dropped conductance at each saved time (§9.3). Its
`solution.gas` arrays per cell and per face are empty, as are `T`, `ξ` and `m`.

---

## 9.2 Core fields

Every field is present after every solve. The time-indexed arrays are filled at every
saved time (`solution.t`), so an index `i` into the time vector selects a consistent
snapshot across all of them; on a mesh of two or three dimensions the arrays shaped by
cells and nodes are empty and the fields are those of `solution.snapshots` (§9.1).
`n_t` is the number of saved times, `NC` the number of components.

| Field | Type | Shape | Meaning / units |
|---|---|---|---|
| `problem` | `PyrolysisProblem` | — | The problem that was solved; its mesh is the mesh you built, unchanged |
| `t` | `Vector{Float64}` | `(n_t,)` | Saved times [s] |
| `T` | `Matrix{Float64}` | `(n_cells, n_t)`; empty on more dimensions | Cell temperatures [K]; `NaN` in a deactivated cell |
| `ξ` | `Array{Float64,3}` | `(NC, n_cells, n_t)`; empty on more dimensions | Concentrations `ξ_j` [kg·m⁻³]; `NaN` in a deactivated cell |
| `m` | `Array{Float64,3}` | `(NC, n_cells, n_t)`; empty on more dimensions | Component masses per cell [kg]; zero in a deactivated cell |
| `z` | `Matrix{Float64}` | `(n_nodes, n_t)`; `0×0` on a fixed mesh and on more dimensions | Node positions [m]; on a line, `NaN` beyond the outermost live node |
| `correction_velocity` | `Matrix{Float64}` | `(n_nodes, n_t)`; `0×0` on a fixed mesh and on more dimensions | Node corrections `c = w − v_s`, the mesh velocity relative to the solid's [m/s]; zero without a correction; on a line, `NaN` beyond the outermost live node |
| `cell_centers` | `Matrix{Float64}` | `(n_cells, n_t)`; empty on more dimensions | Cell-centre positions [m]; `NaN` in a deactivated cell |
| `columns` | NamedTuple | `(; base, thickness)`, `(n_lines, D)` and `(n_lines, n_t)`; empty on a line, on a fixed mesh and on a mesh that declares no columns | Per line of nodes along the columns of a moving mesh of two or three dimensions, the reference coordinates of the node it starts from and its length along its column at every saved time [m] (§9.7) |
| `boundary_T` | `Dict{Symbol,Vector{Float64}}` | per tag, `(n_t,)` | Area-weighted surface temperature of each boundary tag's faces [K]; after cells beyond a tag's faces are deactivated, of the face bounding the live cells on that side; on the axis of a meridian section, whose faces have no area, the plain mean of the temperatures of the cells on the axis |
| `surface_T` | `Vector{Float64}` | `(n_t,)` | Surface temperature of the surface faces, `T_s` [K]; `NaN` without a surface |
| `mass_loss_rate` | `Vector{Float64}` | `(n_t,)` | Mass leaving through the boundary tags `outflow` names (every boundary tag by default), per unit current area of the surface faces [kg·m⁻²·s⁻¹], the cross-section measure cancelling; `NaN` without a surface |
| `boundary_mass_flux` | `Dict{Symbol,Vector{Float64}}` | per tag, `(n_t,)` | Outward mass flux of every component summed, area-weighted over the tag's faces [kg·m⁻²·s⁻¹] |
| `boundary_blowing_ratio` | `Dict{Symbol,Vector{Float64}}` | per tag, `(n_t,)` | Area-weighted ratio `h/h₀` the tag's convective condition applied (1 without outflow or without a blowing model) |
| `boundary_area` | `Dict{Symbol,Vector{Float64}}` | per tag, `(n_t,)` | Current area of the tag's live faces [m²; for the mesh's cross-section measure on a mesh of two dimensions: chord or edge length times the depth on a planar mesh, the surface of revolution within the wedge on a meridian section, zero on `:axis`], zero once no live cell borders it; the per-tag means are means over it |
| `boundary_heat_flux` | `Dict{Symbol,NamedTuple}` | per tag, `(; net, absorbed, reradiation, convection, conduction)`, each `(n_t,)` | The tag's heat-flux decomposition, area-weighted over its faces, as the surface's `extras` define it [W·m⁻²] |
| `boundary_outflow` | `Dict{Symbol,Vector{Float64}}` | per tag, `(n_t,)` | Mass leaving through the tag's live faces [kg·s⁻¹; for the mesh's cross-section measure on a mesh of two dimensions, the wedge's on a meridian section], the integral of `boundary_mass_flux` |
| `boundary_position` | `Dict{Symbol,NamedTuple}` | per tag, `(; mean, min, max)`, each `(n_t,)` | Area-weighted mean, least and greatest signed coordinate `x_f·n̄` of the tag's live face centres along `n̄`, its area-weighted mean outward normal at the reference positions [m]: on a meridian section the radius of a side, the height of an end and `-0.0` on `:axis`; `NaN` for a tag whose faces close on themselves, such as the circles of a full annulus |
| `surface`, `back` | `Symbol` or `nothing` | — | The boundary tags whose faces the surface and the back series read; `nothing` for none |
| `extras` | `SolutionExtras` | — | Secondary series (§9.3) |
| `gas` | `GasDiagnostics` | — | The saved pore states (per species, cell and time: porosity, pressures, compositions, the faces' Péclet numbers), the assembled boundary exchange per tag (`get_boundary_exchange`), and the extremes of the pore pressure, the K-orthogonality defect and the dropped conductance at each saved time (§9.3); on more dimensions the cell and face arrays are empty, the per-tag exchange and the four series remain, and the pore state is the snapshots' (§9.4) |
| `snapshots` | `SnapshotStore` or `nothing` | — | On a mesh of two or three dimensions the kept states (§8.12, §9.4); `nothing` on a line |
| `probes` | `Dict{Symbol,NamedTuple}` | per name, `(; point, cell, coordinates, T, ξ)`; `T` `(n_t,)`, `ξ` `(NC, n_t)` | The probes of `solve` (§9.1); empty on a line |
| `events` | `Vector{DeactivationEvent}` | — | The deactivation events, in order (§9.3) |
| `outcome` | `Symbol` | — | `:none` unless an event ended the solve, with `retcode` `:Terminated` (`:burned_out`, `:interior`, `:min_thickness`, `:matrix_exhausted`, `:unsupported_endpoint_occupancy`; on a moving mesh of two or three dimensions `:invalid_cell`, a live cell about to fold; on a mesh of two or three dimensions with gas transport `:misaligned`, its two-point flux past a limit; §15.1.1), or the domain test was rejecting a cell when the integrator stopped (`:pore_closure`, `:negative_gas_pressure`, `:negative_surface_pressure`, `:invalid_cell`; §8.3) |
| `retcode` | `Symbol` | — | The integrator's return code |
| `solve_time` | `Float64` | — | Wall time of the solve [s] |
| `statistics` | `SolverStatistics` | — | The solver's counters (§9.3) |
| `raw_solution` | ODE solution | — | The integrator's solution: the raw states and the interpolant; on more dimensions the state the solve ended on |
| `definition` | `ResidualDefinition` | — | The definition of the solve, through which `solution(t)` reconstructs the fields |
| `deactivation` | `CellDeactivation` or `nothing` | — | The deactivation state of the solve, whose tables `solution(t)` replays |

A few points worth internalizing:

- **`T`, `ξ` and `m` are cell-centred.** Row `j` is cell `j`, counting from the bottom
  (`z = 0`) toward the top (`z = L`), so `solution.T[1, i]` is the cell at the substrate.
  The cell at the exposed surface is the outermost live one,
  `solution.T[solution.extras.live_cells[i], i]`; while every cell is live that is
  `solution.T[end, i]`. The *surface* temperature on the exposed face, as opposed to the
  adjacent cell centre, is the separately solved `solution.surface_T[i]` (§9.4).

- **`ξ` and `m` are component-major in their first index.** `solution.ξ[k, j, i]` is the
  concentration of component `k` in cell `j` at saved time `i`, in the order you listed the
  components in the `Material` constructor. These are *mass concentrations*
  `ξ_j = Y_j ρ` in kg·m⁻³, not mass fractions (Technical Reference §3, §4). The masses
  `m = ξ V` are the solver's states, per cell, for the mesh's cross-section measure
  (§6.4.1): 1 m² by default for a planar line, so then they are also per unit area; the
  depth, 1 m by default, of a planar mesh of two dimensions; the wedge angle, the full
  turn by default, of a meridian section, whose cells' masses are those of their rings.

- **`z` is empty on a fixed mesh.** Without `use_ale = true` no node moves and
  `solution.z` is a `0×0` matrix; `solution.cell_centers` gives the cell centres on
  either mesh.

- **Deactivated cells read `NaN`.** With `deactivation = true`, a deactivated cell reads
  `NaN` in `T`, `ξ` and `cell_centers` from the time it goes, and the nodes beyond the
  outermost live node read `NaN` in `z` and `correction_velocity`;
  `extras.live_cells` gives the live count (§9.7, Chapter 10).

- **`retcode` and `outcome` together say how the solve ended** (§8.14); `succeeded` and
  `completed` (§9.4) combine them.

- **The surface and the back are tags.** The surface series (`surface_T`,
  `mass_loss_rate`, and in `extras` the surface heat-flux decomposition, the surface blowing
  diagnostics, `surface_emissivity`, `surface_conductivity`, `surface_mass_flux`, and the
  area that normalises `MLR_gauge`, `total_mass`, `gas_generation_rate`,
  `evaporation_rate` and `condensation_rate`) read the faces of the tag `solution.surface`;
  the back series (`back_temperature`, `back_heat_flux`) those of `solution.back`. `solve`
  and `integrate` take them as the keywords `surface` and `back`, by default `:top` and
  `:bottom` where the mesh has them and `nothing` where it does not (a polar mesh has
  neither: name its surface, `surface = :outer`); the surface series of a solution without
  a surface read `NaN`. On a meridian section `surface = :axis` is refused, the surface
  series dividing by the surface's area, zero on the axis, and `back = :axis` is
  accepted, its series the plain means of the axis faces. The keywords change nothing in
  the solve: on a
  line heated at both ends, tagged `:front` and `:rear`,

  ```julia
  sol = solve(problem; surface = :front, back = :rear)
  sol.surface_T == sol.boundary_T[:front]               # true
  sol.extras.back_temperature == sol.boundary_T[:rear]  # true
  ```

  and solving again with `surface = :rear, back = :front` swaps the series and leaves
  `sol.T` as it was. `boundary_T`, `boundary_mass_flux`, `boundary_blowing_ratio` and the
  four series below hold every tag whatever the two keywords name.

- **Every boundary tag has its area, heat flux, outflow and position.**
  `boundary_area[tag]` is the current area of the tag's live faces, over which every
  per-tag mean (`boundary_T`, `boundary_mass_flux`, `boundary_blowing_ratio`,
  `boundary_heat_flux`, `gas.boundary[tag]`) is taken, so a mean's integral over the tag
  is the product. `boundary_heat_flux[tag]` decomposes the tag's condition as `extras`
  decomposes the surface's (§9.3); `extras.surface_heat_flux_*` and `back_heat_flux` are
  the surface's and the back's entries. `boundary_outflow[tag]` is the tag's outward mass
  flow [kg/s]: `mass_loss_rate` divides the sum over the tags `solve`'s `outflow` names
  (every boundary tag by default) by the current area of the surface faces, and
  `extras.mass_outflow` counts every tag. `boundary_position[tag]` follows the tag along
  its mean outward normal at the start, signed (a line's back at the origin reads
  `-0.0`): on a moving mesh `boundary_position[:top].mean[1] - boundary_position[:top].mean[end]`
  is the top's recession. On a mesh of two dimensions areas and flows are those of the
  mesh's cross-section measure (§6.4.2): on a planar mesh of its depth, on a meridian
  section an area is that of the tag's surface of revolution within the wedge and a flow
  the wedge's. The axis of a meridian section reports an area of zero, a `boundary_T` that
  is the plain mean of the temperatures of the cells on the axis (each at its centre, half
  a cell from the axis), and a position of `-0.0`. On a mesh of more than one
  dimension gas leaves through the faces of every tag whose mass condition passes it,
  the sides as the top (§5.3), whether the mesh is fixed or moves with the solid under the
  column closure, where nothing but gas crosses a boundary (§6.8.4). Under a prescribed mesh
  velocity the inventories cross the faces the mesh moves over.

- **The face temperature of an adiabatic face is the one through which its cell conducts
  nothing.** `boundary_T` and `boundary_distribution` report, at an adiabatic face and
  at a face of a symmetry tag, the temperature at which the flux the face conducts into
  its cell, the part read with the cell's gradient included (§6.8.5), is zero. On a
  line, and on the two-point path of a fixed mesh aligned with the transport (§11.2.1),
  where no face reads the cell's gradient, that is the temperature of its cell.

- **On a line the outermost live node is that of its last face.** `z`,
  `correction_velocity` and `extras.thickness_history` read the nodes in order, from the
  first node to the live node of the line's last face, the face at its last node, whatever
  its tag. On a moving mesh of more dimensions that declares its columns
  `thickness_history` is the mean of their thicknesses, and on every other mesh of more
  dimensions `NaN` (§9.7).

### Direct field access and accessors

The fields are part of the solution's fixed schema, so reading them directly is always
safe:

```julia
times      = solution.t                 # Vector{Float64}
T_field    = solution.T                 # (n_cells, n_t)
T_at_t5    = solution.T[:, 5]           # profile at saved time index 5
T_surface  = solution.surface_T         # Vector{Float64}
mlr        = solution.mass_loss_rate    # Vector{Float64}
xi_virgin  = solution.ξ[1, :, end]      # component 1 profile at the last saved time
```

The accessor functions of §9.4 add the reconstruction between saved times and what a
field alone does not say.

---

## 9.3 The `extras` series, the events and the statistics

`solution.extras` is a `SolutionExtras`, a typed NamedTuple whose keys are always all
present. Each series holds one value per saved time, indexed like the core fields, unless
noted. Quantities of the surface faces (the tag `solution.surface`) or the back faces
(`solution.back`) are `NaN` without such a tag, or once no live cell borders it (after a
complete burnout, for example). Per-area quantities divide by the current area of the faces
they name unless noted; means over faces are area-weighted (plain means where the faces'
area is zero), and on a mesh of two dimensions areas, masses and energies are those of the
mesh's cross-section measure (§6.4.2): on a meridian section the areas of surfaces of
revolution and the totals of the wedge, the per-area quantities per m² of the faces they
name, the wedge angle cancelling.

| `extras` key | Units | Meaning |
|---|---|---|
| `gas_generation_rate` | kg·m⁻²·s⁻¹ | Gas the reactions and phase changes of the live cells produce, net, per unit initial area of the surface faces |
| `evaporation_rate`, `condensation_rate` | kg·m⁻²·s⁻¹ | Gross exchange of the phase changes of the live cells (§4.14): the liquid that becomes vapour and the vapour that condenses, each non-negative, per unit initial area of the surface faces; their difference is the vapour's net production. Zero for a material without phase changes |
| `back_temperature` | K | Temperature of the back faces (`== boundary_T[solution.back]`) |
| `total_mass` | kg·m⁻² | The summed component masses, per unit initial area of the surface faces |
| `thickness_history` | m | On a line, the distance from the first node to the outermost live node; on a moving mesh of more dimensions that declares its columns, the mean of their thicknesses, each weighted by the part of the base it stands on (§9.7); `NaN` on every other mesh |
| `min_cell_thickness` | m | Smallest extent of a live cell (its mean chord along an axis, §8.3; on a meridian section a length of the section); on a line the thickness of the thinnest live cell |
| `surface_mass_flux` | kg·m⁻²·s⁻¹ | Outward mass flux of the surface faces only (cf. `mass_loss_rate`) |
| `surface_heat_flux_net` | W·m⁻² | Heat flux the surface condition applies at the face, positive into the domain (under a prescribed temperature, the conducted flux); under `RADIATIVE_TRANSFER` radiation crosses the face through the radiation rows and is not part of it |
| `surface_heat_flux_absorbed` | W·m⁻² | Incident radiation absorbed at the face (zero under `RADIATIVE_TRANSFER`) |
| `surface_heat_flux_reradiation` | W·m⁻² | Re-radiative loss, positive leaving (zero under `RADIATIVE_TRANSFER`) |
| `surface_heat_flux_convection` | W·m⁻² | Convective loss, positive leaving |
| `surface_heat_flux_conduction` | W·m⁻² | Flux conducted from the surface faces into their cells, `k (T_s − T_cell)/d` |
| `surface_blowing_ratio`, `surface_pooling_factor`, `surface_face_fraction`, `surface_face_buoyancy` | – | Blowing diagnostics of the surface balance, area-weighted over the surface faces (1, 1, 0 and 1 without outflow or without a blowing model; §5.2.3) |
| `radiation_absorbed` | W·m⁻² | Radiation crossing the exposed face inward: the diffuse radiation arriving at the face times its cell's `ε_eff`, plus every beam entering; zero unless `radiation_model = RADIATIVE_TRANSFER` |
| `radiation_emitted` | W·m⁻² | Radiation crossing the exposed face outward; zero unless `RADIATIVE_TRANSFER` |
| `radiation_back` | W·m⁻² | Net radiation leaving through the back face, zero at a mirror; zero unless `RADIATIVE_TRANSFER` |
| `surface_emissivity` | – | Emissivity of the cell under each surface face, area-weighted over the faces (under `RADIATIVE_TRANSFER` the exposed face's transmissivity, both ways) |
| `surface_conductivity` | W·m⁻¹·K⁻¹ | Conductivity normal to each surface face with which it conducts into its cell, area-weighted over the faces (on a mesh of more dimensions `n·K·n`, `K` the cell's conductivity tensor at the face, formed in the frame of the face under an orientation, §6.8.5) |
| `back_heat_flux` | W·m⁻² | Heat flux the back condition applies, positive into the domain |
| `MLR_gauge` | kg·m⁻²·s⁻¹ | Mass-loss rate per unit initial area of the surface faces (cone gauge convention) |
| `cross_section_area_history` | m², m, sr or rad | The mesh's cross-section measure in force (§6.4.1): a line's face area [m²], axial length [m] or solid angle [sr]; a planar mesh's depth [m] (1 for hexahedra); a meridian section's wedge angle [rad]. A lateral-shrinkage law alone varies it: a line's area follows the law and a planar section's depth its square root; a meridian section's wedge angle stays constant, the radii carrying the law (§7.6.2) |
| `live_cells` | – | Number of live cells |
| `deactivation_times` | s | Time of every deactivation, one entry per deactivated cell, in order; not indexed by saved time |
| `live_mass` | kg | Mass of the live cells |
| `live_energy` | J | Energy of the live cells (§9.8) |
| `mass_outflow` | kg·s⁻¹ | Mass outflow of the live region through its boundary faces, every tag included whatever `outflow` names |
| `energy_rate` | W | Enthalpy rate of the live region (§9.8) |
| `regularized_gradients` | – | Number of live cells whose conduction gradient is a regularized fit, not an exact one (meshes of more dimensions; 0 on a line and on the two-point path of §11.2.1, which fits no gradient); the mirror datum of a symmetry or axis face (§5.1.1) counts in a fit, so a cell of a column one cell wide that such a face closes is not regularized |
| `gradient_support` | – | Smallest normalized determinant of the live cells' gradient fits, 1 for neighbours spread evenly over every direction (meshes of more dimensions; NaN on a line and on the two-point path) |
| `row_tilt` | rad | Largest angle between a face across the columns (one between two cells of a column, or ending one) and its direction at the start, on a moving mesh of more dimensions that declares its columns; `NaN` on every other mesh |
| `row_alternation` | – | How far the rows alternate from one column to the next, as a slope: the slope of rows that zigzag from each column to the next, and zero to round-off on rows that tilt evenly, hump, bend once, or rise over two columns and fall over the next two; on a moving mesh of two dimensions that declares its columns, with gas transport or without; `NaN` on every other mesh |
| `corner_fraction` | – | Smallest corner fraction of a live cell, the least Jacobian determinant of its map at a corner over their mean (§6.8.4), on a moving mesh of more dimensions; `NaN` on a line and on a fixed mesh |

For a top condition of incident radiation, re-radiation and convection, the surface
decomposition closes as `net = absorbed − reradiation − convection`, and the surface
balance makes `net` equal `surface_heat_flux_conduction` at convergence. Under
`RADIATIVE_TRANSFER`, `radiation_absorbed − radiation_emitted − radiation_back` is the
radiation the live cells take in, per unit area, at every saved time.

```julia
gen_rate  = solution.extras.gas_generation_rate    # kg/(m²·s)
T_back    = solution.extras.back_temperature       # K
mass_m2   = solution.extras.total_mass             # kg/m²
thickness = solution.extras.thickness_history      # m
q_net     = solution.extras.surface_heat_flux_net  # W/m²
```

For a wet material, the share of the evaporated water that condenses again is the
ratio of the two gross series integrated over the saved times (its resolution is the
save interval's); `examples/07_douglas_fir_cone.jl` reports it:

```julia
t    = solution.t
trap(y) = sum((t[k+1] - t[k]) * (y[k] + y[k+1]) / 2 for k in 1:length(t)-1)
evaporated = trap(solution.extras.evaporation_rate)     # kg/m²
condensed  = trap(solution.extras.condensation_rate)    # kg/m²
condensed / evaporated
```

Mind the meaning of `solution.extras.gas_generation_rate`: it is the *volumetric*
production of the live cells, **not** the mass-loss rate through the surface. The mass
leaving the sample is `solution.mass_loss_rate` (per
current area) and `extras.MLR_gauge` (per initial area); §9.5 says which to use.

`solution.gas` holds four series of the same kind, one value per saved time, on every
mesh:

| `gas` key | Units | Meaning |
|---|---|---|
| `pressure_min`, `pressure_max` | Pa | Smallest and largest pore pressure of the live cells; `NaN` for a material without gas |
| `orthogonality` | rad | The K-orthogonality defect of the gas transport: over the faces that carry gas (the interior faces between live cells, a sealed one excepted, and the boundary faces under an `AmbientGasBC`, a `ConvectivePressureBC` or a `NeumannPressureBC`), the largest angle between the direction in which a cell's transport coefficients carry gas through a face (`C n`, with `C` each tensor the transport law reads, of the Darcy mobility and of the wall transfer, formed in the frame of the face, §6.8.5) and the line its two-point flux is taken along, between the two cell centres or between the cell centre and the face centre; 0 on a line with gas transport, `NaN` where no gas moves |
| `dropped_conductance` | – | Over the same faces, the largest share of a face's gas conductance along the grain that its two-point flux leaves out, the part a pressure gradient along the face would drive (Technical Reference §13.6.1); without an orientation, the tangent of the angle between the face's normal and that line. It is reported on a fixed mesh as on a moving one; 0 on a line with gas transport, `NaN` where no gas moves |

Without an orientation, or where the material's transport laws are the same along every
axis, `C n` lies along the normal and the defect is the angle between each face's normal
and that line, a property of the mesh. `setup` refuses a problem whose defect at the start
lies above 1° (§15.2.3). On a fixed mesh, where the direction of `C n` at some face depends on
the ratio of the coefficients along axes of different transport laws (a frame that turns such
axes off the face normals), the defect changes with the state, and the solve ends at the first
accepted step past 1° with outcome `:misaligned` (§15.1.1). On a moving mesh of two dimensions
the defect grows with the tilt of the rows and no stop reads it: the solve ends with that outcome
where the dropped conductance passes 0.3 or the rows alternate from one column to the next by
a slope above 0.2, and neither limit bounds the flux's error (§6.8.4). On a fixed mesh the
dropped conductance is reported with no stop reading it.

### The deactivation events

`solution.events` lists one `DeactivationEvent` per deactivated cell, in order (the type
is reachable through `Pyrolysis.Internal`). Its fields:

| Field | Meaning |
|---|---|
| `t` | Time of the event [s] |
| `invocation` | The deactivation callback's invocation it belongs to, numbered from one over the solve and shared by every cell one invocation deactivates |
| `cell` | The deactivated cell, numbered on the initial mesh |
| `receiver` | The live cell that took its inventories, numbered on the initial mesh (zero when none was left, the inventories then lost) |
| `fraction` | The cell's condensed mass as a fraction of its initial condensed mass when it went |
| `rows` | The state rows masked, the outermost slots once the live cells have moved down |
| `created_volume` | Volume the merge created to keep the pore space [m³] |
| `lost_mass` | Masses lost per component [kg] (the vented gas on a fixed mesh) |
| `lost_enthalpy` | Sensible enthalpy lost [J] |
| `regularization` | Caloric regularization the cells held that the receiver does not [J] |
| `origin` | The initial cell in each slot after the event |
| `reference_updates` | Each a reaction, an initial cell and the lineage reference a receiver with none took |
| `interior` | Whether live cells lay outward of the dead cell (§10.7) |

A merge of several cells into one receiver records one event per dead cell, the outermost
first; the merge's created volume, losses, regularization and reference updates are written
to that first event, so the sums over the events are the merges'. In the example of §9.1 the 19 events
share invocation 1:

```julia
length(solution.events)                    # 19
solution.statistics.invocations            # 1
unique(e.invocation for e in solution.events)
```

### The solver statistics

`solution.statistics` is a `SolverStatistics` with the fields `accepted`, `rejected`
(steps), `rhs_evaluations` (the residuals that ran for the integrator, its time
derivative and the domain test), `jacobians`, `linear_solves`, `nonlinear_failures`,
`domain_rejections` (proposals the domain test rejected), `transport_rejections`
(evaluations of the residual and of its Jacobian in which a face's transport solve
failed, §5.5), `pressure_error_evaluations` (the error tests that weighed the pore
pressure, §7.5.2; zero without gas), `largest_constraint_residual`
(the largest scaled algebraic-row residual of the accepted states, one or below passing;
zero for a fixed-step solve), `invocations` (deactivation invocations that deactivated
cells), and two counts of the split linear solve (`SplitUMFPACK`, §11.4), zero under any
other: `linear_products`, the products with the integrator's matrix `W` its solves took,
each iteration's and the one by which a solve checks its solution, and
`whole_factorizations`, the matrices `W` it factored whole, its iteration not having
served. §8.3 explains the domain test behind two of them.

---

## 9.4 Accessor functions and reconstruction

All accessors are exported by `using Pyrolysis`:

| Function | Returns |
|---|---|
| `get_profile(sol, field, i)` | One field at saved time `i` (a line) |
| `sol(t)` | The fields reconstructed at any time `t` (a line) |
| `snapshot(sol, k)`, `snapshot_times(sol)` | The fields of snapshot `k`; the snapshots' times (on a line, the saved times) |
| `probe(sol, field, point; snapshot, interpolate = false)` | A field at a point of the reference mesh (two or three dimensions) |
| `line_profile(sol, field, a, b; n = 50, snapshot, interpolate = false)` | A field at points along a segment (two or three dimensions) |
| `boundary_distribution(sol, tag; snapshot)` | Per live face of a tag: its centre, area, surface temperature, heat and mass flux (two or three dimensions) |
| `contour(sol, field, level; snapshot)` | A level set of a cell field, as polylines (two dimensions) |
| `open_snapshots(path, cp)`, `snapshot(store, cp, k)` | The snapshots a file holds, and their fields, without a solution (§8.12) |
| `interior_events(sol)` | The events whose cell left from under spent cells (§10.7) |
| `succeeded(sol)`, `completed(sol)` | How the solve ended |
| `conservation_audit(sol[, recorder])` | The mass and energy closures (§9.8) |
| `get_gas_composition(sol; basis = :mole)` | The gas fractions in `sol.gas.species` order, by `:mole` or `:mass` |
| `get_boundary_exchange(sol, tag)` | The assembled species and energy exchange of a boundary at each saved time |
| `gas_species_audit(sol[, recorder])` | The species-resolved mass ledger |

### `get_profile(solution, field, i)`

Pulls a single field at one saved time index. `field` is `:T` (the cell temperatures),
`:ξ` (the concentrations, `NC × n_cells`) or `:ξj` / `:xij` for component `j`, `:m` (the
component masses, `NC × n_cells`) or `:mj`, or `:z` (the node positions; on a fixed mesh
the mesh's). Deactivated cells are `NaN`, the masses included, and so are the nodes beyond
the outermost live one. Any other symbol raises an `ArgumentError`. It reads a line's
fields: on a mesh of more dimensions it is refused, the message pointing to `snapshot`,
`probe` and `line_profile`.

```julia
T_prof   = get_profile(solution, :T, 10)     # == solution.T[:, 10]
xi_all   = get_profile(solution, :ξ, 10)     # == solution.ξ[:, :, 10]   (NC × n_cells)
xi_gas   = get_profile(solution, :ξ2, 10)    # == solution.ξ[2, :, 10]
m_virgin = get_profile(solution, :m1, 10)    # component-1 masses [kg], NaN where dead
z_nodes  = get_profile(solution, :z, 10)     # node positions [m]
```

`i` is an index into `solution.t`, not a time in seconds. To find the index nearest a
target time, use `argmin(abs.(solution.t .- t_target))`.

### `solution(t)`

Returns the fields at an arbitrary time `t` within the solution's span, as one saved
time of the solution holds them: a NamedTuple `(; t, T, ξ, m, z, cell_centers)`. They are
reconstructed from the integrator's interpolant between the saved states, through the
same state mapping the solver uses, with the deactivation mask of the last event at or
before `t` applied; `z` is empty on a fixed mesh. At a saved time it returns exactly the
saved fields. Like `get_profile` it reads a line's fields and is refused on a mesh of more
dimensions, whose fields are those of the snapshots at their own times.

```julia
f = solution(42.7)
f.T                                    # cell temperatures at t = 42.7 s [K]
f.ξ[1, :]                              # component-1 concentrations [kg/m³]
f.z                                    # node positions [m] (moving mesh)
```

The interpolant between two saved states that a deactivation event separates is not the
trajectory, since the event changed the state inside that interval. A `t` strictly inside
such an interval is refused with an error naming the event:

```
ArgumentError: t = 0.125 lies between the saved states at 0.1 and 0.15 s, which the
deactivation of cell 12 at t = 0.14432365151720558 s (invocation 1) separates: the
interpolant there is not the trajectory
```

A `t` outside the span is refused as well. When you need values near an event, save at
the times you need (`output_times` or `saveat`, §8.12); every other interval interpolates
freely.

### Surface and back-face temperatures

The temperature of each boundary is solved at every saved time from that boundary's
surface energy balance: `solution.surface_T` for the surface, and `solution.boundary_T`
per tag for every boundary (`solution.boundary_T[solution.back] ==
solution.extras.back_temperature`). After surface cells are deactivated, `surface_T` is
the temperature of the face bounding the outermost live cell.

```julia
T_s_history    = solution.surface_T              # the surface, :top by default [K]
T_back_history = solution.boundary_T[:bottom]    # bottom face [K]
```

### `succeeded` and `completed`

`succeeded(solution)` is `true` when the solve finished: return code `:Success`, or
`:Terminated` by a complete burnout (outcome `:burned_out`) or the `min_thickness` stop
(outcome `:min_thickness`). An interior void (`:interior`), every other outcome of
`:Terminated` (§15.1.1), a `:Failure`, and a
termination by a callback of your own are not. `completed(solution)` is the strict test:
return code `:Success`, the end of the time span reached. The solve of §9.1 is
`succeeded` but not `completed`.

### Snapshots, probes, profiles, distributions and contours

On a mesh of two or three dimensions the fields are read from the snapshots (§8.12);
§9.1 has an example of each function.

- **`snapshot(sol, k)`** maps the kept state `k` through the state mapping to the
  NamedTuple `(; t, T, ξ, m, x, cell_centers, active, P, φ, p, cross_section)`: the time,
  the cell temperatures [K], the concentrations [kg/m³] and the component masses [kg, for the
  mesh's cross-section measure in two dimensions: those of the cells' rings within the
  wedge on a meridian section] (`NC × n_cells`), the node positions and the cell centres as
  `SVector`s [m], which cells are live, and the pore state the residual reads at that
  state: the pore pressure `P` [Pa], the porosity `φ` and the partial pressures `p` [Pa]
  (`NC × n_cells`, zero for a condensed component). `cross_section` is the mesh's
  cross-section measure at that state (`extras.cross_section_area_history`), on a planar
  section under a lateral shrinkage law the depth the law gives.
  `T`, `ξ`, `P`, `φ` and `p` are `NaN`
  in a cell that is not live, and `P`, `φ` and `p` in every cell of a material without
  gas; since `NaN == NaN` is false, compare two snapshots field by field with `isequal`.
  `snapshot_times(sol)` gives the times. On a line `snapshot(sol, k)` collects saved time
  `k`'s columns in the same tuple, the pore state from `sol.gas` (`pressure`, `porosity`,
  `partial_pressure`) and the measure from `extras`, and `snapshot_times(sol)` is `sol.t`.
- **`probe(sol, field, point; snapshot, interpolate = false)`** reads `field` (`:T`, `:ξ`
  or `:ξj`, `:m` or `:mj`, `:P`, `:φ`, `:p` or `:pj`) at `point`, `D` coordinates of the
  reference mesh, in snapshot `snapshot`; `:ξ`, `:m` and `:p` give a vector over the
  components, and `:P`, `:φ`, `:p` and `:pj` are `NaN` where the material holds no gas.
  The point is located once, by its cell and its local coordinates in it
  (Newton's method on the cell's map), and a point in no cell is refused. The value is
  the cell's; with `interpolate = true` it adds the cell's least-squares gradient over its
  live face neighbours' centres times the offset from the cell's centre to the point's
  position in the snapshot (its local coordinates mapped through the snapshot's nodes),
  exact for a linear field; where those centres do not span every direction (a column one
  cell wide) the value stays the cell's. The fit reads the neighbours' centres only, with
  no mirror datum (§5.1.1), so at a cell on the axis of a meridian section its radial
  gradient is one-sided. On a meridian section the point is `(r, z)`, a point of the
  section. On a moving mesh the point is a material point: its cell is located on the
  reference mesh.
- **`line_profile(sol, field, a, b; n = 50, snapshot, interpolate = false)`** probes `n`
  points evenly spaced from `a` to `b`, ends included, and returns `(; distance, points,
  values)`: the distance of each from `a` [m], the points, and the values (a vector, or
  for `:ξ`, `:m` and `:p` a matrix with one column per point).
- **`boundary_distribution(sol, tag; snapshot)`** evaluates the residual once at the
  snapshot's state and returns, per live face of `tag`, `(; t, faces, center, area, T,
  heat_flux, mass_flux)`: the snapshot's time, the faces, their centres [m] and areas [m²,
  for the mesh's cross-section measure in two dimensions: on a meridian section the
  surfaces of revolution within the wedge, zero on the axis], the surface temperature [K], the flux the
  condition applies, positive into the domain [W/m²], and the outward mass flux of every
  component summed [kg/(m²·s)]. Their area-weighted means are the tag's series at that time
  (`boundary_T`, `boundary_heat_flux`, `boundary_mass_flux`), and where the tag's faces have
  no area, as on the axis, their plain means.
- **`contour(sol, field, level; snapshot)`** is the level set `field = level` of a scalar
  cell field (`:T`, `:ξj`, `:mj`, `:P`, `:φ` or `:pj`) on a mesh of two dimensions, a
  vector of polylines of the snapshot's positions [m]. The field is carried to each node
  as the mean, over the
  live cells around it, of the cell's value plus its least-squares gradient times the
  offset to the node, so a linear field's node values are exact wherever those cells' fits
  span every direction; each quadrilateral is cut by marching squares, a saddle resolved by
  the cell's own value. A polyline is closed when its first and last points are the same.
  On a meridian section the polylines lie in the section, in `(r, z)`. A mesh of three
  dimensions is refused. Plots.jl exports a `contour` of its own: with
  both packages loaded, call this one `Pyrolysis.contour`.

`probe`, `line_profile`, `boundary_distribution` and `contour` refuse a line, whose fields
are `solution.T` and `get_profile`. A run that died
leaves its snapshot file: `store = open_snapshots(path, cp)` reads it for the problem set
up as the solve set it up (`cp = setup(problem; …)`), and `snapshot(store, cp, k)` gives the
fields of each whole record (§8.12).

---

## 9.5 Mass-loss rate (MLR) and gas generation

Three related but distinct quantities are available. Choosing correctly matters when the
cross section changes (a lateral-shrinkage law) or for cone-gauge comparison.

1. **`solution.mass_loss_rate`**: the mass leaving through every boundary face (or
   through the tags `solve`'s `outflow` names), per unit
   *current* area `A(t)` of the surface faces [kg·m⁻²·s⁻¹]. A tag other than the surface
   contributes only when its mass condition passes gas (the back face nothing under the
   default impermeable holder); the strictly surface-face flux is
   `solution.extras.surface_mass_flux`. With a constant cross section this is the MLR. On a
   line heated at both ends, both ends' outflow counts, per unit area of the one end the
   `surface` keyword names. On a mesh of two dimensions the open sides' outflow counts in
   the same way, per unit area of the surface faces, and `boundary_outflow` separates the
   tags (§9.2); the cross-section measure cancels from the rate: on a meridian section it
   is per m² of the surface of revolution of the surface faces, whatever the wedge angle.

2. **`solution.extras.MLR_gauge`**: the same mass per unit *initial* area `A₀`, the
   cone-calorimeter "gauge" convention: `MLR_gauge = mass_loss_rate · A(t)/A₀`. Under a
   lateral-shrinkage law this differs from the local MLR; with a constant area the two
   coincide. **For cone-calorimeter comparison, use `MLR_gauge`** (the lab measures mass
   per fixed sample-holder area).

3. **`solution.extras.gas_generation_rate`**: the gas the reactions of the live cells
   produce, per unit initial area [kg·m⁻²·s⁻¹]. This is the total gas being *created*, not
   the gas crossing the surface. It differs transiently from the surface flux because gas
   takes time to diffuse or flow out and can accumulate in the pore space. Use it to see
   where in the reaction the production peaks; use the surface quantities for what leaves
   the sample.

After a complete burnout no live cell borders the top, and the three read `NaN` from then
on; filter with `isfinite` before reducing.

```julia
times     = solution.t
mlr_local = solution.mass_loss_rate          # per A(t)
mlr_gauge = solution.extras.MLR_gauge        # per A₀ (cone convention)
gen_rate  = solution.extras.gas_generation_rate

# Peak MLR and the time it occurs:
i_peak   = argmax(x -> isfinite(mlr_gauge[x]) ? mlr_gauge[x] : -Inf, eachindex(mlr_gauge))
t_peak   = times[i_peak]
peak_mlr = mlr_gauge[i_peak]
```

### An HRR proxy

The package does not compute a heat-release rate: that requires a gas-phase combustion
model, which the condensed-phase solver omits (Technical Reference §1). The standard
*proxy* is the mass-loss rate scaled by an assumed effective heat of combustion `ΔH_c`:

```julia
ΔH_c      = 25e6                                 # J/kg, effective heat of combustion (assumed)
hrr_proxy = solution.extras.MLR_gauge .* ΔH_c    # W/m²
```

State this assumption plainly in any comparison; the proxy is only as good as `ΔH_c`.

For external-code curves, check whether the reported quantity is reaction
gas generation or boundary escape, whether stored gas is included, and
which area and units normalize the result. In the pinned Gpyro V2 source,
the pressure-enabled mass-loss output sums Darcy boundary flow; its
species-resolved form does not add a separate diffusive boundary flux.
Technical Reference §16.9 gives the output mappings. Use the corresponding
Pyrolysis.jl observable before calculating an error or fitting parameters.

---

## 9.6 Plotting with the `Plots.jl` recipes

The `PyrolysisPlotsExt` extension attaches a `Plots.jl` recipe for `PyrolysisSolution`. It
loads automatically when both `Pyrolysis` and `Plots` (or `RecipesBase`) are present in
your environment; no explicit `using PyrolysisPlotsExt` is needed. The recipe reads a
`kind` keyword to route to one of three plot types; the default is the
surface-temperature trace.

```julia
using Pyrolysis, Plots

plot(solution)                      # default: surface temperature vs time
plot(solution; kind = :surface_T)   # surface temperature vs time (explicit)
plot(solution; kind = :mlr)         # mass-loss rate vs time
plot(solution; kind = :heatmap)     # temperature field T(cell, t) as a heatmap
```

| `kind` | x | y | source field |
|---|---|---|---|
| `:surface_T` (default) | `t` [s] | surface T [K] | `sol.t`, `sol.surface_T` |
| `:mlr` | `t` [s] | MLR [kg·m⁻²·s⁻¹] | `sol.t`, `sol.mass_loss_rate` |
| `:heatmap` | `t` [s] | cell index (depth) | `sol.t`, `axes(sol.T, 1)`, `sol.T` |

Any other `kind` raises an `ArgumentError` listing the valid options.

Notes that follow from the recipe:

- The recipes read only `t`, `T`, `surface_T` and `mass_loss_rate`.
- `:mlr` plots `mass_loss_rate` (per current area). For the cone-gauge curve, plot
  `extras.MLR_gauge` yourself (§9.5).
- `:heatmap` puts the **cell index** on the y axis, not the physical depth; deactivated
  cells (`NaN`) are left blank. For a depth axis in metres, plot profiles against
  `solution.cell_centers` (below).
- On a mesh of two or three dimensions `:surface_T` and `:mlr` plot the series as on a
  line, and `:heatmap` is refused with an `ArgumentError`: plot the fields of
  `snapshot`, `probe`, `line_profile` or `contour` yourself (§9.4), or write them for
  ParaView with `write_vtk` (§11.6).

Because these are standard recipes, the usual `Plots.jl` attributes pass through:

```julia
plot(solution; kind = :mlr, label = "50 kW/m²", lw = 2, color = :firebrick)
plot!(solution2; kind = :mlr, label = "25 kW/m²")   # overlay a second run
savefig("mlr_comparison.png")
```

### Plotting depth profiles by hand

There is no built-in recipe for "temperature versus depth at a fixed time", but it takes
a few lines. `solution.cell_centers[:, i]` gives the cell centres at saved time
`i` on a fixed or a moving mesh, with `NaN` for deactivated cells, which `Plots` skips:

```julia
using Pyrolysis, Plots

plt = plot(xguide = "z [mm]", yguide = "T [K]", title = "Temperature profiles")
for t_target in (10.0, 30.0, 60.0)
    i = argmin(abs.(solution.t .- t_target))
    z = solution.cell_centers[:, i]     # cell centres at that time [m]
    plot!(plt, z .* 1e3, solution.T[:, i]; label = "t = $(solution.t[i]) s")
end
plt
```

To plot a species field instead, swap `solution.T[:, i]` for `solution.ξ[k, :, i]`
(component `k`).

---

## 9.7 Moving meshes: post-processing ALE solutions

When you solve with `use_ale = true`, the node positions are part of the state and the
mesh recedes or expands in time (Technical Reference §11). On a line this changes how you
read profiles:

- **`solution.z`** is `(n_nodes, n_t)`: the node positions in metres at each saved time,
  with `n_nodes = n_cells + 1`, `NaN` beyond the outermost live node.
- **`solution.cell_centers`** is `(n_cells, n_t)`, `NaN` in deactivated cells.
- **`solution.extras.thickness_history`** is the live thickness, from the first node to
  the outermost live node. On a fixed mesh it is the domain length until cells are
  deactivated, then the live span.
- **`solution.extras.min_cell_thickness`** is the thinnest live cell, and
  **`solution.correction_velocity`** the mesh's velocity relative to the solid at every
  node (zero without a correction; Chapter 10).
- With **deactivation** (`deactivation = true`) the live cell count drops over the run.
  The arrays keep the full cell count and the rows of deactivated cells read `NaN`.
  Filter `NaN` (`isfinite`) before reducing a moving-mesh profile.
- **`solution.extras.cross_section_area_history`** carries `A(t)` under a
  lateral-shrinkage law; otherwise it stays at `A₀`.

A depth profile at a fixed time uses the cell centres of that time:

```julia
using Pyrolysis, Plots

i = argmin(abs.(solution.t .- 30.0))         # nearest saved time to 30 s
z = solution.cell_centers[:, i]     # cell centres at this time [m]
T = solution.T[:, i]
live = isfinite.(T)                          # drop deactivated cells
plot(z[live] .* 1e3, T[live];
     xguide = "z [mm]", yguide = "T [K]", legend = false,
     title = "Temperature profile at t = $(round(solution.t[i], digits = 1)) s")
```

Surface recession over the whole run:

```julia
plot(solution.t, solution.extras.thickness_history .* 1e3;
     xguide = "time [s]", yguide = "thickness [mm]", legend = false,
     title = "Sample thinning")
```

To visualize the moving mesh itself, plot each node's trajectory (every column of
`solution.z` is the node set at one time):

```julia
plt = plot(xguide = "time [s]", yguide = "node position z [m]", legend = false)
for j in axes(solution.z, 1)
    plot!(plt, solution.t, solution.z[j, :])   # a node beyond the live mesh breaks off (NaN)
end
plt
```

On the deck of §9.1 the node trajectories show the equidistribution correction at work:
the nodes of the burning layer draw together evenly as it thins, and the layer leaves in
one deactivation invocation instead of cell by cell.

If the sample thins below `min_thickness`, or its last cell deactivates, the run ends
early with `solution.retcode == :Terminated` and `solution.outcome` set to
`:min_thickness` or `:burned_out`; `solution.t[end]` is then the burn-through time, not
`tspan[2]`, because the state a solve ends on is always saved.

### The columns and the rows of a moving mesh

On a moving mesh of two or three dimensions the node positions and the cell centres are
the snapshots' (`snapshot(solution, k).x` and `.cell_centers`, §9.4), `boundary_position`
follows each tag (§9.2), and the solution reports the shape of the mesh at every output
time. Where the mesh declares its columns (§6.8.1):

- **`solution.columns`** has one row per line of nodes along them: `columns.base`,
  `(n_lines, D)`, the reference coordinates of the node the line starts from [m], the one
  at rest where the closure holds one, and `columns.thickness`, `(n_lines, n_t)`, the
  chord from that node to the line's far one along the column's direction at the start
  [m], the length the thickness stop reads.
- **`solution.extras.thickness_history`** is the mean of those thicknesses, each weighted
  by the part of the base its line stands on (by equal shares of each face where the base
  has no area, the axis of a meridian section). Under the column closure it is the body's
  volume over its base on a slab and on a meridian section whose columns run along the
  axis; under the potential closure and under a prescribed mesh velocity, where a line may
  leave its column, it is the mean of the columns' lengths and not that volume.
- **`solution.extras.row_tilt`** [rad] is how far the rows have turned from their
  directions at the start, and on a mesh of two dimensions
  **`solution.extras.row_alternation`**, a slope, how far they zigzag from one column to
  the next (§9.3). Read them with `solution.gas.dropped_conductance` before relying on a
  gas flux through rows that tilt (§6.8.4).

On every moving mesh of two or three dimensions **`solution.extras.corner_fraction`** is
the smallest corner fraction of a live cell, 1 where every cell is a parallelogram; the
solve ends where it falls to 0.05 (§6.8.4). `solution.extras.cross_section_area_history`
is the measure in force: the depth of a planar section [m], which a lateral shrinkage law
moves, and the wedge angle of a meridian section [rad], which stays constant while the
radii follow the law (§7.6.2).

```julia
x = solution.columns.base[:, 1]              # where the columns of a slab stand [m]
plot(x .* 1e3, solution.columns.thickness[:, end] .* 1e3;
     xguide = "x [mm]", yguide = "thickness [mm]", legend = false)

tilt, i = findmax(solution.extras.row_tilt)
rad2deg(tilt), solution.t[i]                 # the largest tilt at an output time [°], and when
```

The solve's stops read every accepted step, these series the output times alone, and the
tilt of the rows is a transient that two output times can miss. On the Douglas fir section
of §5.11.6, its sides open and its grain along its width, moving with its solid on 20 × 10
cells over 600 s at a pressure tolerance of 10 Pa, the tilt read at 60, 120, 300 and 600 s
is 1.3°, 3.4°, 8.6° and 3.3°, while its largest over the accepted steps is 20.3°, at 413 s;
on 40 × 20 cells that largest is 31.2°, at 423 s. The largest dropped conductance over the
accepted steps is 0.037 and 0.060 on the two meshes, and the largest alternation of the
rows 0.040 on both. Ask for output times close together, or for `saveat = Float64[]`, which
records the series at every accepted step, with `snapshots` naming the few times whose
states are to be kept (§8.12).

---

## 9.8 The conservation recorder and audit

![Mass and sensible-enthalpy inventories with internal transfers, boundary outflow, event losses and energy sources including sensible-enthalpy formation.](assets/figures/14_conservation.svg)

**Figure 14. Conservation of the live inventory (schematic).** Shown for mass-balanced reactions without external mass sources. Internal face fluxes and conservative receiver transfers cancel over live cells. Boundary outflow and recorded event losses leave that inventory. Reactions conserve total mass; energy sources include reaction heat, in-depth radiation and sensible-enthalpy formation $\sum_{i,j}h_j(T_i)S_{\mathrm{mass},ij}$. Event energy losses include enthalpy and caloric regularization. The audit compares inventory change with integrated transport, sources and event losses.

`conservation_audit` closes the mass and energy ledgers of the live region: the change in
its inventories against the time integral of what entered it and what the deactivation
events took out. It reads its integrals from a `ConservationRecorder` that observed the
solve, or, without one, from the series the solution saves.

```julia
recorder = ConservationRecorder()
solution = solve(problem; use_ale = true, deactivation = true,
                 radiation_model = SURFACE_ABSORPTION, callback = recorder)

audit = conservation_audit(solution, recorder)
audit.method            # :recorder
audit.mass.relative     # relative mass defect
audit.energy.relative   # relative energy defect

rough = conservation_audit(solution)   # no recorder: the trapezoid over the saved states
rough.method            # :trapezoid
```

The result is `(; method, mass, energy)`, with `mass` and `energy` each a NamedTuple:

| Field | Meaning (mass in kg, energy in J) |
|---|---|
| `initial`, `final` | The live inventories at the start and at the end |
| `change` | `final − initial` |
| `inflow` | Time integral of the rate entering the live region: the negated mass outflow; the enthalpy rate |
| `lost` | What the deactivation events took out: their lost masses; their lost enthalpy and caloric regularization |
| `defect` | `change − inflow + lost`, zero for an exact ledger |
| `relative` | `defect` over the largest of `\|change\|`, `\|inflow\|` and `\|lost\|` |

The enthalpy rate is the energy entering through the boundary faces of the live cells,
by conduction or the boundary condition and with the enthalpy their mass fluxes carry,
plus the live cells' reaction heats. The live energy is the enthalpy inventory in the
enthalpy form, and in the temperature form the cells' energy at their temperatures, which
equals their sensible enthalpy `Σⱼ mⱼ hⱼ(T)` away from empty cells and is what a
deactivation event conserves. On a moving mesh a merge loses nothing; on a fixed mesh the
vented gas and its enthalpy are the `lost` terms, so the ledger still closes.

The mass ledger books what crosses the faces of the live region and what deactivation
takes out; the reactions and phase changes keep the total mass. An external mass source
given to `solve` (`sources = VolumetricSources(…)`, the verification hook of §8.11) adds
mass inside the cells, which that ledger does not book, so the source's mass appears in
its defect (the energy ledger books the enthalpy that mass carries, not an external
temperature source); `gas_species_audit` books a gas source as the gas's production and
closes it.

**With a recorder** (`method = :recorder`), the integrals are taken over every accepted
step, up to the time where an event ends a step early, and the inventories are recorded
at the start and after every step. In the inventory form (`energy_state = :enthalpy`)
under KenCarp4 and Rodas5P the recorder integrates by the integrator's own quadrature
over the step's stages, the one by which the step changes the inventories: the defect is
then the residual of the stage solves, round-off under Rodas5P (under the split linear
solve, §11.4.3, the residual that solve accepts). In the temperature form,
or under FBDF, it integrates by three-point Gauss–Legendre quadrature on the step's
interpolant: the defect is then the integrator's error and falls with the tolerance. On
the deck of §9.1 at the default tolerances, in the temperature form, it closes mass to
4e-7 and energy to 5e-5 relative (measured on that run). The recorder's own fields are
`mass_outflow` [kg], `energy_inflow` [J], `initial` and `final` (each `(energy, mass)`)
and `steps` (the accepted steps it saw). A step a callback of your own ends early is one
it cannot account for; its integrals, and with them the audit, become `NaN`.

**Without a recorder** (`method = :trapezoid`), the integrals are the trapezoid rule over
the saved series `extras.mass_outflow` and `extras.energy_rate`, from the first to the last
saved state, and the inventories are `extras.live_mass` and `extras.live_energy`. Its
error is the saving interval's: on a 12-cell ablating test column saved every 0.05 s,
the trapezoid's relative mass defect was 2e-2 against the recorder's 2e-6 on the same
solve. Use it for a quick look; pass a recorder whenever the closure matters.

The series behind the trapezoid are available for your own reductions:

```julia
ts   = solution.t
M    = solution.extras.live_mass      # kg
E    = solution.extras.live_energy    # J
mdot = solution.extras.mass_outflow   # kg/s
Edot = solution.extras.energy_rate    # W
```

The ledger equations, the energy convention they book (the gas enthalpy carried across
the faces by the mass fluxes, DSC-style reaction heats, and the conditional
LTE-film conversion to the reservoir control surface) and the event records are derived in Technical Reference §16.

---

## 9.9 Post-processing for cone / TGA comparison

Putting the pieces together, here is a typical reduction of a cone-calorimeter run to the
curves you would overlay on experimental data. The setup (material, BCs, mesh) is shown
in full in the worked-examples chapter; here the focus is the *output* side.

```julia
using Pyrolysis, Plots

solution = solve(problem;
                 abstol = 1e-8, reltol = 1e-6,
                 use_ale = true, deactivation = true,
                 min_thickness = 0.01e-3)

@assert succeeded(solution)

times      = solution.t
T_surface  = solution.surface_T                 # K, exposed-face temperature
T_back     = solution.extras.back_temperature   # K, substrate-face temperature
mlr_gauge  = solution.extras.MLR_gauge          # kg/(m²·s), cone-gauge normalized
mass_m2    = solution.extras.total_mass         # kg/m², remaining mass per initial area

# Mass-loss fraction relative to the initial mass:
mass_frac  = mass_m2 ./ mass_m2[1]

# Surface and back temperature, then MLR, stacked:
p1 = plot(times, T_surface; label = "T_surface",
          xguide = "time [s]", yguide = "T [K]")
plot!(p1, times, T_back; label = "T_back")
p2 = plot(times, mlr_gauge; legend = false,
          xguide = "time [s]", yguide = "MLR [kg/(m²·s)]")
plot(p1, p2; layout = (2, 1), size = (700, 600))
```

For a **TGA-style** idealization (a thin, near-isothermal sample), the natural output is
the remaining mass fraction versus temperature. Because the package solves a spatially
resolved slab, take the column total mass and pair it with a representative temperature
(the surface, or a mean over the live cells):

```julia
mass_frac = solution.extras.total_mass ./ solution.extras.total_mass[1]
T_repr    = solution.surface_T     # or [sum(filter(isfinite, c)) / count(isfinite, c) for c in eachcol(solution.T)]
plot(T_repr, mass_frac; xguide = "T [K]", yguide = "m/m₀", legend = false,
     title = "Mass-loss curve")
```

For overlaying simulated and measured curves on a common time base, make the solver save
exactly where you want to compare: set `output_times` on the problem (or `saveat` on
`solve`) to the experiment's times, which avoids relying on the interpolant (and on
`solution(t)`'s refusal across an event's interval, §9.4):

```julia
problem = PyrolysisProblem(; mesh, material, bc_set,
                           tspan = (0.0, t_final),
                           output_times = exp_times)
solution = solve(problem)
# solution.extras.MLR_gauge is aligned 1:1 with exp_times (plus the end of a
# terminated solve, which is always saved).
```

---

## 9.10 Quick reference

```julia
# Core fields (always present; index i selects a saved time):
solution.t                      # times [s]
solution.T[:, i]                # cell temperatures at time i [K]   (bottom→top; NaN where dead; a line's)
solution.ξ[k, :, i]             # component k concentration profile [kg/m³] (a line's)
solution.m[k, :, i]             # component k masses per cell [kg] (a line's)
solution.z[:, i]                # node positions [m] (moving line; 0×0 on a fixed one)
solution.cell_centers[:, i]     # cell centres [m] (a line's)
solution.columns.thickness[l, i]            # length of the line of nodes l along its column [m] (moving mesh with columns)
solution.columns.base[l, :]                 # reference coordinates of the node it starts from [m]
solution.surface_T[i]           # exposed-face surface temperature [K]
solution.boundary_T[:bottom][i] # back-face temperature [K]
solution.mass_loss_rate[i]      # MLR per current area (the outflow tags, every one by default) [kg/(m²·s)]
solution.boundary_area[:top][i]             # the tag's live area [m²; for the mesh's measure in 2D]
solution.boundary_heat_flux[:top].net[i]    # the tag's flux decomposition [W/m²]
solution.boundary_outflow[:top][i]          # the tag's outward mass flow [kg/s]
solution.boundary_position[:top].mean[i]    # the tag's position along its outward normal [m]
solution.surface, solution.back # the tags the surface and back series read (:top, :bottom)
solution.events                 # deactivation events
solution.retcode                # :Success / :Terminated / :Failure / ...
solution.outcome                # :none / :burned_out / :interior / :min_thickness / :invalid_cell / :misaligned / ...
solution.statistics             # accepted, rejected, jacobians, ..., invocations, linear_products, whole_factorizations
solution.solve_time             # wall-clock [s]

# extras (always-present keys):
solution.extras.MLR_gauge                 # MLR per initial area (cone gauge)
solution.extras.back_temperature          # back-face T [K]
solution.extras.total_mass                # mass per A₀ [kg/m²]
solution.extras.thickness_history         # live thickness [m] (the columns' mean on a moving mesh that declares them)
solution.extras.live_cells                # live cell count
solution.extras.deactivation_times        # one time per deactivated cell [s]
solution.extras.gas_generation_rate       # volumetric gas production [kg/(m²·s)]
solution.extras.surface_heat_flux_net     # net surface flux [W/m²]
solution.extras.row_tilt                  # largest tilt of the rows of a moving mesh with columns [rad]
solution.extras.row_alternation           # their alternation from one column to the next, a slope (two dimensions)
solution.extras.corner_fraction           # smallest corner fraction of a moving mesh's live cells

# gas series (every mesh):
solution.gas.pressure_min, solution.gas.pressure_max  # pore-pressure extremes of the live cells [Pa]
solution.gas.orthogonality                # K-orthogonality defect of the gas transport [rad]
solution.gas.dropped_conductance          # largest share of a face's conductance along the grain its flux leaves out

# Accessors (exported by `using Pyrolysis`):
get_profile(solution, :T, i)              # field at one time index (:T, :ξ, :ξj, :m, :mj, :z), a line's
solution(t)                               # fields at continuous t, a line's
succeeded(solution), completed(solution)  # finished / reached tspan[2]
conservation_audit(solution, recorder)    # mass and energy closures

# Two or three dimensions (§9.4):
snapshot(solution, k), snapshot_times(solution)       # the fields of snapshot k (P, φ, p, cross_section among them); their times
solution.probes[:name].T                              # a probe's cell temperature at each output time
probe(solution, :T, point; snapshot = k)              # a field at a reference point (:P, :φ, :pj the pore state)
line_profile(solution, :T, a, b; n = 50, snapshot = k)  # along a segment
boundary_distribution(solution, :top; snapshot = k)   # per face of a tag
contour(solution, :T, level; snapshot = k)            # a level set, as polylines (2D)
write_vtk(solution, "out/run")                        # VTK files for ParaView (`using WriteVTK`)

# Plotting recipes (need `using Plots`):
plot(solution)                  # :surface_T (default)
plot(solution; kind = :mlr)     # mass-loss rate
plot(solution; kind = :heatmap) # T(cell, t) by cell index (a line's)
```

See the Technical Reference for the physics behind these outputs: energy assembly (§7),
the surface energy balance that produces `surface_T` (§12), mesh motion behind `z` and
`thickness_history` (§10, §11), deactivation and its events (§14), and the ledgers behind
the conservation audit (§16).

---

# 10. Burnout and the Correction

When a layer of solid gasifies completely, its cells empty. `solve` carries a
layer through burnout by **cell deactivation**: a cell whose reactants' mass
falls below a small fraction of what it started with leaves the system, its
inventories go to the live cell beneath it, its rows become identity rows,
and the boundary conditions move to the face of the outermost live cell. On
a moving mesh (`use_ale = true`) the cells of a vanishing layer are kept
thinning together by the **equidistribution correction**, a mesh velocity
relative to the solid, so that the layer leaves in as few events as possible.
This chapter shows how to turn deactivation on, what every numerical
parameter means and defaults to, how to read what happened, and inside which
envelope the burnout path is verified. For the underlying theory (the
block-and-band rule, the conservative transfer, the masks, event location)
see Technical Reference §14; for the correction and the mesh motion,
Technical Reference §11.

> **Coordinate reminder.** `z = 0` is the back face (boundary tag
> `:bottom` by default); `z = L` is the exposed surface (tag `:top` by
> default). Heat enters from the top and the material recedes downward, so
> the surface cell is the outermost (highest-`z`) live cell: cells leave a
> line at its last face, whatever its tag. See
> Chapter 6 (Meshes and Geometry).

---

## 10.1 When to turn deactivation on

Deactivation is off by default. Turn it on when some cell can actually
empty, and size the mesh up front for everything else:

| Situation | Symptom without deactivation | What to do |
|---|---|---|
| A layer that gasifies completely (an ablating polymer, a layer on an inert substrate) | On a moving mesh the cells thin toward zero thickness, the domain test rejects many proposals, and the step count rises steeply | `deactivation = true` (§10.2) |
| A charring layer | none: its cells keep their char | nothing; deactivation removes no cell |
| The whole sample is consumed | the live thickness approaches zero | the thickness stop, `min_thickness` (§10.3), and the `:burned_out` outcome (§10.7) |
| A steep thermal or reaction front | the front is under-resolved | more cells or a mesh graded toward the surface (Chapter 6) |

What deactivation can remove follows from the reactions: a cell vanishes
when converting its components completely would leave less condensed mass
than the threshold of what it started with (§10.5.1). Under gas transport on
a fixed mesh a vanishing cell keeps its volume while its matrix goes, and it
must leave before the matrix runs out, or the solve ends at
`:matrix_exhausted` (§10.7) first: for a solid that gasifies, the fraction the
threshold reads and the matrix occupancy are the same number, so the threshold
must lie above the transport model's `blend[2]` (1e-3 by default). The
first-order default, 1e-2, does; the default at any other order, 1e-4, does
not. On a moving mesh the cell shrinks with its solid and its occupancy
stays. A wood whose
pyrolysis leaves 20 % char never reaches a 1 % threshold, whatever the
heating; it needs a char-oxidation reaction to gasify the residue before
deactivation has anything to do. The test reads the reactant's mass, and only
a cell that vanishes: one that would keep 1 % or more of its initial volume
once converted is not tested, so a char layer stays a resolved layer whatever
its mass yield (§10.4).

As a measure of the cost of leaving it off: the moving-mesh example of
§10.2.1, run without deactivation, thins its PMMA cells to below a nanometre
and fails at 327 s, return code `:DtLessThanMin` and outcome `:pore_closure`,
after 6372 accepted steps and 5797 domain rejections; with the layer
deactivated it reaches 600 s in 865 accepted steps and no domain rejection
(both at the tolerances of that example).

---

## 10.2 Deactivation

![Surface-connected burnout transfers inventory to an inward receiver while retaining inactive state slots; insets show fixed-mesh gas venting and interior-void termination.](assets/figures/05_deactivation.svg)

**Figure 5. Burnout and retained state (schematic).** Here $r_i$ is the remaining condensed-mass ratio. A threshold crossing selects a surface-connected band; on a moving mesh its inventories and volume transfer to the inward receiver, and a band beneath live cells goes the same way with those cells moving down into its slots. Dead nodes coincide at the merged face, while state slots and topology remain allocated. The insets show fixed-mesh gas venting and an interior void blocked by live material. A callback can re-test the receiver and emit multiple per-cell records; gas venting and a final cell without a receiver enter the loss ledger.

A deactivated cell keeps its slots: nothing changes size. The state vector,
the mesh arrays and the Jacobian's pattern keep their allocation for the
whole solve; a dead cell's rows are masked (identity rows of the Newton
matrix, their derivatives zero), and every kernel runs over the live cells,
with the boundary conditions applied at the face of the outermost live cell.

### 10.2.1 Turning it on through `solve`

Pass `deactivation = true`, on a moving or a fixed mesh. The complete script
below burns a 5.9 mm PMMA layer off 12 mm of Kaowool under 50 kW/m² with
radiative transfer through the solid, the configuration of the V-BO verification
cases with constant properties:

```julia
using Pyrolysis

pmma    = SolidComponent(:PMMA;    ρ = 1210.0, φ=.01, c = 1600.0, k = 0.2,   ε = 0.96, λ = 2e-5, α = 2.37)
kaowool = SolidComponent(:KAOWOOL; ρ = 256.0, φ=.8,  c = 1100.0, k = 0.058, ε = 1.0,  λ = 2e-5, α = 3.1e4)
mma     = GaseousComponent(:MMA;   M = 0.1, c = 1500.0, k = 0.02,)
material = Material(
    name = :PMMA_on_Kaowool,
    components = (pmma, kaowool, mma),
    reactions = (Reaction(:gasification, 1 => 3; A = 1.35e11, E = 164e3, h = 8.7e5),),
)

# 30 cells across the PMMA, the Kaowool at the same pitch; the PMMA–Kaowool
# interface falls on a node.
L_pmma, L_kw, n_pmma = 5.9e-3, 12e-3, 30
dz = L_pmma / n_pmma
n_kw = round(Int, L_kw / dz)
mesh = uniform_mesh((n_pmma + n_kw) * dz, n_pmma + n_kw)
z_if = n_kw * dz

bcs = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(50e3) +              # diffuse: crosses at the PMMA's ε = 0.96
              RadiativeBC(T_inf = 298.0) +
              ConvectiveBC(h = 8.2, T_inf = 298.0),
        bottom = RadiativeBC(T_inf = 298.0),       # an open back at the Kaowool's ε = 1
    ),
    mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)
problem = PyrolysisProblem(
    mesh = mesh,
    material = material,
    bc_set = bcs,
    T_initial = z -> 300.0,
    ξ_initial = [z -> z > z_if ? 1210.0 : 0.0, z -> z > z_if ? 0.0 : 256.0, z -> 0.0],
    tspan = (0.0, 600.0),
    output_times = collect(0.0:1.0:600.0),
)

sol = solve(problem;
    use_ale         = true,          # the mesh moves with the solid
    deactivation    = true,          # cells below the threshold leave the system
    radiation_model = RADIATIVE_TRANSFER,
    min_thickness   = 1e-3,          # [m] stop if the live column ever thins this far
)

sol.retcode                          # :Success
sol.statistics.invocations           # 2: the PMMA layer left in two events
sol.extras.live_cells[end]           # 61: the Kaowool cells
sol.extras.thickness_history[end]    # ≈ 0.012 m: the bare substrate
```

On this deck the PMMA leaves in two events: 25 cells at t ≈ 316.9 s into the PMMA
cell beneath them, then the last 5, next to the Kaowool, at t ≈ 330.1 s into the top
Kaowool cell. The solve runs on to 600 s heating the bare substrate.

| Keyword | Default | Meaning |
|---|---|---|
| `deactivation` | `false` | Deactivate cells during the solve. |
| `threshold` | `1e-2`; at an order other than one a tenth of the limiter's `conversion_threshold` | `ε_m`: a live cell deactivates when its reactive inventory, the mass of each reaction's condensed reactant, falls below this fraction of its reference, the last live cell when its condensed mass does (§10.4). Also scales the mass rows' absolute tolerances. |
| `band` | `nothing` | `ε_band`, in `[threshold, 1)`: on a moving mesh, the contiguous cells around a crossing cell below this fraction of their reference go with it; on a fixed mesh, the spent cells above a crossing, each below it, go with it when they reach the exposed face (§10.4, §10.8). `nothing` gives `max(threshold, 0.1)` when the equidistribution correction moves some layer and on a fixed mesh, `threshold` otherwise. |
| `correction` | `nothing` | The mesh velocity relative to the solid on a moving mesh (§10.5). `nothing` installs the equidistribution correction by the rule of §10.5.1. |
| `lagrangian` | `nothing` | Node ids that always move with the solid, the layer interfaces. `nothing` gives, under an equidistribution correction, every interior node between cells that start with different condensed components. |
| `use_ale` | `false` | Move the mesh with the solid (the node positions enter the state, and with them the node velocities on a line, one multiplier per cell on a mesh of two or three dimensions; §7.8). |
| `min_thickness` | `1e-6` | [m] On a moving mesh, end the solve when the live thickness falls below this (§10.3). Must be positive. |

Choose the mesh mode by the material, not by cost. A fixed mesh keeps every
cell's volume, so a gasifying layer thins in *density*, and a run leaves from
the exposed side only (§10.8). The layer burns top down when the surface cell
is the hottest, as under surface absorption. Under radiative transfer the
surface cell of a regressing polymer loses its emission and convection at the
face and empties last, the cells beneath it nearly together: a cell below the
surface reaches the threshold under the exposed cell, which by then is spent
too, and the two leave together, top down. On the same deck as above at 60 PMMA
cells the first such crossing is at 157.5 s with the exposed cell holding 1.2
thresholds, and the layer is gone by 372 s in 23 invocations, with the same
mass lost as on the moving mesh (V-BO-05). A cell emptied beneath one that
still holds its material is a cavity and ends the solve with outcome
`:interior` (§10.7). A fixed mesh with deactivation suits a layer that burns
top down or from within beneath spent cells; use `use_ale = true` for
materials that regress.

Deactivation is a line's: on a mesh of more than one dimension `setup`
refuses it (cells there leave by element death, a residual-level building
block, Technical Reference §14). On a line `setup` also refuses, with
deactivation, regions that hold different components and interfaces with a
finite contact conductance or a seal (`the interface :glue has a finite
contact conductance or a seal, which deactivation does not support`, §7.1.4),
and under `RADIATIVE_TRANSFER` a column whose radiation enters at the line's
first face rather than its last (§8.8). A layered deck like the one above
describes its layers by `ξ_initial`, or by regions that each hold `:all` the
components and meet in perfect, open contact, which deactivation supports.

### 10.2.2 What `setup` and `solve` install

With `deactivation = true`, `setup` builds the deactivation state
(`cp.deactivation`, a `CellDeactivation` holding the threshold, the band,
each cell's initial condensed mass, the events and the tables of the solve by
slot) and, on a moving mesh,
decides the correction (§10.5.1). `solve` then adds to the integrator's
callbacks:

1. a **located deactivation event**, a continuous callback on the smallest
   threshold margin of the live cells (§10.6);
2. an **end-of-step event**, which deactivates every cell below the threshold
   at the end of an accepted step, the safety net for a crossing the location
   does not see;
3. on a moving mesh under the equidistribution correction, the **layer-time
   event**, which estimates each layer's equidistribution time at its first
   activation and again when a cell passes `r_lo` (§10.5.3);
4. on a moving mesh, the **thickness stop** (§10.3).

After each deactivation the algebraic rows are swept to consistency (the radiative
face fluxes under `RADIATIVE_TRANSFER`, the node velocities on a moving mesh), the
result is tested for admissibility, and the integrator restarts with the
step its policy names (Chapter 11). None of these callbacks is a keyword of
its own; they are wired by `solve` and `integrate` from the keywords above.

### 10.2.3 The merge conserves mass and energy

Every component mass of the dead cells goes to the receiver, the live cell
beneath them, so the masses are conserved exactly; on a fixed mesh the
receiver takes the condensed masses only, and the dead cell's gas is vented
and recorded (§10.8).

The receiver's temperature follows from the **summed sensible enthalpy** of
everything it takes, not from a volume average: with `m_j` the merged masses,

```
Σ_j m_j h_j(T_merged)  =  H_receiver + Σ_dead H_dead,     h_j(T) = ∫_{T_ref}^{T} c_p,j(T′) dT′
```

solved by the caloric inversion, exact for any temperature-dependent
`c_p,j(T)`, and with every component included, gas and condensed alike,
the same heat capacity the energy rows store. The energy state (the
temperature, or the enthalpy inventory under `energy_state = :enthalpy`) is
set from it. The small regularization the caloric extension carries in a
cell far below its heat-capacity floor is not transferred; what the merged
cells held of it beyond the receiver's is written to the event.

On a moving mesh the receiver also absorbs the dead cells' volume: its far
face moves out to enclose the merged volume, and every node of the dead
cells collapses onto it. The merge never destroys pore space: the merged
volume is the larger of the summed volumes and the merged skeletal volume
plus the summed pore volumes, the difference written to the event as
created volume. The conversion-history pair of a variable-cross-section
material goes to the receiver with the masses.

A receiver keeps its own reference (§10.4), so a
merged cell deactivates only once its whole merged inventory is below `ε_m`
of it. The Kaowool cell of §10.2.1, holding the PMMA
residue, never does.

### 10.2.4 Inspecting what happened

Dead cells read as `NaN` in `sol.T`, `sol.ξ` and `sol.cell_centers`, and the
nodes beyond the outermost live one read `NaN` in `sol.z` and
`sol.correction_velocity`; `sol.m` holds zeros there. A state saved at an
event's own time is the one after the event. The events and the series:

| Where | What |
|---|---|
| `sol.events` | One `DeactivationEvent` per dead cell, in order: `t`, `invocation` (shared by the cells one event deactivates, numbered from one), `cell` and `receiver` as cells of the initial mesh (the receiver zero when none was left), `fraction` (its condensed mass over its reference when it went), `rows`, `created_volume` [m³], `lost_mass` [kg, per component], `lost_enthalpy` [J], `regularization` [J], `origin` (the initial cell in each slot after it), `reference_updates`. A merge of several cells records the outermost first, with the merge's created volume and losses on that first event. |
| `sol.statistics.invocations` | The events that deactivated cells. |
| `sol.outcome` | How deactivation, the thickness stop or the end of the transport domain ended the solve (§10.7). |
| `sol.extras.deactivation_times` | The time of every deactivation, one entry per dead cell [s]. |
| `sol.extras.live_cells` | The live cells at every saved time. |
| `sol.extras.thickness_history` | The distance from the first node to the outermost live node [m]. |
| `sol.extras.min_cell_thickness` | The thinnest live cell [m]. |
| `sol.correction_velocity` | The node corrections `c = w − v_s` [m/s], `n_nodes × n_times`, on a moving mesh. |

```julia
for k in unique(e.invocation for e in sol.events)
    es = filter(e -> e.invocation == k, sol.events)
    println("invocation $k at t = $(first(es).t) s: $(length(es)) cells into cell ",
            first(es).receiver, ", largest fraction ", maximum(e.fraction for e in es))
end
# invocation 1 at t = 316.9… s: 25 cells into cell 66, largest fraction 0.0873…
# invocation 2 at t = 330.0… s: 5 cells into cell 61, largest fraction 0.0102…
```

The largest fraction is the most any cell of an invocation still held when it
went; cells above the band stay for a later invocation, as the 5 cells next to
the Kaowool do here (§10.4). That residue goes to the receiver, which gasifies it at once, so
the mass-loss rate shows a short burst just after the event, whose
convergence under refinement is part of the envelope (§10.9).

`sol(t)` reconstructs the fields at `t`
with the mask and the tables of the last event at or before `t`, and refuses a `t` strictly
inside a saving interval that an event separates, since the integrator's
interpolant there is not the trajectory; read the saved states on either
side instead (Chapter 9).

The mass and energy ledgers count what the events took out:
`conservation_audit(sol)` closes the live inventories against the boundary
fluxes and the events' lost masses, lost enthalpy and regularization, by the
trapezoid over the saved series; with a `ConservationRecorder` passed as
`callback`, `conservation_audit(sol, rec)` integrates the fluxes over every
accepted step up to the located event's time (Chapter 9, Technical
Reference §16):

```julia
rec = ConservationRecorder()
sol = solve(problem; use_ale = true, deactivation = true,
            radiation_model = RADIATIVE_TRANSFER, min_thickness = 1e-3, callback = rec)
audit = conservation_audit(sol, rec)
audit.mass.relative, audit.energy.relative
```

### 10.2.5 Deactivation and the Jacobian

Deactivation keeps the state size and the Jacobian's pattern: a dead row
keeps its entries in the pattern, and its derivative is zero (a differential
row) or its own unknown (an algebraic row), so it is an identity row of the
Newton matrix. The colored Jacobian and the linear solver run unchanged
through burnout, and the structure the `StructuredKLU` factorization has
seen only grows (Chapter 11). There is nothing to configure.

A deactivation is a discrete rewrite of the state, but its time is a smooth
function of the parameters: a located event happens at the first root of the
threshold margin. Finite-difference sensitivities through a burnout are
therefore well defined, with a step and tolerance chosen by the convergence
check of §13.4.1.

---

## 10.3 The thickness stop

On a moving mesh `solve` ends the solve cleanly once the live thickness, on a
line the distance from the first node to the outermost live node, falls below
`min_thickness` (default `1e-6` m), with return code `:Terminated` and
outcome `:min_thickness`; on a mesh of two or three dimensions the live
thickness is the length of the shortest line of nodes along the columns the
mesh declares, or the smallest extent of a live cell where it declares none,
and a warning names the line or the cell (§8.7):

```julia
sol = solve(problem; use_ale = true, deactivation = true,
            radiation_model = RADIATIVE_TRANSFER, min_thickness = 15e-3)  # stop at 15 mm
sol.retcode, sol.outcome     # (:Terminated, :min_thickness)
succeeded(sol)               # true: a stop the caller asked for
```

The stop is a located event, so the solve ends at the crossing and the state
there is saved. On a fixed mesh the thickness does not change and there is no
stop. A layer on a substrate, as in §10.2.1, never thins below the substrate's
thickness (12 mm there), so the default `min_thickness` never fires; the
solve ends on the bare substrate instead.

---

## 10.4 The threshold and the near-threshold band

**The threshold** `ε_m` (`threshold`, default `1e-2`) is a fraction of each
cell's own reference inventory: a live cell is below it when the masses of its
reactions' condensed reactants sum to less than `ε_m` times that reference.
A cell that started with no condensed mass never deactivates. The threshold
also sets the mass rows' absolute tolerances (`reltol · ε_m` times the cell's
initial condensed mass) and, on a moving line and under a prescribed mesh
velocity, the position and velocity tolerances, so a smaller threshold also
tightens the integration (Chapter 8).

**The band** `ε_band` (`band`) takes neighbours along with a crossing cell. On a
moving mesh, when a live cell crosses the threshold, the contiguous live cells
around it that hold less than `ε_band` of their reference go with it, in one
merge into the live cell beneath the run:

- the run forms around the outermost cell below `ε_m`; one that leaves live cells
  above it goes while the gap it closes is thin, and is a cavity otherwise (§10.7);
- a run of the whole column leaves the innermost cell, holding the run's
  inventories, as the survivor, and a run from the innermost cell beneath live
  cells goes into the live cell above it;
- after a merge the receiver, holding the run's inventories against its own
  reference, is tested in turn, and a cell still below `ε_m` goes with its own run
  in the same invocation;
- the last live cell, once below `ε_m`, goes with no receiver, its
  inventories written to the event as lost, and the solve ends with outcome
  `:burned_out` (§10.7).

The band exists because the cells of a vanishing layer never reach the
threshold at exactly the same time. Under the equidistribution correction
they thin together, but when the first crosses `ε_m` the slowest still holds
a few percent of its mass, or more: on the deck of §10.2.1 the first 25 cells
leave holding up to 8.7 %, and the 5 next to the Kaowool, still above the band,
leave 13 s later. Without a band the
layer would leave one cell at a time, each event a restart, and a cell beneath
the surface can cross first and leave from under live cells. The band should
therefore exceed what the slowest cell of a layer keeps when the first reaches
the threshold. On the verification decks the largest fraction a band of 0.1 merges is
0.3 to 9.9 % at `ε_m = 3e-3` and 1.0 to 10 % at `ε_m = 1e-2`, and the decks that take
more than one invocation had cells above it (§10.9). The default, `0.1`, takes most of a
layer in one event; the rest follows in another.

The threshold reads the cell's **reactive inventory**, the mass of each reaction's
condensed reactant, against the sum of the reactions' references, a first-order
reaction's being its reactant's initial mass and any other order's its lineage
reference; the band reads the same measure, at every order. A residue never holds
a spent cell live, and what a receiver took from the cells above it does not count
against it. Only a cell that vanishes is tested. One
that would keep 1 % or more of its initial volume once fully converted
(`retained_volumes`) is a layer the front burns beneath: merged into its neighbour it
would stop resolving that layer, and the reactant then taken in would burn at the
temperature of the middle of it. A char that keeps its volume moves the mass-loss rate
by about 20 % integrated that way, at any mass yield; 5 % of the volume moves it
0.04 % at order 0.5. Such a cell stays, and the deck runs as it does without
deactivation. A cell that started with none of a reaction's lineage, an inert layer, is
not tested either, and the last live cell, which has no receiver, is tested on its
condensed mass, so a column that leaves a residue ends with that residue. The default
`conversion_threshold/10` puts a cell's exit a decade inside the limiter's onset.
Measured on the PMMA cone at order 0.5 against the same deck without deactivation: 0.06 %
of the peak at 72 cells, 0.03 % at 144, 0.01 % integrated at both. Above order one the
cells decay algebraically and may reach the thickness stop before this default, which
is not an error; a larger `threshold` makes them leave earlier. At order zero the
mass-loss rate is a staircase of single-cell burnouts, so its pointwise difference from
any neighbouring run is a whole step (Technical Reference §6.11).

| Keyword | Default | Constraint |
|---|---|---|
| `threshold` | `1e-2`; `conversion_threshold/10` at an order other than one | the fraction `ε_m` |
| `band` | `max(threshold, 0.1)` with a moving correction and on a fixed mesh, `threshold` otherwise | `threshold ≤ band < 1`, refused otherwise |

On a fixed mesh cells leave from the exposed face alone, and the band is read
for the spent cells above a crossing (§10.8).

When comparing burnout with another solver, record both the stopping
criterion and the residual inventory. Gpyro V2's active cutoff uses a
remaining condensed-mass ratio and leaves an inert residual; its manual
describes a volume ratio. FDS wall disappearance and ThermaKin2Ds element
adjustment are also different from our located deactivation event.
Technical Reference §14.8 explains the consequences. Equal numerical
threshold values do not necessarily define the same burnout state.

---

## 10.5 The equidistribution correction

![Uneven cells relax within a reacting layer above an inert substrate; the implementation activation curve rises as remaining thickness falls from 0.3 to 0.1.](assets/figures/04_equidistribution.svg)

**Figure 4. Equidistribution within a vanishing layer.** The left schematic isolates redistribution toward equal cell widths. Correction is zero in the inert substrate and at layer boundaries; those boundaries can still move with the solid. The curve evaluates the implemented thickness-activation switch. Its input is remaining **thickness**, distinct from the **condensed-mass** criterion for burnout in Figure 5.

On a moving mesh the nodes move with the solid velocity plus a correction,
`w = v_s + c`. With `c = 0` (`NoCorrection()`) the mesh is Lagrangian: each
cell keeps its solid, and the cells of a layer thin at their own rates, the
hottest first. The **equidistribution correction** moves the interior nodes
of a vanishing layer relative to the solid, toward the thicker cell, so that
the layer's cells thin together and reach the threshold close
together; the inventories then cross the faces at the relative velocity
`−c`, by an upwind flux with a limited reconstruction (Technical
Reference §11). The balance rows hold the solid velocity `w − c` to each
cell's volume balance, so the solid's motion is unchanged; only the mesh
slides through it.

At an interior node `n` of a layer of `n_layer` cells, between cell `n − 1`
(inward) and cell `n`,

```
c_n = ā_n n_layer² (Δz_n − Δz_{n−1}) / τ_eq
```

which relaxes `Δz` itself toward a common value over the layer in about
`τ_eq/π²`, whatever `n_layer`. `Δz_i` is the thickness of cell `i`, `ā_n` the
node's activation (§10.5.2) and `τ_eq` the layer's equidistribution time
(§10.5.3).

### 10.5.1 The installation rule

A solve that names no `correction` gets `EquidistributionCorrection()` when
three things hold: the mesh moves (`use_ale = true`), cells are deactivated
(`deactivation = true`), and deactivation can remove some cell, that is, some
cell's components, converted completely, would leave less condensed mass
than `threshold` of what it holds. Otherwise it gets `NoCorrection()`.

What a component leaves is its **residue**: the condensed yields of a
reaction that consumes it, each weighted by that product's own residue, the
largest over the reactions that consume it (competing reactions: the least
gasifying one bounds what is left). It is zero for a component every
consuming reaction gasifies and one for an inert component. The function is
reachable through `Internal`:

```julia
using Pyrolysis.Internal: residues
residues(material)       # (0.0, 1.0, 0.0): PMMA gasifies, Kaowool is inert, MMA is a gas
```

Under the installed correction only the layers deactivation can remove move
(`layers = :vanishing`); a layer that cannot vanish, the Kaowool here, keeps
its mesh with the solid, its correction exactly zero. A layer is bounded by
the back node, the Lagrangian nodes and the end nodes; by default the
Lagrangian nodes are the layer interfaces, every interior node between cells
that start with different condensed components (node 62 of the deck of
§10.2.1, at `z_if`). A `lagrangian` list given explicitly must contain every
such interface, or `setup` refuses it: the correction would otherwise move
the mesh across a change of composition and mix the layers.

### 10.5.2 The activation thresholds

The correction acts only where a layer has begun to vanish. Each cell has a
switch

```
a_i = 𝒮((ln r_hi − ln(Δz_i/Δz_i(0))) / (ln r_hi − ln r_lo)),     𝒮(x) = x²(3 − 2x), clamped to [0, 1]
```

zero while the cell keeps at least `r_hi` of its initial thickness, one at
and below `r_lo`, continuously differentiable in `ln Δz` between. Node `n`'s
activation is the smooth "or" of the switches of its two cells,
`ā_n = 1 − (1 − a_{n−1})(1 − a_n)`.
The default `activation = (r_hi, r_lo) = (0.3, 0.1)`: a node starts to move
once one of its cells has lost 70 % of its thickness. The correction is also
zero at every bounding node of a layer and beside a dead cell.

### 10.5.3 The layer time

The equidistribution time of a layer is estimated twice (`ActivationTime()`),
each time from the layer's thickness `L_layer` and its thinning rate `L̇_layer`
at that moment: when its first cell activates (falls below `r_hi` of its
initial thickness), and again when a cell first falls below `r_lo`:

```
τ_eq,k = λ_τ L_layer / |L̇_layer|,     λ_τ = 1.8 (the keyword λ),     k = 1, 2
```

so the layer synchronizes (in about `τ_eq,k/π²`) within about a fifth of the
life `L_layer/|L̇_layer|` each estimate implies. The first estimate sets the
layer's gain. The second, taken near the layer's end where it thins faster,
takes over through a second switch of each cell, `a_i^lo = 𝒮(x_i − 1)` with
`x_i` the argument of the switch of §10.5.2: zero while the cell keeps at
least `r_lo` of its initial thickness and one at and below `r_lo²/r_hi` of it
(1/30 by default). With `ā_n^lo` the smooth "or" of a node's two cells'
second switches,

```
c_n = (ā_n/τ_eq,1 + ā_n^lo (1/τ_eq,2 − 1/τ_eq,1)) n_layer² (Δz_n − Δz_{n−1})
```

which runs at `τ_eq,1` until the cells pass `r_lo` and at `τ_eq,2` below
`r_lo²/r_hi`. Neither estimate changes the right-hand side where it is taken:
each switch leaves zero with zero slope there. Before its first estimate a
layer has no correction; a layer not thinning at its first estimate gets none
until its second, and one not thinning at its second keeps its first. Each
estimate is taken once; a cell that re-activates later changes nothing.

The rate scales with the physical rates and `λ_τ` is a pure number, so a deck
whose rates are all multiplied by `s` gets both times divided by `s`, and the
correction scales with it; one fixed `τ` for every deck does not.

The estimates are located events of their own, so each is taken at the
crossing, not at the end of a step. After the solve, the bound correction
holds every layer's estimates:

```julia
c = sol.definition.closure.correction    # the correction bound to the mesh
c.first_estimate                         # [τ_eq,1] of each moving layer [s]
c.time, c.set_at                         # its latest estimate and the time it was taken [s]
```

On the deck of §10.2.1 the PMMA layer's first estimate is about 745 s, taken at
t ≈ 81 s, and its second 353 s, at t ≈ 167 s.

| `ActivationTime` keyword | Default | Meaning |
|---|---|---|
| `λ` | `1.8` (`ACTIVATION_TIME_FACTOR`) | `λ_τ` in `τ_eq,k = λ_τ L_layer/\|L̇_layer\|` at each estimate |

A number for `τ` gives every layer that one fixed time from the start, and the
second switch then changes nothing; `Pyrolysis.Closures.EQUIDISTRIBUTION_TIME`
(720 s) is such a value.

### 10.5.4 The layers

`layers = :vanishing`, the default, moves only the layers deactivation can
remove. `layers = :all` moves every layer, including those that cannot vanish,
for decks that exercise the correction itself.

### 10.5.5 Choosing a correction yourself

Pass `correction` to override the rule:

```julia
# The installed correction, written out:
sol = solve(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER,
            correction = EquidistributionCorrection(
                τ = ActivationTime(λ = 1.8),   # or a number [s]: one time for every layer
                activation = (0.3, 0.1),       # (r_hi, r_lo)
                layers = :vanishing))

# The Lagrangian mesh: each cell keeps its solid.
sol = solve(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER,
            correction = NoCorrection())
```

`EquidistributionCorrection` refuses a non-positive `τ`, an activation
without `0 < r_lo < r_hi`, and under `ActivationTime()` an `r_hi` of 1 or
more, since the first estimate is taken when a cell first falls below `r_hi`
of its initial thickness (a fixed `τ` accepts any `r_hi`); any correction
other than `NoCorrection()` needs `use_ale = true`. Under
`NoCorrection()` the band defaults to the threshold, so only the cells
already below the threshold go in an event, one invocation to a cell or so: a tail
handed to a receiver delays it past its inward neighbour, so cells leave from under
live ones (V-BO-11), and the live cells above move down a slot. On the deck of
§10.2.1 under radiative transfer at 60 PMMA cells the Lagrangian mesh takes the PMMA
off in 60 invocations, 45 of them from under live cells, in 1961 accepted steps
against the correction's two invocations and 1706 steps; the fixed mesh takes it off
in 23 invocations and 1856 steps, and all three lose the same mass. A cell beneath cells that still hold their
material goes the same way while the gap it leaves is thin (§10.7). The correction is what carries a layer
through burnout in one or two events.

`correction = PrescribedCorrection(w)`, with `w(x, t)` a function of the node
position and time, prescribes every node's velocity, moving the mesh over a
solid at rest; it is a verification device (the material must neither react nor
change phase) and cannot be combined with deactivation.

---

## 10.6 Located events

A deactivation event is located inside the step: a continuous callback watches
the smallest margin of a live cell's inventory, in the measure of §10.4, over its
threshold, `(m − ε_m m_ref)/(ε_m m_ref)`, and
the event is applied at the interpolated state at its first downward root.
There the crossing cell holds exactly its threshold, so the tests of §10.4
are widened by the relative tolerance (`1 + reltol` times `ε_m` and
`ε_band`): the crossing cell goes, and with it the cells of its run within
the tolerance of their thresholds, whose crossings the solve does not
resolve from the located one. A cell within `reltol` of its threshold inward
of a cell above the band stays.

Location makes the event time converge with the tolerance and puts the
event on the trajectory, which is what makes a deactivation time a smooth
function of the parameters (§10.2.5). The end-of-step event is the safety net:
it takes the cells below the threshold at the end of an accepted step, for a
crossing the downward-root search does not see.

After every event the integrator restarts with the step its policy names:
the default Rodas5P policy proposes its initial-step estimate at the state
the event left, the FBDF policy a forced step of 1e-6 s, the KenCarp4 policy
its own proposal (Chapter 11).

---

## 10.7 Outcomes and the interior void

`sol.outcome` says which event ended the solve (the deactivation, the thickness
stop, the end of the transport domain) or which gas-transport test the
integrator stopped on; `sol.retcode` is the integrator's return code. `succeeded(sol)` accepts a
complete run and the two terminations the model intends; `completed(sol)` is
the strict test, `:Success` only.

| `retcode` | `outcome` | `succeeded` | Meaning |
|---|---|---|---|
| `:Success` | `:none` | `true` | The solve reached the end of `tspan`, with or without deactivations. |
| `:Terminated` | `:burned_out` | `true` | The last live cell went; its inventories are written to the last event as lost. |
| `:Terminated` | `:min_thickness` | `true` | The live thickness of a moving mesh fell below `min_thickness` (§10.3). |
| `:Terminated` | `:interior` | `false` | A cell below the threshold lies beneath live cells it cannot leave through, a cavity (§10.7); the solve warns and ends. |
| `:Terminated` | `:matrix_exhausted` | `false` | A cell's matrix occupancy reached `blend[2]` of a transport model without an `endpoint`; the solve ends at the crossing and warns naming the cell. A material that leaves no residue has burned through the cell: deactivate cells as they burn out, with a threshold above `blend[2]` (§10.1). An `endpoint` belongs to a cell that stays (§7.5.2). |
| `:Terminated` | `:unsupported_endpoint_occupancy` | `false` | A cell below `blend[2]` holds more skeleton than its endpoint's `max_skeletal_occupancy`; the solve ends at the crossing and warns naming the cell. |
| `:DtLessThanMin` | `:pore_closure` | `false` | The domain test kept rejecting a cell whose porosity left the resolved pore domain until the step fell below `dtmin`: its pore volume closed, or fell to its own mass, thermal and geometry uncertainty. Tighter tolerances resolve the second. |
| `:DtLessThanMin` | `:negative_gas_pressure`, `:negative_surface_pressure` | `false` | The domain test kept rejecting a pore gas below its pressure tolerance, or a negative reconstructed boundary pressure. |
| `:Failure` | `:none` | `false` | The state after an event was inadmissible (a receiver outside its own mass tolerances, crossed nodes, a cell at or below absolute zero, under gas transport a porosity outside `[0, 1]` or a cell outside its transport domain), or no consistent node velocities exist after it; the solve warns naming the event's time. |

The state a solve ends on is always saved, whether or not `saveat` names its
time.

**The interior void.** A cell can reach the threshold under live cells: on a moving
mesh a tail handed to a receiver delays it past the cell inward of it, so that cell
crosses first, and a polymer under radiative transfer, whose temperature maximum lies
inside the solid, empties its near-surface cells nearly together. The pass asks what
the merge would close. The cells above move down onto the receiver, so what closes is
the gap the run's gas makes beyond its skeleton's own pores; the condensed residue the
run holds, at the porosity it started with, is material the receiver keeps. While that
gas is below `VOID_VOLUME` (0.02) of the run's initial volume the gap is thermally
thin, a few per cent of one cell's conduction resistance at most, and the pass closes
it whatever the cells above hold: the run
merges into the live cell beneath it, or a bottom run into the live cell above it,
and the live cells above move down into its slots with their tables, so the live
cells are always `1:top_live_cell`. A cell whose volume follows its mass at its own
porosity holds no gas beyond its pores, so every such crossing closes.
`interior_events(sol)` lists these events and `show(sol)` counts them;
`displaced_residue(sol)` gives, per invocation, the condensed mass every event moved
into its receiver and that mass as a fraction of the column's initial condensed mass,
the quantity to read when a band merge was large (on the PMMA cone of §10.2.1 the
first invocation of the corrected default moves 1.75 % of the slab into one cell).

A run whose gas reaches that fraction is a cavity the model cannot close: on a fixed
mesh, whose cells keep their volume, an emptied cell beneath one that still holds its
material; on a moving mesh a cell that kept its volume while its mass went, which the
volume law of a cell that vanishes never produces. The solve warns once,

```
┌ Warning: solve(): cell 1 is below its threshold beneath live cells it cannot leave through at t = …; the solve ends with outcome :interior
```

and ends with `:Terminated`. A pocket that forms in a bubbling melt, physical in
PMMA, is represented neither by the merge nor by the stop: the model carries no gap
and no skin mechanics (Technical Reference §14.10).

---
## 10.8 Fixed-mesh deactivation: the gas is vented

On a fixed mesh (`use_ale = false`) no node moves, so there is no correction.
The outermost live cell goes while it is below `ε_m`, into the cell beneath it,
each merge re-testing the receiver with the dead cell's condensed inventories
added; several cells can go in one invocation that way. A cell below `ε_m`
beneath the surface goes together with the spent cells above it, each below
`band` (`0.1` by default on a fixed mesh), when they reach the exposed face, the
run leaving top down into the cell beneath the crossing; roofed by a cell that
still holds its material it is a cavity, and the solve ends (§10.7).

The receiver keeps its volume and takes the dead cell's **condensed**
inventories only. Its pores could hold the dead cell's gas only at a higher
pressure, so that gas is vented: its masses and sensible enthalpy are written
to the event as `lost_mass` and `lost_enthalpy`, and the conservation audit
counts them as having left the live region (by the boundary's kinematics an
outflow across the moved exposed face, milligrams per square metre per event). The receiver's temperature
follows from the summed sensible enthalpy of what it takes (§10.2.3).

```julia
sol = solve(problem; deactivation = true, radiation_model = SURFACE_ABSORPTION)
sol.statistics.invocations                       # one cell per event here: the layer burns top down
vented = sum(sum(e.lost_mass) for e in sol.events)
```

Under surface absorption the surface cell is the hottest and empties first,
so the layer of §10.2.1 burns top down, one cell per event, with no interior
void (the V-BO-02 case). Under radiative transfer it does not (§10.7).

---

## 10.9 The supported envelope

The burnout path (the equidistribution correction with its layer time estimated
twice, the near-threshold band, located deactivation events) is
verified under joint refinement of the mesh and the tolerance on five decks:
a 5.9 mm PMMA layer on Kaowool under 50 kW/m² on a uniform mesh (V-BO-01) and
on a mesh graded threefold toward the surface (V-BO-06); the same layer with
a second, slower solid mixed in, graded from none at the substrate to half at
the surface (V-BO-07); a 1 mm layer (V-BO-08); and the 5.9 mm layer with a
convective loss in place of re-radiation and an adiabatic back. The V-BO
cases are listed in Technical Reference §18.

### 10.9.1 The numerical parameters

| Parameter | Keyword | Default | Verified |
|---|---|---|---|
| threshold `ε_m` | `threshold` | `1e-2` | `3e-3`, `1e-2` |
| band `ε_band` | `band` | `0.1` under the correction and on a fixed mesh | `0.1`; `0.009` and `0.03` measured as well, and the threshold alone (below) |
| activation `(r_hi, r_lo)` | `EquidistributionCorrection(activation = …)` | `(0.3, 0.1)` | `(0.3, 0.1)`, `(0.7, 0.3)` |
| layer time `τ` | `EquidistributionCorrection(τ = …)` | `ActivationTime()`, `λ = 1.8` | the default |
| tolerance | `reltol` (`abstol` the case's) | `1e-6` | `1e-6`, `1e-7` |
| energy form | `energy_state` | `:temperature` | both |
| cells across the layer | the mesh | — | 30 to 240 (10 to 80 on the 1 mm layer) |

### 10.9.2 Inside the envelope

Inside the envelope every quantity of interest (complete burnout, the mass
lost, the mass ledger and a converged surface balance at every accepted step)
is within its case's tolerance at every resolution, and the end-of-layer burst
converges: the largest per-step excess of N cells over 2N and the successive L1
differences fall at least 1.5× per doubling. On V-BO-01 the tolerances are
0.01 mm on the final thickness, 0.3 percentage points on the mass loss and 3e-5
on the mass ledger's relative closure.

- `ε_m = 1e-2` with `ε_band = 0.1`, the default, is inside on all five decks
  from 30 cells across the layer (10 on the 1 mm layer) under the default
  activation; under `(0.7, 0.3)` the mixed layer and the convective-loss deck are
  inside from 60 cells.
- `ε_m = 3e-3` with `ε_band = 0.1` is inside on the uniform and the 1 mm layers
  from 30 cells, on the convective-loss deck from 30 (from 60 under `(0.7, 0.3)`)
  and on the graded mesh from 60; the
  mixed layer is inside from 60 cells under the default activation and outside
  under `(0.7, 0.3)`, where it does not burn out at 30 and 60 cells.

Both hold at reltol 1e-6 and 1e-7; the enthalpy form is checked at each deck's CI resolution.

The band decides how much of a layer one invocation takes: the largest fraction
a band of 0.1 merges is 0.3 to 9.9 % at `ε_m = 3e-3` and 1.0 to 10 % at `1e-2` on
these decks, and cells still above it go in a later invocation. With a band no
wider than the threshold the layer leaves one cell per event.

The number of deactivation invocations is reported, not a criterion. At the
default threshold it is two on the uniform layer, two on the graded mesh (one
under `(0.7, 0.3)`), one on the mixed and the 1 mm layers and three or four on
the convective-loss deck; at `ε_m = 3e-3` it is one on every deck but the
convective-loss deck, which takes two or three. The largest per-step rate just
after a layer's deactivation stays below the main peak on every deck but the
graded mesh at 30 cells, where it exceeds it by up to 9.5 %, and on that one too
from 60 cells.

### 10.9.3 The material parameters

Material parameters outside these decks (other materials, thicker or
charring layers, higher heating) are outside the verified envelope. A
refinement ladder adds V-BO-01 at 25 and 100 kW/m², at half and twice its
pre-exponential factor, and with its flux stepped after activation, at 30 to
120 cells, all within tolerance at every resolution in one or two invocations; the
burst converges on all but the 100 kW/m² deck and the raised flux. Outside these, run the same check on your own deck: solve at
two or three resolutions and two tolerances, and read the burnout quantities
you care about, `sol.statistics.invocations` and the events' largest
fraction against the band.

---

## 10.10 Summary of options and defaults

| Option | Where | Default | Section |
|---|---|---|---|
| `deactivation` | `solve`, `setup` | `false` | 10.2 |
| `threshold` | `solve`, `setup` | `1e-2`; `conversion_threshold/10` at an order other than one | 10.4 |
| `band` | `solve`, `setup` | `max(threshold, 0.1)` with a moving correction and on a fixed mesh, else `threshold` | 10.4 |
| `use_ale` | `solve`, `setup` | `false` | 10.2.1 |
| `correction` | `solve`, `setup` | installed by rule | 10.5.1 |
| `lagrangian` | `solve`, `setup` | the layer interfaces | 10.5.1 |
| `min_thickness` | `solve`, `integrate` | `1e-6` m | 10.3 |
| `EquidistributionCorrection(; τ, activation, layers)` | exported | `ActivationTime()`, `(0.3, 0.1)`, `:vanishing` | 10.5 |
| `ActivationTime(; λ)` | exported | `1.8` | 10.5.3 |
| `NoCorrection()` | exported | — | 10.5.5 |
| `PrescribedCorrection(w)` | exported | — | 10.5.5 |

**Key correctness reminders.** Deactivation conserves every component mass
exactly (on a fixed mesh the dead cell's gas is vented and recorded) and the
sensible enthalpy of everything the receiver takes; the state size and the
Jacobian's pattern never change; on a moving mesh a cell leaves from under live cells,
which move down a slot, while the gap it leaves is thin, and on a fixed mesh with the
spent cells above it; roofed by a cell that holds its material, or leaving a gap that is a
cavity, a cell below the threshold ends the solve with outcome `:interior`; the band should exceed
the residue of a layer's slowest cell; and the verified envelope is that of §10.9. For the theory behind these
operations, see Technical Reference §11 (the mesh motion and the correction),
§14 (deactivation), §15 (the integrator and the Jacobian) and §16 (the
conservation ledgers).

---

# 11. Solver and Jacobian Configuration; Extensions

Three pieces of the solve are separate:

1. **The Jacobian** `J = ∂f/∂u` of the residual. `setup` builds it once per
   problem from the mesh connectivity; there is one Jacobian, no keyword and
   no strategy to choose.
2. **The integrator policy** (`integrator_policy = ...`): the time-stepping
   method together with its rule for the step after an event and its rule
   for the derivative-discontinuity flag after a read-only observer.
3. **The linear solver**, the policy's argument: how the systems in the
   integrator's Newton matrix `W = J − M/(γΔt)` are solved, by default the mesh's:
   `StructuredKLU()` on a line, `StructuredUMFPACK()` on a fixed mesh of two or
   three dimensions, `SplitUMFPACK()` on one that moves with the solid.

The defaults work for every configuration the package supports. The
mathematics behind the system the integrator solves, its Jacobian and the
Newton matrix is derived in Technical Reference §15.

---

## 11.1 What the defaults do

`solve(problem)` hands the integrator a mass-matrix system

```
M du/dt = f(u, t)
```

with `M` diagonal: one on the differential rows (the component masses, the
energy state, the node positions, the conversion-history pair, the deformation
gradient), zero on the
algebraic rows (the node velocities of a moving mesh, or the closure's multipliers
on a mesh of two or three dimensions, the radiative face fluxes
under `RADIATIVE_TRANSFER`, the cross-section area and its lateral rate). On a
fixed mesh without radiative transfer every row is differential and `M = I`.
With it go (see `src/Integration/solve.jl`):

- the **colored Jacobian** and its sparsity prototype (§11.2);
- the **policy** `default_policy()`, which is `rodas5p_policy()` with the
  mesh's linear solver: `Rodas5P`, a Rosenbrock method that
  evaluates the exact Jacobian at every step, with the heuristic restart
  after an event (§11.3);
- per-row **absolute tolerances**, `abstol = 1e-8` [K] on the temperature
  rows and tolerances derived from each cell's initial condensed mass and
  the deactivation `threshold` on the others, with `reltol = 1e-6` (§11.5);
- the **domain test** `DomainCheck`, which rejects a proposal the error test
  accepts when it is inadmissible or its algebraic rows' constraint residuals
  are above their tolerance (§11.5);
- no initialization of the integrator's own: `setup` makes the algebraic
  rows of the initial state consistent.

```julia
using Pyrolysis

sol = solve(problem)                                            # the defaults
sol = solve(problem; integrator_policy = default_policy(StructuredKLU()))  # the same on a line, written out
```

> Defaults at a glance: `integrator_policy = default_policy()`, which is
> `rodas5p_policy()` with the mesh's linear solver (`StructuredKLU()` on a line,
> `StructuredUMFPACK()` on a fixed mesh of two or three dimensions, `SplitUMFPACK()`
> on one that moves with the solid), `abstol = 1e-8`, `reltol = 1e-6`,
> `dtmin = 1e-12`, `dtmax = Inf`, `maxiters = 1_000_000`. The Jacobian is always
> the colored one.

The integrator never sees the problem's own types: the residual and the
Jacobian reach it behind problem-independent function wrappers (`ErasedRHS`,
`ErasedJacobian`), and so do the callbacks. The integrator therefore compiles
once per solver configuration (fixed or moving mesh, a mass matrix or not,
deactivation or not, and the policy's linear solver, which by default is that of
the mesh and its state, so a line, a fixed mesh of two or three dimensions and one
that moves with the solid compile separate integrators), and a second problem of the
same configuration reuses it; the
package's precompile workloads cover the common configurations of a line
(Chapter 15).

---

## 11.2 The Jacobian: colored sparse forward-mode differentiation

The Jacobian is computed by forward-mode automatic differentiation of the
residual itself, on a sparsity pattern built from the mesh connectivity, with
the columns grouped by a coloring so that one dual-number evaluation of the
residual yields many columns at once. It is exact to round-off (the test
suite holds it to the dense reference at a relative `1e-12`, §11.7), it
covers every coupling the residual has, including the moving-mesh and
radiative-transfer couplings, and nothing about it is configurable: `solve`
has no Jacobian keyword, and an unknown keyword is a Julia `MethodError`.

### 11.2.1 The pattern

`setup` builds the pattern once from the connectivity alone
(`jacobian_pattern(cp.def)`): a cell's rows reach the masses, energy and
history of the cells within one face of it (two where a kernel reads a
neighbour's neighbour: the relative fluxes of a correction, whose face states
are reconstructed from two cells upwind, and on a mesh of two or three
dimensions the conduction's part along the faces, which reads the neighbours'
least-squares gradients) and, on a moving mesh, the positions of their nodes.
On a fixed mesh of two or three dimensions aligned with the transport, where
at every face that carries heat or gas the conductivity, and the gas transport
coefficients where gas moves, carry the flux along the line the two-point flux
is taken along whatever the state (a `box_mesh` or an `annulus_mesh` of an
isotropic material, or of one under a frame whose axes lie along the faces'
normals, as `grain_along` gives on a box and `rings_about` the annulus's centre
on the annulus), the conduction takes its two-point form: no cell fits
a gradient, and the cell rows reach their face neighbours alone, one face, gas
or none. Elsewhere on such meshes, and on every moving mesh of two or three
dimensions, they reach two. A node's velocity row reaches
its cell's other node, the cell's masses and energy (through the strain
rate) and, under the correction, what the corrections of the cell's nodes
read; where a closure moves a mesh of two or three dimensions, a cell's multiplier
row reaches the multipliers of the cells that share a node with it, the positions of
their nodes and its own masses and energy, a node's position row the multipliers
of the cells around it and the positions of their nodes, and under a lateral
shrinkage law both the area and its lateral rate; a radiation row reaches its own
family at its face and at the next face
upstream along its direction, a hemispherical row also the other hemispherical
flux at its face, the upward row at the back face every beam arriving there, and
every radiation row the cells on either side of its face. Every row holds its
diagonal. The mass row and column of a component a cell does not hold (regions
that hold different components, §7.1.4) keep their diagonal only, which also
lowers the color count. The pattern
is fixed for the solve: deactivation masks rows without changing it
(Chapter 10).

### 11.2.2 The coloring and the evaluation

On a fixed mesh of two or three dimensions whose cells form a lattice (cells
numbered first index fastest and joined across their faces as a lattice's
cells are, which `setup` reads from the face neighbours), the cells are colored
by a periodic tiling, and each column takes its cell's color times the cell's
block width plus its place in the block. With `b` rows to a cell (`NC + 1` for
`NC` components and the energy), the tiling takes `5 b` colors on
quadrilaterals and `7 b` on hexahedra where a cell's rows reach its face
neighbours, and `13 b` on quadrilaterals where they reach two faces out
(§11.2.1).

A lattice of quadrilaterals that moves with the solid is tiled too. A cell's rows
reach two faces out there, and read the positions of the nodes of the cells they
reach. The cells take their `13 b` colors, `b` counting a cell's rows but its
multiplier's, and the nodes 24 more for each coordinate that some node moves in: one
coordinate under the column closure with the columns along an axis, two under the
potential closure, on columns that are rays and under a lateral shrinkage law. A
multiplier costs no color: it takes one of a cell nearby with which it shares no
row. Under the column closure with the columns along an axis the count is then
`13 b + 24`, which is `13 (NC + 1) + 24` where a cell carries its masses and its
energy alone.

Where every direction the closure holds is a coordinate axis, a node's coordinate
that it never moves is left out of the Jacobian's columns: the coordinates of a
pinned node, the one across the columns, the one a slip wall or a symmetry plane
holds (a lateral shrinkage law moves every node across the columns, so there that
coordinate stays in). No color and no evaluation is spent on it, and of its row and
its column the pattern keeps the diagonal alone, stored as zero. It keeps its value
through the solve, so its column multiplies nothing in a step. The dense reference
(§11.7) differentiates it like the others: leave its column out of a comparison.

A tiling is kept where every other column takes a color, no two columns of a
color share a row, and the count equals the largest row of the pattern, the
least any coloring can take. Elsewhere the columns are colored greedily,
keeping the best of four vertex orders: on a line, on hexahedra two faces out (those
of a moving mesh among them), under a prescribed mesh velocity, on a moving mesh that
carries the deformation gradient (whose rows read the multipliers beside all that a
cell's other rows read), on an unstructured mesh, and where the tiling fails its check
(an annulus whose ring of cells is no multiple of the tiling's period, a lattice too
thin for the stencil). The two colorings give the same Jacobian to round-off.

On the Douglas fir section with its grain (14 components) and its mesh fixed the
tiling takes 75 colors at every mesh size, evaluated in 4 passes of 19, where the
greedy coloring takes 90 in 4 passes of 23. On the section moving under the column
closure it takes 219, at 20 × 10, 100 × 50 and 200 × 100 cells alike, in 10 passes of
22; on a slab of 20 × 10 cells with as many components the greedy coloring takes 256.

The colors are evaluated in batches of at most 24 per dual-number residual
(`MAX_CHUNK`), so a Jacobian costs a few residual evaluations whatever the mesh
size. The preparation runs once, in `setup`; each evaluation then reuses it at
any state and time. For scale: the
PMMA-on-Kaowool deck of Chapter 10 at 15 PMMA cells (46 cells, 3
components) takes 12 colors on a fixed mesh (184 unknowns), and 30 on a
moving mesh with radiative transfer and the correction (372 unknowns). Each
radiation family adds two colors: a diffuse heater has two families (the two
hemispherical fluxes), a collimated one three and a three-direction cone five.

Because the derivatives of the material properties enter through dual
numbers, every property function is evaluated at dual-number arguments: a
property given as a function (`CallableProperty`, `StateDependentProperty`)
must be written generically, without restricting its argument to `Float64`
(Chapter 3, Technical Reference §4).

Under a variable cross section the area and lateral-rate rows depend on every
cell; they are colored by their diagonal alone, and their entries are
assembled after the colored pass from column sums of the history rows, which
the colored pass gets exactly. The columns of the area and of its lateral rate are
colored with the others, since other rows read them. In the tiling of a lattice that
moves under a lateral shrinkage law the area takes one color more, and the lateral
rate shares the color of a history unknown, which no row that reads the rate reads:
`13 (NC + 3) + 2 × 24 + 1` colors, 127 for three components.

### 11.2.3 How the integrator uses it

`Rodas5P` evaluates the Jacobian at every step; `FBDF` and `KenCarp4` reuse
it across steps as their Newton iterations allow. Where a method needs the
time derivative of the right-hand side, it is a finite difference
(`AutoFiniteDiff()` in every policy); the Jacobian itself is never a finite
difference. The integrator's Jacobian must be allocated from the prototype
(`jac_prototype`), which the integrator does from what `solve` hands it.

---

## 11.3 Integrator policies

A policy, an `IntegratorPolicy`, is a method together with the two rules that
are part of its contract with the package's callbacks:

| Constructor | Method | Restart after an event | Observer flag |
|---|---|---|---|
| `rodas5p_policy(ls; restart = :heuristic)` (the default) | `Rodas5P`, Rosenbrock, the exact Jacobian every step | `:heuristic` (or `:forced_dt`, `:solver_chosen`) | `:clear` |
| `fbdf_policy(ls)` | `FBDF`, variable-order backward differentiation | `:forced_dt` | `:clear` |
| `kencarp4_policy(ls)` | `KenCarp4`, singly diagonally implicit Runge–Kutta, raw error estimate | `:solver_chosen` | `:keep` |

`ls` is the linear solver (§11.4); when it is omitted the policy takes the
default of the mesh and of its state, `default_linear_solver(topology, layout)`, chosen
when the integrator is built. All three
run with the colored Jacobian and `AutoFiniteDiff()` for the time derivative; the test
suite runs each on a
moving mesh in both energy forms and through deactivation events.

```julia
sol = solve(problem; integrator_policy = fbdf_policy())
sol = solve(problem; integrator_policy = kencarp4_policy())
sol = solve(problem; integrator_policy = rodas5p_policy(; restart = :forced_dt))
```

### 11.3.1 The restart rule

An event that modifies the state (a deactivation, Chapter 10) leaves the
integrator at a state its last step size knows nothing about. The policy
names the step it proposes there:

- `:heuristic` proposes the integrator's own initial-step estimate at the
  state the event left (two right-hand-side evaluations). It rejects fewer
  steps after an event than keeping the step, and keeps the mass ledger
  closer than either other rule; it is the default policy's.
- `:forced_dt` proposes `DT_AFTER_EVENT` (1e-6 s), the FBDF policy's, since
  FBDF restarts at order one after an event.
- `:solver_chosen` keeps the integrator's own proposal, the KenCarp4
  policy's.

### 11.3.2 The observer-flag rule

The callback machinery raises the integrator's derivative-discontinuity flag
before every callback. A per-step observer (the progress bar, the
conservation recorder, a `DiscreteCallback` of yours passed as `callback`)
changes nothing, so the policy decides what the flag means after it:

- `:clear` clears it, so a read-only observer is numerically inert. FBDF
  with the flag raised would restart at order one on every step; Rodas5P
  rebuilds its Jacobian every step, so the flag changes nothing for it and
  the policy clears it.
- `:keep` leaves it raised: the integrator re-evaluates the derivative at the
  accepted state, which is the KenCarp4 policy's contract.

KenCarp4's interpolant is the cubic Hermite of a step's ends and their
derivatives on the differential rows, started from that re-evaluated
derivative. In a fast mode, such as the surface cell's pore gas exchanging with
the reservoir, the re-evaluation carries the stage solve's residual amplified
by the step over the mode's time scale, and the interpolant spreads it between
the step's ends. The algebraic rows (the node velocities or the closure's
multipliers, the radiative face fluxes, the cross section under lateral shrinkage) are
interpolated linearly between
the ends, which leaves them off the values their constraints give at the
interpolated differential rows; the cross section sets every cell's pore
volume, and with it the pore pressure. The saved states, and the conservation
recorder's quadrature points where it reads the interpolant (the temperature
form), therefore start each step's interpolant from the method's own
derivative, the end derivative of the step before, unless an event moved or
modified the state there, and take the algebraic rows from their constraints.
On a step an event ends or modifies, the saved states keep the integrator's
own interpolant, the one the event was located on, while the recorder's points
are corrected as on any other step. The trajectory is the same either way. On
example 07 at 70 cells under KenCarp4, the mass-loss rate at the saved states
then matches the rate of the saved total mass to 1.1e-3 g/(m²·s) rms, as under
Rodas5P, against 0.48 g/(m²·s) from the re-evaluated derivative (measured).

`solve` applies the rule inside each discrete callback you pass, after its
`affect!`, so a read-only callback leaves the trajectory unchanged under
every policy (a test asserts identical step sequences with and without one).
A callback must therefore not modify `integrator.u`: observers are read-only
(Chapter 8). A continuous callback's event raises the flag as any event does.

### 11.3.3 The Newton-failure step cap

For the Newton-based policies (FBDF, KenCarp4), after an accepted step whose
nonlinear solves needed retries, the proposed step stays at or below
`FAILURE_MEMORY_GROWTH` (1.25) times that step for the next
`FAILURE_MEMORY_STEPS` (20) accepted steps. A Rosenbrock method has no
nonlinear iteration, so the cap never engages under the default policy.

### 11.3.4 Choosing a policy

Leave the default unless you have a reason. `fbdf_policy` and
`kencarp4_policy` are there for comparison and for problems where a
multistep or an SDIRK method is preferred; on the 46-cell fixed-mesh deck of
§11.2.2 under surface absorption over 300 s, at the default tolerances, the
three policies agree on the final temperatures within 1e-3 K (measured for
this chapter). An `IntegratorPolicy` of your
own is built as `Pyrolysis.Integration.IntegratorPolicy(alg, restart,
observer_flag, restart_dt)`, with any OrdinaryDiffEq method that accepts a
mass matrix and a user Jacobian; only the three constructors above are
tested.

On a mesh of two dimensions the default holds as well. On the Douglas fir
section with its grain at 5,000 cells over 600 s, at `DOUGLAS_FIR_SOLVE`'s
tolerances and `pressure_tolerance = 10` Pa, each policy's errors against
`Rodas5P` at a hundredth of those tolerances (§8.2):

| Policy and tolerances | Accepted / rejected steps | Jacobians | Factorizations | Its errors against `Rodas5P`'s at the deck's tolerances |
|---|---|---|---|---|
| `Rodas5P`, the deck's | 1,666 / 24 | 1,666 | 1,690 | the bar |
| `KenCarp4`, the deck's | 1,130 / 30 | 432 | 710 | the peak mass-loss rate 22 times, its time 5.1 times, a pyrolysis gas's inventory 4.9 times |
| `KenCarp4`, a tenth | 2,327 / 44 | 378 | 910 | a pyrolysis gas's inventory 5.2 times, air's 2.4 times, the peak 1.2 times |
| `FBDF`, the deck's | 3,341 / 127 | 234 | 756 | all below; water vapour's inventory 0.66 times |
| `FBDF`, 2.7 times | 2,603 / 64 | 243 | 567 | all at or below, water vapour's inventory at the bar (interpolated between the deck's tolerances and ten times them) |

`KenCarp4` does not reach `Rodas5P`'s accuracy at any tolerance tried; its
errors in the two inventories do not fall with the tolerance. `FBDF` reaches
it at 2.7 times the deck's tolerances and there runs in 0.63 of `Rodas5P`'s
wall time (1,151 s against 1,833 s, each alone on one core with one BLAS
thread), but its energy and water-vapour ledgers close to 1.9e-6 and 1.7e-6
(the enthalpy form, with the conservation recorder), above the 1e-6 to which
the package's tests hold this deck's ledgers.

---

## 11.4 The linear solver

The integrator solves its Newton (Rosenbrock stage) systems with
`W = J − M/(γΔt)`; the policy's linear solver names the method. A policy
built without one takes the default of the mesh and of its state when the
integrator is built, `default_linear_solver(topology, layout)`:

| Mesh | Default |
|---|---|
| a line, fixed or moving | `StructuredKLU()` |
| two or three dimensions, fixed or under a prescribed mesh velocity | `StructuredUMFPACK()` |
| two or three dimensions, moving with the solid under either closure | `SplitUMFPACK()` |

`default_linear_solver(topology)` knows the mesh alone and gives the first two. A
policy built with a solver keeps it on every mesh.

### 11.4.1 `StructuredKLU`, the default on a line

`StructuredKLU(inner = KLUFactorization(check_pattern = false))` is KLU on the
entries of `W` that have been nonzero at some step of the solve. The Jacobian's
prototype holds every entry the connectivity allows, most of which are zero at
any one step, and `W` has its structure (a mass matrix that is not a multiple of
the identity forms `W` in place on it); KLU factors a stored zero like any other
entry, so factoring `W` on that structure carries the fill of entries that never
matter. `StructuredKLU` keeps
the union of the prototype's entries that have been nonzero in the solve,
with the diagonal, copies each fresh `W` into a matrix of that structure and
refactors it numerically; a nonzero outside the union grows it and triggers
one fresh analysis, on one fill-reducing ordering of the prototype taken once
(AMD) with KLU's block triangular form of the union. The union only grows, so
the analyses stop once every entry the solve reaches has appeared. Once
`integrate` has bound the solve's per-row absolute tolerances `τ`, an entry
outside the union stays out while `|w_ij| τ_j ≤ ε |w_ii| τ_i`, `ε` the machine
epsilon: to first order it moves unknown `i` by at most `ε |x_j|/τ_j` of its
tolerance.

### 11.4.2 `StructuredUMFPACK`, the default on a fixed mesh of two or three dimensions

`StructuredUMFPACK()` puts the same union and the same tolerance rule in front
of UMFPACK, SuiteSparse's multifrontal LU as SparseArrays bundles it with
Julia. Each grown union is analysed and factored afresh, its columns ordered by
AMD of its own pattern under UMFPACK's symmetric strategy, which orders the rows
as the columns and pivots on the diagonal where it can (the union always holds
the diagonal). A fresh `W` within the union is factored numerically on the
union's analysis, its pivots chosen afresh. The factors a growth or a
factorization supersedes are freed at once: the garbage collector does not
count the memory UMFPACK holds and would leave them to a later pass. UMFPACK has
no block triangular form, and the constructor takes no option. Each analysis
and factorization runs the process's BLAS on one thread and restores the count
it found, so its results do not depend on the machine's thread count (§8.4).

Where a factorization finds `W` singular, or the right-hand side is not finite,
each of the structured solvers, `SplitUMFPACK` too, returns a solution that is not
finite, the one failure signal the integrator reads: it rejects the step.

Whether KLU or UMFPACK is faster follows the union. Under KLU's block triangular
form the early unions split into many blocks, which KLU factors apart and
UMFPACK, having no such form, factors as one; as the union grows one block takes
in most of the unknowns, and UMFPACK factors it faster. On the Douglas fir
section with its grain (§8.2) and its mesh fixed, the refactorization of the run's
own union at each time, alone on one core with one BLAS thread:

| The union at | 5,000 cells, `StructuredKLU` | 5,000 cells, `StructuredUMFPACK` | 2×10⁴ cells, `StructuredKLU` | 2×10⁴ cells, `StructuredUMFPACK` |
|---|---|---|---|---|
| 1 s | 0.35 s | 2.05 s | 4.35 s | 52.3 s |
| 10 s | 0.57 s | 0.73 s | 9.16 s | 12.4 s |
| 30 s | 1.22 s | 0.50 s | 22.8 s | 5.72 s |
| 60 s | 1.32 s | 0.42 s | 23.4 s | 4.00 s |
| 600 s | 1.60 s | 0.42 s | | |

Over a run of minutes the default is the faster; name `StructuredKLU()` on a
fixed mesh of two dimensions for a run that ends within the first seconds of heating:

```julia
sol = solve(problem; integrator_policy = default_policy(StructuredKLU()))   # KLU on any mesh
```

### 11.4.3 `SplitUMFPACK`, the default where a closure moves a mesh of two or three dimensions

On a mesh of two or three dimensions that moves with the solid the state holds the
mesh's unknowns beside the physics': the node positions, the closure's multipliers
and, where it carries them, the cells' deformation gradients. The physics' rows depend
on them only weakly, but factored with the rest those entries bring in about half of
the whole union's factors.
`SplitUMFPACK()` passes `W` through the union and the tolerance rule of
`StructuredUMFPACK` and factors two blocks of the union apart, by UMFPACK: the physics'
rows on the physics' unknowns, and the mesh's rows on the mesh's. It keeps the mesh's
rows on the physics' unknowns as a matrix and leaves the physics' rows on the mesh's
out of both factorizations.

A solve is then an iteration, GMRES on the whole union, from zero and without
restart, preconditioned by the two blocks: the physics' first, then the mesh's with the
physics' solution in its rows. Every row of the residual counts in units of its
diagonal times its absolute tolerance. The iteration stops where its estimate of the
residual has fallen to `1e-9` of the right-hand side (`SPLIT_TOLERANCE`), in at most 10
products with `W` (`SPLIT_PRODUCTS`). That estimate is the residual in exact arithmetic
alone, so the solve forms the solution's own residual with one product more, and keeps
the solution where that is within `1e-8` of the right-hand side (`SPLIT_ACCEPT`).
Where the iteration does not converge in its products, the check refuses its solution
or a block does not factor, the solve factors the whole union and takes its solution
from those factors, as do the other solves of the same `W`; where the union itself is
singular the solution returned is not finite (§11.4.2). The three limits are constants
of `Pyrolysis.Integration`; no keyword sets them. `sol.statistics` keeps two
counts: `linear_products`, the products, the checks' among them, and
`whole_factorizations`, the matrices factored whole. Under any other linear solver both
are zero.

At each growth of the union the physics' block is analysed under two orderings, AMD
and METIS, and the analysis that counts fewer entries in the factors is kept; which one
that is changes with the union. The mesh's block is ordered by AMD. A fresh `W` within
the union is factored on the analyses at hand, and every analysis and factorization
runs on one BLAS thread, as in §11.4.2.

On the Douglas fir section with its grain, moving over 600 s under `DOUGLAS_FIR_SOLVE`'s
tolerances at `pressure_tolerance = 10` Pa, a solve that the iteration serves takes 4.99
products on average at 20 × 10 cells and 5.02 at 40 × 20, the check's among them, and 6
at most. One of the 1,308 matrices is factored whole at 20 × 10, and none of the 1,448
at 40 × 20. The largest residual of a solution, in the solver's units, is 6.3e-9 of the
right-hand side at 20 × 10 and 1.0e-9 at 40 × 20. On nine small decks that move over
20 s (slabs of 4 × 8 to 40 × 20 cells, meridian sections, a sector, a box of hexahedra)
a solve takes 3.00 to 3.17 products on average and 4 at most, and no matrix is factored
whole. With `StructuredUMFPACK()` named, the section at 20 × 10 takes 1,240 accepted and
66 rejected steps over the 600 s against the split's 1,237 and 71, and every field of its
end state is within 5.8e-7 of the split's, over the field's largest value. The entries
of the factors on the same section:

| The factors at | 20 × 10, `StructuredUMFPACK` | 20 × 10, `SplitUMFPACK`: physics and mesh | 100 × 50, `SplitUMFPACK`: physics and mesh |
|---|---|---|---|
| 1 s | 386,000 | 155,000 and 24,500 | 11.4 million and 2.0 million |
| 60 s | 559,000 | 284,000 and 24,600 | 20.9 million and 2.1 million |

The gain is in the factorizations and in the memory of their factors. A solve on a `W`
already factored costs more than a back-solve on the whole union's factors, since every
product of the iteration comes with a back-solve on each block.

The union filter of the default solve of such a mesh reads the structure of the
integrator's own `W` and keeps no copy of it: beside the union and the factors it holds
a bit for each stored entry of `W` and at most three numbers for each unknown, 0.13 MB
beside a `W` of 9.5 MB on the section at 20 × 10. On a line, on a fixed mesh, under a
prescribed mesh velocity and where a policy names `SplitUMFPACK()`, the filter keeps a
copy of the structure as well, 16 bytes a stored entry; the steps and the values of a
solve are the same with it and without.

A policy built with `SplitUMFPACK()` uses it on every mesh. Under a prescribed mesh
velocity the node velocities stand in the mesh's block where the multipliers stand
otherwise. On a mesh at rest every unknown is the physics', so the first block is the
whole union and a solve takes two products, the iteration's and the check's, which
`StructuredUMFPACK()` does without.

```julia
sol = solve(problem; use_ale = true)     # a mesh of two or three dimensions: SplitUMFPACK
sol.statistics.linear_products / sol.statistics.linear_solves    # products a solve
sol.statistics.whole_factorizations      # matrices factored whole
sol = solve(problem; use_ale = true,     # the whole union, factored at every step
            integrator_policy = default_policy(StructuredUMFPACK()))
```

### 11.4.4 Other factorizations

Any LinearSolve factorization of a `SparseMatrixCSC` is passed as the policy's
argument; no extension is involved. It factors `W` as the integrator forms it,
on the prototype's structure, with no union: at the 600 s state of the Douglas
fir section on a fixed mesh of 5,000 cells `UMFPACKFactorization()` takes about twice the time
of `StructuredUMFPACK`'s factorization and `KLUFactorization()` about six times
`StructuredKLU`'s. `UMFPACKFactorization()` and plain `KLUFactorization()` are
the ones the test suite runs (repeated solves under each are bit-identical, and
a deactivating solve under UMFPACK deactivates the same cells at the same times
to `1e-6`); under `UMFPACKFactorization()` the last bits follow the process's
BLAS thread count, which it leaves as it finds it:

```julia
using LinearSolve: UMFPACKFactorization, KLUFactorization

sol = solve(problem; integrator_policy = default_policy(UMFPACKFactorization()))
```

### 11.4.5 Linear solve and deactivation

Deactivation keeps the state size and the pattern, and a dead row is an
identity row (Chapter 10), so nothing about the linear solve changes through
burnout: the structured solver's union keeps its entries, and the factorization
its structure.

---

## 11.5 Tolerances, step limits and the domain test

The tolerances and step limits are independent of the policy and the linear
solver:

| Keyword | Default | Meaning |
|---|---|---|
| `abstol` | `1e-8` | The temperature rows' absolute tolerance [K]; the other rows take theirs from it, `reltol`, `threshold` and `pressure_tolerance`. |
| `reltol` | `1e-6` | Relative tolerance, every row but the node positions, which are held to their absolute tolerance alone. |
| `threshold` | `1e-2`; with `deactivation` at an order other than one `conversion_threshold/10` | The deactivation threshold, which also scales the mass tolerances. |
| `maxiters` | `1_000_000` | Maximum integration steps. |
| `dt` | `problem.dt_initial` | The first step [s]; the fixed step with `adaptive = false`. Also scales the velocity and multiplier tolerances. |
| `adaptive` | `true` | Adaptive stepping. |
| `dtmin` | `1e-12` | Minimum step [s]. |
| `dtmax` | `Inf` | Maximum step [s]. |

The absolute tolerances are per row: a condensed mass row `reltol · threshold`
times the cell's initial condensed mass; a gas mass row an equal share of
`pressure_tolerance` among the gases (§8.3); a temperature row `abstol`; an enthalpy
row (`energy_state = :enthalpy`) `threshold` times the cell's initial
condensed mass, a reference heat capacity and `abstol`, so a cell at the
threshold resolves its temperature as the temperature form does; a
radiation row `reltol` times the largest radiation arriving from outside or
`σT⁴` of the hottest initial cell, whichever is larger; a node
position coordinate `reltol · threshold` times the smallest initial extent
along its axis of the cells around it on a line and under a prescribed mesh
velocity, and its velocity that over `dt`; where the column or the potential
closure moves the mesh, a node position coordinate `reltol` times that extent
and the multiplier of a cell `reltol` times the square of the cell's smallest
initial extent, over `dt`. `setup` builds the vector (`cp.abstol`; §8.3).

**The domain test.** `DomainCheck` is the integrator's `isoutofdomain`
test. It reads only the proposals the error test accepts, and rejects one,
cutting the step by the controller's smallest factor, when it is
inadmissible (a live component mass more negative than its tolerance, a live
cell at or below absolute zero, on a moving mesh a cell whose map has a
non-positive Jacobian determinant at a corner, crossed nodes on a line, a
non-positive cross section),
when under gas transport a cell's porosity leaves `[0, 1]` by more
than its mass tolerances allow, or when an algebraic row's residual exceeds
`reltol` times its own equation's scale plus its unknown's absolute
tolerance. After more than 50 consecutive constraint rejections
(`MAX_CONSTRAINT_REJECTIONS`) the solve ends with `:Failure` and a warning. The largest
scaled constraint residual of the accepted states is reported as
`sol.statistics.largest_constraint_residual` (one or below passes). A
fixed-step solve (`adaptive = false`) runs no domain test; its first accepted
state that is inadmissible ends it with `:Failure`.

Loosening tolerances (`reltol = 1e-4`) speeds up exploratory runs; tighten
them for convergence and validation studies (Technical Reference §18). The
mass is conserved exactly whatever the tolerance, since the masses are the
states; the energy closes to the integrator's tolerance in the temperature
form and to round-off in the enthalpy form (Technical Reference §16). Under the
split linear solve (§11.4) what closes to round-off elsewhere closes to the
residual that solve accepts.

---

## 11.6 Loading and using extensions

Optional functionality is delivered through Julia's package-extension system.
Two extensions ship:

| Extension | Trigger (`using ...`) | Attaches | Optional dependency |
|---|---|---|---|
| `PyrolysisPlotsExt` | `Plots` (or `RecipesBase`) | `plot(sol; kind = ...)` recipes | `RecipesBase` |
| `PyrolysisVTKExt` | `WriteVTK` | the method of `write_vtk(sol, path; fields = (:T, :ξ, :m))`, which also takes `:P`, `:φ` and `:p` | `WriteVTK` |

```julia
using Pyrolysis, Plots

sol = solve(problem)
plot(sol)                      # the surface temperature (kind = :surface_T, the default)
plot(sol; kind = :mlr)         # the mass-loss rate, sol.mass_loss_rate
plot(sol; kind = :heatmap)     # T over time and cell index
```

Any other `kind` raises an `ArgumentError` naming the three. Chapter 9 shows
the plots and how to draw depth profiles by hand.

`write_vtk` writes the snapshots of a solve on a mesh of two or three
dimensions (§8.12) for ParaView: one unstructured-grid file `<path>_<k>.vtu`
per snapshot `k`, its cells (quadrilaterals or hexahedra) on the snapshot's node
positions with cell data, and a time index `<path>.pvd` that lists them; it
returns the paths written. The arrays are named in ASCII, one per component
(by its index where the component's name is not ASCII): `T` [K], `xi_<component>`
[kg/m³] and `m_<component>` [kg; for the mesh's cross-section measure in two
dimensions], and of the snapshot's pore state (§9.4) `P` [Pa], `phi` and one
`p_<gas>` [Pa] per gas component, with an array `active` (1 for a live cell, 0 for a
dead one); `fields` chooses among `:T`, `:ξ` and `:m`, written by default, and `:P`,
`:φ` and `:p`. `T`, `xi_*`, `P`, `phi` and `p_*` are `NaN` in a dead cell; a material
without gas has `P` and `phi` `NaN` in every cell and no `p_*`. Each file's field data
name the mesh:
`coordinates`, the coordinate system's name (`Planar`, or `Cylindrical` for a
meridian section), and `cross_section`, its measure at the snapshot (the depth [m]
of a planar mesh of quadrilaterals, which a lateral shrinkage law changes, the wedge
angle [rad] of a meridian section, 1 for hexahedra).

```julia
using Pyrolysis, WriteVTK

sol = solve(problem)                # a problem on a mesh of two or three dimensions
write_vtk(sol, "out/slab")          # out/slab.pvd and out/slab_<k>.vtu; open the .pvd in ParaView
write_vtk(sol, "out/slab_T"; fields = (:T,))
write_vtk(sol, "out/slab_gas"; fields = (:T, :P, :φ, :p))   # with the pore state
```

A meridian section is written as it is solved, a flat mesh with its positions
`(r, z)` written as `(r, z, 0)`: the file's x axis is the radius and its y axis the
axis of revolution. To see the body in ParaView, apply **Extract Surface** to the
reader (the extrusion takes a surface, not the reader's unstructured grid) and then
**Rotational Extrusion** with its **Rotation Axis** set to `(0, 1, 0)`, the file's y
axis (the filter's default is z). The extrusion sweeps the section's outline and
carries the cell data to the surface it makes. Its **Angle** (360° by default) below
the full turn, 270° say, leaves the body open, with the section drawn on its two cut
faces, and **Resolution** sets the number of angular steps.

Other keywords of `write_vtk` go to WriteVTK's `vtk_grid`: by default the data are
compressed and appended in binary; `append = false, ascii = true` writes them as
text, where WriteVTK writes the name `coordinates` holds as plain text, which
ParaView's reader does not take as field data: it then reads none of the file's field
data. Without WriteVTK loaded, `write_vtk` raises an error that names the package to
load (`using WriteVTK`). A line is refused: its fields are `sol.T` and
`get_profile`.

Linear solvers need no extension: `LinearSolve` is a dependency, so any of
its factorizations is passed to a policy's constructor
(§11.4). Sensitivity analysis needs none either: Chapter 13 takes finite
differences of ordinary `solve` calls, and Technical Reference §17 covers the
theory.

---

## 11.7 Checking the Jacobian against the dense reference

The colored Jacobian has a reference: `dense_jacobian(def, ws, u, t)`
differentiates every column of the residual by dense forward-mode automatic
differentiation, without the pattern or the coloring. Two checks follow from
it, both through `Pyrolysis.Internal`: that the pattern contains every
structurally nonzero entry (`missing_entries`), and that the values agree
(`compare_entries`, per entry with a row-magnitude floor, so a missing
coupling in a small-magnitude row cannot hide behind the matrix maximum).
The test suite runs both on every configuration; you need them only for a
residual you have extended or a state you suspect. On a moving mesh of two or
three dimensions both hold outside the columns of the coordinates the closure
never moves, which the pattern leaves out (§11.2.2).

```julia
using Pyrolysis, Pyrolysis.Internal

cp = setup(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER)
sol = integrate(cp; min_thickness = 1e-3)

# A saved state after the burnout: the mask of its time first.
k = lastindex(sol.t)
u, t = sol.raw_solution.u[k], sol.t[k]
replay_events!(cp.deactivation, cp.def.layout, t)

J = jac_prototype(cp.jacobian)            # the pattern's structure, zero values
jacobian!(J, cp.jacobian, u, t)           # the colored Jacobian
J_ref = dense_jacobian(cp.def, cp.ws, u, t)

isempty(missing_entries(J_ref, jacobian_pattern(cp.def)))   # true
r = compare_entries(J, J_ref; rtol = 1e-12)  # (passed, max_abs_dev, worst_ratio, worst_index)
r.passed                                     # true
```

`compare_entries` reports; it does not throw. `replay_events!` sets the
layout's mask to the one a state saved at `t` had (every event at or before
`t` applied); a state from a solve without deactivation needs no mask. The
dense reference costs one dual-number pass per batch of columns over the
whole state, so keep it to small meshes.

---

## 11.8 Custom loops: `setup` and `integrate`

`solve(problem; kwargs...)` is three steps: `validate_problem(problem)`,
`cp = setup(problem; ...)`, and
`integrate(cp; ...)`. The two halves are exported, so you can set a problem
up once and integrate it several times, or drive the integration yourself.

| `setup` (what the problem is) | `integrate` (how it is run) |
|---|---|
| `energy_state`, `reltol`, `abstol`, `threshold`, `pressure_tolerance`, `use_ale`, `radiation_model`, `correction`, `lagrangian`, `deactivation`, `band`, `sources`, `time_scale` (the first step, `solve`'s `dt`), `closure` and `slip` (a mesh of two or three dimensions, §8.7), `history` and `deformation` (`setup`'s alone, §16.7.2) | `u0`, `maxiters`, `dt`, `adaptive`, `dtmin`, `dtmax`, `saveat`, `callback`, `min_thickness`, `integrator_policy`, `progress`, `started` (the time the reported solve time counts from), `surface`, `back` and `outflow` (the tags of the solution's surface and back series and of its mass loss, §9.2), `snapshots` and `snapshot_file` (the kept states of a mesh of two or three dimensions, §8.12), `probes` (§9.1) |

`setup` returns a `PreparedProblem`: the problem, the definition the residual
reads (`cp.def`), its buffers (`cp.ws`), the consistent initial state
(`cp.u0`), the relative tolerance and the absolute-tolerance vector, the
colored Jacobian (`cp.jacobian`), the initial temperatures and masses, and
the deactivation state (`cp.deactivation`, `nothing` without deactivation).
Building the colored Jacobian is the expensive part of `setup`, so a study
that integrates one problem several ways sets it up once:

```julia
cp = setup(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER)
sol_rodas = integrate(cp; min_thickness = 1e-3)
sol_fbdf  = integrate(cp; min_thickness = 1e-3,
                      integrator_policy = fbdf_policy())
```

Every call starts with every cell live, every layer before its first
estimate and the caloric inversion from the set-up temperatures, so
repeated integrations of one `PreparedProblem` are bit-identical. `integrate(cp;
u0 = u)` starts from another state; its algebraic rows must be consistent,
which `consistent_state!(u, cp.def, cp.ws, t)` ensures, and an inadmissible
`u0` is refused with an `ArgumentError`.

**Driving OrdinaryDiffEq yourself.** The residual and the Jacobian are
plain functions of the state, reachable through `Internal`:
`residual!(du, u, cp.def, t, cp.ws)` and `jacobian!(J, cp.jacobian, u, t)`.
A hand-written integration wraps them in the `(du, u, p, t)` shape
OrdinaryDiffEq expects, with the layout's mass matrix:

```julia
using Pyrolysis, Pyrolysis.Internal
using OrdinaryDiffEq: ODEFunction, ODEProblem, Rodas5P, AutoFiniteDiff

cp = setup(problem; radiation_model = RADIATIVE_TRANSFER)  # a fixed mesh: no events, no motion
layout = cp.def.layout

rhs!(du, u, p, t) = residual!(du, u, cp.def, t, cp.ws)
jac!(J, u, p, t) = jacobian!(J, cp.jacobian, u, t)
f = ODEFunction(rhs!; mass_matrix = mass_matrix(layout),   # the radiation rows are algebraic
                jac = jac!, jac_prototype = jac_prototype(cp.jacobian))
ode = ODEProblem(f, copy(cp.u0), problem.tspan)
raw = solve(ode, Rodas5P(autodiff = AutoFiniteDiff(), linsolve = StructuredKLU());
            abstol = cp.abstol, reltol = cp.reltol)

T_end = [raw.u[end][energy_index(layout, i)] for i in 1:n_cells(layout)]
```

`solve` is the SciML ecosystem's common `solve` function, so `using
Pyrolysis` beside `using OrdinaryDiffEq` names one function. A loop of your
own has none of what `integrate` adds: no domain test, no deactivation
events, no thickness stop, no observers and no `PyrolysisSolution`; it suits
a fixed mesh without events, or experiments on the residual. It takes the
linear solver it is given, with no mesh default: on a mesh of two or three
dimensions pass `StructuredUMFPACK()`, `integrate`'s own choice on a fixed one.
On a mesh that moves with the solid `integrate` takes `SplitUMFPACK()` and tells it
which unknowns are the mesh's. Where nothing tells it, it counts every unknown as the
physics', factors the whole union as `StructuredUMFPACK()` does and spends two products
a solve on top (§11.4.3). Without `integrate` the solve's tolerances are not bound
either, so every nonzero of `W` counts in its union. A loop that holds its integrator
(`init`) can bind both as `integrate` does, with
`bind_mesh_unknowns!(integrator, layout)` and
`bind_tolerances!(integrator, cp.abstol)` of `Pyrolysis.Integration`.
A policy built without a linear solver holds a marker that
`integrate` resolves for the mesh, so its `alg` is not a method OrdinaryDiffEq
can run alone; build the policy with its solver to reuse its method here
(`rodas5p_policy(StructuredUMFPACK()).alg`). The energy row
holds the temperature in the temperature form and the enthalpy inventory
under `energy_state = :enthalpy`; for the temperatures and every other
derived field, evaluate the residual and read `cp.ws.derived` (`T`, `ξ`, `m`,
`V`, `x`, …), or let `integrate` build the solution.

The residual is a pure function of `(u, t)` given the definition: it writes
only into the buffers of `cp.ws`. The definition is immutable apart from the
layout's mask (which events set) and the layer times of a bound correction
(which the layer-time event sets); `integrate` resets both at its start.

---

## 11.9 The `Internal` umbrella

### 11.9.1 What it re-exports

The top-level `Pyrolysis` namespace exports a curated surface (Chapter 16).
`Pyrolysis.Internal` re-exports every symbol the submodules export (Materials,
Properties, BoundaryConditions, Physics, Meshes, States, Kernels, Closures,
Assembly, Deactivation, ColoredJacobian, Problem, Outputs, Integration) in one
namespace; a name two submodules export as different objects is left out and
reached through its submodule (`Pyrolysis.Meshes.X`).

```julia
using Pyrolysis.Internal   # everything the submodules export, in one place
```

| Area | Names |
|---|---|
| The residual (Assembly) | `residual!`, `ResidualDefinition`, `ResidualWorkspace`, `buffers`, `NoSources`, `VolumetricSources` |
| The Jacobian (ColoredJacobian) | `ColoredJacobianCache`, `jac_prototype`, `jacobian!`, `jacobian_pattern`, `color_count`, `dense_jacobian`, `missing_entries`, `compare_entries` |
| The layout (States) | `StateLayout`, `state_length`, `mass_index`, `energy_index`, `history_index`, `deformation_index`, `position_index`, `velocity_index`, `multiplier_index`, `radiation_index`, `radiation_rows`, `has_radiation`, `area_index`, `lateral_rate_index`, `cell_rows`, `node_rows`, `is_differential`, `mass_matrix`, `DerivedState`, `derive!` |
| The integration (Integration) | `consistent_state!`, `inadmissible`, `DomainCheck`, `IntegratorPolicy`, `DT_AFTER_EVENT`, `FAILURE_MEMORY_GROWTH`, `FAILURE_MEMORY_STEPS`, `default_linear_solver`, `CORRECTION_BAND` |
| Deactivation | `CellDeactivation`, `DeactivationEvent`, `deactivate!`, `threshold_margin`, `top_live_cell`, `replay_events!` |
| The mesh motion (Closures) | `BalanceRowClosure`, `PotentialClosure`, `LayerCorrection`, `residues`, `vanishes`, `EQUIDISTRIBUTION_TIME`, `ACTIVATION_TIME_FACTOR` |
| Meshes | `live_face`, `n_cells`, `n_nodes`, `n_faces`, `boundary_tags`, `boundary_faces`, `geometry!` |

Symbols reached through `Internal` are not part of the stable public API and
may move or change between minor releases; prefer the top-level exports in
production code. The meshes of two and three dimensions (`box_mesh`,
`cell_mesh`, and the polar `annulus_mesh` and `sector_mesh`) and their closure
(`PotentialClosure`, which with the columns a mesh declares is the column
closure) run through `solve` (§6.8): conduction, reactions and phase
changes on a fixed or a moving mesh, gas transport on a fixed one, and gas
transport and a lateral shrinkage law on one of two dimensions that moves under
the column closure. `Pyrolysis.Meshes.axis_faces(topology)` lists the axis faces of a
meridian section, and `Pyrolysis.Meshes.node_lines(topology, positions)` the
lines of nodes along a mesh's columns. Radiative transfer, the equidistribution
correction and deactivation are refused there, and element death
(`Pyrolysis.Deactivation.element_death!`) is a building block
`solve` does not call. The K-orthogonality report of the gas transport on such a
mesh is `Pyrolysis.Kernels.gas_orthogonality`, over the interior faces and the
boundary faces `Pyrolysis.Kernels.exchanging_faces` lists (§9.3), and the
two-point conduction of a mesh aligned with the transport is
`Pyrolysis.Kernels.TwoPoint` (§11.2.1).

### 11.9.2 Reading a set-up problem

A `PreparedProblem`'s definition `cp.def` holds the state layout (`layout`), the
state setup (`setup`: the mesh topology with its pinned and Lagrangian
nodes, the material, its caloric laws, the per-cell reference data, the
caloric extension, the gas transport `setup` chose from the material, and
`mask`, the `ComponentMask` of the components each cell holds, `nothing`
when every cell holds every component, §7.1.4),
the kernels in assembler order (`kernels`), the mesh closure (`closure`,
`nothing` on a fixed mesh; its `correction` is the bound correction of
Chapter 10) and the external sources (`sources`).

The layout places every unknown. On a line the state is a sequence of node
and cell blocks, node 1, cell 1, node 2, …, cell N, node N + 1, so the
Jacobian is banded: a node block holds the node's position and velocity on a
moving mesh and the radiative fluxes of the face at that node under
`RADIATIVE_TRANSFER`;
a cell block holds the component masses, the energy state and, under a
variable cross section, the conversion-history pair; the cross-section area
and its lateral rate close the vector. Read a raw state only through the
index functions:

```julia
layout = cp.def.layout
u = cp.u0
state_length(layout)                 # total unknowns
u[mass_index(layout, i, j)]          # mass of component j in cell i [kg]
u[energy_index(layout, i)]           # T [K] (or H [J] under energy_state = :enthalpy)
u[position_index(layout, n)]         # node n's position [m] (moving mesh)
u[velocity_index(layout, n)]         # node n's velocity [m/s] (moving mesh)
u[radiation_index(layout, n, 1)]     # I⁻ of the face at node n [W/m²] (radiative transfer; 2 is I⁺)
is_differential(layout)              # true on the rows with a time derivative
layout.mask                          # the live rows
```

Which configuration a problem gets follows from the problem and the
keywords, never from a mode argument: `use_ale` moves the mesh,
`radiation_model` adds the radiation rows, a permeable condensed component
selects lumped gas transport, a `lateral_shrinkage_law` adds the
cross-section rows, and `energy_state` picks the energy unknown (Chapter 7).

---

## 11.10 Quick configuration recipes

```julia
using Pyrolysis
using LinearSolve: UMFPACKFactorization

# (a) The default: Rodas5P, the colored Jacobian, the mesh's linear solver
#     (StructuredKLU on a line, StructuredUMFPACK on a fixed mesh of two or three
#     dimensions, SplitUMFPACK on one that moves with the solid).
sol = solve(problem)

# (b) Another integrator policy.
sol = solve(problem; integrator_policy = fbdf_policy())
sol = solve(problem; integrator_policy = kencarp4_policy())

# (c) Rodas5P with a forced restart step after each event.
sol = solve(problem; integrator_policy = rodas5p_policy(; restart = :forced_dt))

# (d) Another linear solver: the argument of a policy, kept on every mesh.
sol = solve(problem; integrator_policy = default_policy(StructuredKLU()))         # KLU behind the union
sol = solve(problem; integrator_policy = default_policy(StructuredUMFPACK()))     # UMFPACK behind the union
sol = solve(problem; integrator_policy = default_policy(UMFPACKFactorization()))  # no union
sol = solve(problem; integrator_policy = fbdf_policy(UMFPACKFactorization()))

# (e) Burnout on a moving mesh (Chapter 10); nothing about the solver changes.
sol = solve(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER)

# (f) Set up once, integrate twice.
cp = setup(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER)
sol1 = integrate(cp)
sol2 = integrate(cp; integrator_policy = fbdf_policy())
```

---

## 11.11 Cross-references

- The mass-matrix system, the policies and their rules, the domain test,
  `StructuredKLU`, `StructuredUMFPACK`, `SplitUMFPACK`, the colored Jacobian and its
  pattern, and the dense reference: **Technical Reference §15**.
- Deactivation, the correction and their defaults: **Chapter 10** and
  **Technical Reference §14** and **§11**.
- Building a problem and the configurations `setup` derives from it:
  **Chapter 7**.
- The `solve` keyword reference, callbacks and return codes: **Chapter 8**;
  the solution and post-processing: **Chapter 9**.
- Sensitivity workflows (finite differences of whole solves): **Chapter 13**
  and **Technical Reference §17**.
- Failure modes and performance: **Chapter 15**; the complete API and
  default-value tables: **Chapter 16**.

---

# 12. Parameter Sweeps

A *parameter sweep* runs the same base problem many times, each time with one or
more inputs changed, and reduces every run to a small summary. Pyrolysis.jl ships
a single harness for this, `parameter_sweep(problem, grid; modify, extract)`,
which builds a fresh problem at each grid point, solves it with `solve`, and
collects the result. This chapter explains how to build the grid, write the
`modify` and `extract` closures correctly (Pyrolysis types are immutable, so you
*rebuild* rather than mutate), run the sweep in parallel with `Distributed.jl`,
sweep the mesh and the solver settings, and tabulate the output. Sweeps give you
discrete maps of how outputs respond to inputs; for *derivatives* of outputs with
respect to inputs, take finite differences of whole solves (Chapter 13). For the
theory behind global/variance-based (Sobol) sensitivity built on top of this
harness, see Technical Reference §17.

> **Coordinate and symbol conventions.** `z = 0` is the back face (tag
> `:bottom` by default), `z = L` the exposed surface (tag `:top` by default); heat
> enters from the top.
> Arrhenius parameters are the pre-exponential `A_i` [s⁻¹], the activation energy
> `E_i` [J·mol⁻¹], and the heat of reaction `h` [J·kg⁻¹] with the **`h > 0`
> endothermic** convention (see Technical Reference §2 and §6).

---

## 12.1 The `parameter_sweep` function

The public entry point is exported from `Pyrolysis` and has this signature:

```julia
parameter_sweep(
    problem,
    grid;
    modify,                       # (base_problem, point) -> problem; required
    extract = identity,           # solution -> summary
    parallel = nworkers() > 1,    # Distributed.pmap when true, map otherwise
    solve_kwargs...,              # forwarded to every solve() call
) -> Vector
```

The harness only orchestrates; you supply the two closures that define *what
changes* (`modify`) and *what you keep* (`extract`). Its body is, in effect:

```julia
work = point -> extract(solve(modify(problem, point); solve_kwargs...))
points = collect(grid)
return parallel ? pmap(work, points) : map(work, points)
```

Key facts that follow directly from this implementation:

| Aspect | Behavior |
|---|---|
| Return value | A `Vector`, one entry per grid point, in `collect(grid)` order. Each entry is whatever `extract` returns (the full `PyrolysisSolution` by default). |
| Base problem | Never mutated. Each grid point gets its own problem from `modify`; it may share the base problem's mesh, which a solve never changes. |
| Grid materialization | `collect(grid)` runs first, so lazy iterators (e.g. `Iterators.product`) are realized into a concrete collection before dispatch. |
| `solve_kwargs` | Forwarded verbatim to each `solve()`. This is where `abstol`, `reltol`, `use_ale`, `radiation_model`, `deactivation`, `min_thickness`, `dtmin`, etc. go (Chapter 8 lists every `solve` keyword). An unknown keyword is a Julia `MethodError` at the first point. |
| `progress` | Not set by the harness: `solve`'s default (`progress = false`) applies, and `progress = true` in `solve_kwargs` draws one bar per point. |
| Failures | Not retried. A `solve` that throws propagates out of `map`/`pmap`; a solve that ends without throwing (for example with return code `:Failure`) is passed to `extract` like any other (§12.7). |

`modify` has no usable default: leaving it out throws

```text
ArgumentError: parameter_sweep needs `modify = (problem, point) -> problem`, which builds the problem of each grid point
```

The default `extract` is `identity`, i.e. each entry of the returned vector is the
entire `PyrolysisSolution`. For anything beyond a handful of points pass an
`extract` that returns a small `NamedTuple` (§12.4): full solutions hold every
saved field, the integrator's solution and the solve's definition, which is a lot
of memory and expensive to ship back from workers.

---

## 12.2 Building the grid

The `grid` argument is **any iterable of parameter points**. A "point" is whatever
your `modify` closure knows how to consume (a `NamedTuple`, a `Vector`, a `Dict`,
a scalar); the harness does not interpret it. Common shapes:

**1-D sweep (a vector of scalars).** Sweep a single quantity such as the incident
heat flux:

```julia
fluxes = [15e3, 25e3, 35e3, 50e3, 75e3]   # W/m², a Vector{Float64}
```

**N-D Cartesian grid (a matrix of `NamedTuple`s).** A comprehension over two axes
produces a `Matrix{NamedTuple}`; `collect`, `map` and `pmap` traverse it
column-major:

```julia
grid = [(A = a, E = e)
        for a in (1e12, 1e13, 1e14),   # rows
            e in (1.5e5, 2.0e5)]        # columns
# grid isa Matrix{@NamedTuple{A::Float64, E::Float64}}, size (3, 2)
```

**Lazy product (materialized by the harness).** For higher dimensions a
comprehension allocates the whole array up front; `Iterators.product` defers that
and is `collect`-ed internally:

```julia
grid = Iterators.product((1e12, 1e13, 1e14), (1.5e5, 2.0e5))
# each point is a Tuple (a, e); your modify must index it as point[1], point[2]
```

**Named axes via `Dict`.** Useful when `modify` looks up parameters by name and
not every point varies the same set:

```julia
grid = [Dict(:A => 1e13, :E => 1.8e5),
        Dict(:A => 5e13, :E => 1.9e5)]
```

Pick the shape that makes `modify` simplest to write. Because the result vector is
in `collect(grid)` order, keep the grid object around so you can pair each result
back with the input that produced it (§12.8).

---

## 12.3 The `modify` closure: rebuild, do not mutate

`modify(base_problem, point)` must **return a `PyrolysisProblem`** for the given
point. Pyrolysis's `Material`, `Reaction`, component and `PyrolysisProblem` types
are immutable `struct`s with no in-place setters and **no copy constructors**:
you rebuild the pieces you want to change and reuse the rest by reading the
struct's fields. The relevant fields:

- `PyrolysisProblem`: `mesh`, `material`, `bc_set`, `T_initial`, `ξ_initial`,
  `tspan`, `dt_initial`, `output_times`, `regions`, `interfaces`, `orientation`.
- `Material`: `name`, `components` (a tuple), `reactions` (a tuple), `mixing`,
  `lateral_shrinkage_law`, `depletion_limiter`, `gas_viscosity`, `gas_transport`.
- `Reaction`: `name`, `reactant`, `order`, `products`, `A`, `E`, `heat`, `T_min`,
  `T_max`, `gate_width`, `basis`.

The constructors you rebuild with are the standard keyword constructors (Chapters
3–5):

- `PyrolysisProblem(; mesh, material, bc_set, T_initial, ξ_initial, tspan,
  dt_initial, output_times)`; a problem with regions passes `regions =
  prob.regions` and `interfaces = prob.interfaces` in place of `ξ_initial`
  (§7.1.4). Its mesh carries the interfaces' tags, and `setup` refuses it
  without the interfaces that name them. A problem with an orientation passes
  `orientation = prob.orientation` (§6.8.5).
- `Material(; name, components, reactions, mixing, lateral_shrinkage_law,
  depletion_limiter, gas_viscosity, gas_transport)`. Pass every field you do not
  change explicitly: a field left out takes its default (for example the air
  viscosity curve `SutherlandProperty()` for `gas_viscosity`), not the base
  material's value.
- `Reaction(name, reactant => products; A, E, h, yields, n, T_min, T_max,
  gate_width, basis)`.

Reusing `prob.mesh` in every point is safe, on a moving mesh included: `solve`
works on its own copy of the mesh, so each point starts from the base geometry.
A `modify` may also build a mesh of its own (§12.6). The initial fields
`T_initial` and `ξ_initial` are functions of position that `setup` evaluates at
the cell centres of whatever mesh the problem carries.

### 12.3.1 Sweeping Arrhenius parameters (A, E)

The cleanest pattern: rebuild the single reaction you are sweeping, splice it back
into a reactions tuple, rebuild the material, and rebuild the problem. The
example below assumes the swept reaction is the first one and reuses everything
else from the base material. Note the `Reaction` fields: `reactant` is the component
index, `order` the reaction order and `products` a tuple of
`(component_idx, mass_stoich)` pairs (Chapter 4):

```julia
function modify_AE(prob, point)
    mat = prob.material
    old_rxn = mat.reactions[1]               # the reaction we are sweeping

    # Rebuild reaction 1 with the swept A, E; reuse its other parameters.
    product_idx = old_rxn.products[1][1]     # (component_idx, mass_stoich)
    new_rxn = Reaction(
        old_rxn.name,
        old_rxn.reactant => product_idx;
        A          = point.A,                # swept pre-exponential [s⁻¹]
        E          = point.E,                # swept activation energy [J/mol]
        h          = old_rxn.heat,           # reuse the heat-of-reaction property
        n          = old_rxn.order,
        T_min      = old_rxn.T_min,
        T_max      = old_rxn.T_max,
        gate_width = old_rxn.gate_width,
    )

    # Splice the rebuilt reaction back into the tuple. Tuples are immutable, so
    # construct another one (here: replace index 1, keep the rest):
    new_reactions = (new_rxn, Base.tail(mat.reactions)...)

    new_mat = Material(
        name                  = mat.name,
        components            = mat.components,        # reused unchanged
        reactions             = new_reactions,
        mixing                = mat.mixing,
        lateral_shrinkage_law = mat.lateral_shrinkage_law,
        depletion_limiter     = mat.depletion_limiter,
        gas_viscosity = mat.gas_viscosity, gas_transport = mat.gas_transport,
    )

    return PyrolysisProblem(
        mesh         = prob.mesh,
        material     = new_mat,
        bc_set       = prob.bc_set,
        T_initial    = prob.T_initial,
        ξ_initial    = prob.ξ_initial,
        tspan        = prob.tspan,
        dt_initial   = prob.dt_initial,
        output_times = prob.output_times,
    )
end
```

A few notes:

- `old_rxn.heat` is already a property function (an `AbstractPropertyFunction`),
  so passing it straight back as `h` is fine: the `Reaction` constructor accepts
  either a number or a property function and runs `to_property` on it.
- If the reaction has **several products**, pass them all with the yields you
  read back from the old reaction:
  `old_rxn.reactant => map(first, old_rxn.products)` with
  `yields = map(last, old_rxn.products)`.
- Pass `basis = old_rxn.basis` on as it is; it reads `nothing` when the reaction
  has none.
- Mass balance is re-validated when the reaction is reconstructed, so a malformed
  point fails fast.

### 12.3.2 Sweeping the heat of reaction (h)

Heat of reaction is a property of the reaction, swept the same way. Remember the
sign convention: **`h > 0` is endothermic** (Technical Reference §6):

```julia
function modify_h(prob, point)
    mat = prob.material
    old = mat.reactions[1]
    new_rxn = Reaction(
        old.name,
        old.reactant => old.products[1][1];
        A = old.A, E = old.E,
        h = point.h,                         # [J/kg], h > 0 endothermic
        n = old.order,
        T_min = old.T_min, T_max = old.T_max, gate_width = old.gate_width,
    )
    new_mat = Material(
        name = mat.name, components = mat.components,
        reactions = (new_rxn, Base.tail(mat.reactions)...),
        mixing = mat.mixing,
        lateral_shrinkage_law = mat.lateral_shrinkage_law,
        depletion_limiter = mat.depletion_limiter,
        gas_viscosity = mat.gas_viscosity, gas_transport = mat.gas_transport,
    )
    return PyrolysisProblem(
        mesh = prob.mesh, material = new_mat, bc_set = prob.bc_set,
        T_initial = prob.T_initial, ξ_initial = prob.ξ_initial,
        tspan = prob.tspan, dt_initial = prob.dt_initial,
        output_times = prob.output_times,
    )
end
```

### 12.3.3 Sweeping a boundary condition (incident heat flux)

To sweep an *applied* quantity rather than a material property, rebuild only the
`bc_set`. A `BoundaryConditionSet` has two `NamedTuple` fields, `thermal` and
`mass`, each holding the tags it names; `thermal_condition(bcs, tag)` and
`mass_condition(bcs, tag)` read the condition of any tag, named or not (a tag
the set leaves unnamed is adiabatic and impermeable). The example below sweeps
the incident radiant flux delivered by a `RadiativeFluxBC` at the top surface
(the cone-heater flux), keeping the bottom thermal condition and both mass
conditions unchanged:

```julia
function modify_flux(prob, q_incident)            # point is a scalar flux [W/m²]
    bcs = prob.bc_set
    new_top_thermal =
        RadiativeFluxBC(q_incident, absorptivity = 0.96) +
        RadiativeBC(ε = 0.96, T_inf = 330.0) +
        ConvectiveBC(h = 7.2, T_inf = 330.0)

    new_bc_set = BoundaryConditionSet(
        thermal = (top = new_top_thermal, bottom = thermal_condition(bcs, :bottom)),
        mass    = bcs.mass,
    )

    return PyrolysisProblem(
        mesh = prob.mesh, material = prob.material, bc_set = new_bc_set,
        T_initial = prob.T_initial, ξ_initial = prob.ξ_initial,
        tspan = prob.tspan, dt_initial = prob.dt_initial,
        output_times = prob.output_times,
    )
end
```

The `+` operator on thermal conditions builds a `CombinedThermalBC` (Chapter 5).
Each grid point therefore gets its own combined condition with the swept incident
flux while re-radiation and convection stay fixed. The incident flux of a
`RadiativeFluxBC` enters the surface balance under `SURFACE_ABSORPTION` and is
carried through the solid under `RADIATIVE_TRANSFER`; pass the `radiation_model` you want in
`solve_kwargs` (Chapter 8, Technical Reference §8).

> **Caveat: keep `modify` self-contained for parallel runs.** When you run with
> workers (§12.5) the closure body executes on a remote process. Anything it
> references (helper functions, constants) must be defined on the workers too
> (use `@everywhere`). Reading fields off the `base_problem` is safe because the
> base problem is shipped to each worker by `pmap`.

---

## 12.4 The `extract` closure: keep results small

`extract(solution)` reduces a `PyrolysisSolution` to whatever you want to keep.
The default is `identity` (the full solution). For real sweeps, return a small
`NamedTuple` of scalars or short vectors. The fields available on a
`PyrolysisSolution` (Chapter 9) include:

| Field | Meaning |
|---|---|
| `sol.t` | Saved times [s] |
| `sol.T` | Cell temperatures, `n_cells × n_times` [K], `NaN` in a deactivated cell |
| `sol.ξ` | Concentrations, `NC × n_cells × n_times` [kg/m³], `NaN` in a deactivated cell |
| `sol.surface_T` | Surface temperature of the surface faces (`:top` by default) at each saved time [K] |
| `sol.mass_loss_rate` | Mass leaving through every boundary face, per unit *current* area of the surface faces [kg/(m²·s)] |
| `sol.retcode` | Integrator return code (`:Success`, `:Terminated`, `:Failure`, …) |
| `sol.outcome` | Which event of the solve ended it (`:burned_out`, `:min_thickness`, `:interior`, `:matrix_exhausted`, `:misaligned`, `:invalid_cell`, …) or what its domain test was rejecting when it stopped (`:pore_closure`, …), `:none` otherwise (§15.1.1) |
| `sol.statistics` | Solver counters (`accepted`, `rejected`, `domain_rejections`, `invocations`, …) |
| `sol.solve_time` | Wall-clock solve time [s] |
| `sol.extras.total_mass` | Summed component masses per unit initial surface area [kg/m²] |
| `sol.extras.thickness_history` | Distance from the first node to the outermost live one [m] |
| `sol.extras.MLR_gauge` | Mass-loss rate per unit *initial* surface area [kg/(m²·s)] |
| `sol.extras.gas_generation_rate` | Gas the reactions of the live cells produce, per unit initial surface area [kg/(m²·s)] |
| `sol.extras.live_cells` | Number of live cells at each saved time |

A typical scalar-summary `extract`:

```julia
extract_summary(sol) = (
    retcode    = sol.retcode,
    ok         = succeeded(sol),
    peak_T     = isempty(sol.surface_T)      ? NaN : maximum(sol.surface_T),
    peak_MLR   = isempty(sol.mass_loss_rate) ? NaN : maximum(sol.mass_loss_rate),
    final_mass = isempty(sol.extras.total_mass) ? NaN : sol.extras.total_mass[end],
    solve_time = sol.solve_time,
)
```

If you need a *curve* (say the surface-temperature trace) but not the full field,
return just that vector plus its time base:

```julia
extract_curve(sol) = (t = copy(sol.t), surface_T = copy(sol.surface_T))
```

> Use `copy` when returning arrays from `extract` so the summary does not alias
> the solution's buffers, which then become garbage.

Always carry `sol.retcode` (or `succeeded(sol)`) into your summary so you can
detect grid points that did not finish: `succeeded(sol)` is true for `:Success`
and for a `:Terminated` solve whose outcome is a complete burnout
(`:burned_out`) or the `min_thickness` stop; `completed(sol)` is true for
`:Success` only. `:Failure` (among its causes an event that leaves the state
inadmissible or the node velocities inconsistent) and every other outcome, such as
`:interior` (a cell
below the threshold beneath live cells it cannot leave through), flag a solve that did
not finish.

A per-point conservation check costs nothing extra: `conservation_audit(sol)`
closes mass and energy by the trapezoid over the saved series (Chapter 9), so an
`extract` can return `conservation_audit(sol).mass.relative` beside the
quantities of interest. A `ConservationRecorder` passed through `solve_kwargs`
would be shared by every point of the sweep, so audit through the saved series
inside `extract` instead.

---

## 12.5 Parallel execution with `Distributed.jl`

`parallel` defaults to `true` whenever more than one worker is available
(`nworkers() > 1`); otherwise the sweep runs sequentially with `map`. When
parallel, the harness uses `Distributed.pmap`, which load-balances grid points
across workers. No state is shared between points: every `solve` sets up its
own problem (the definition, the workspace, the state and the colored Jacobian
cache, Chapter 11) from the immutable problem `modify` returned, and the base
problem and its material are shipped to the workers by `pmap`.

A complete parallel sweep:

```julia
using Distributed
addprocs(4)                       # start 4 worker processes
@everywhere using Pyrolysis       # load the package on every worker

# Make the closures (and any helpers/constants they use) available on workers:
@everywhere function modify_AE(prob, point)
    mat = prob.material
    old = mat.reactions[1]
    new_rxn = Reaction(old.name, old.reactant => old.products[1][1];
                       A = point.A, E = point.E, h = old.heat,
                       n = old.order, T_min = old.T_min, T_max = old.T_max,
                       gate_width = old.gate_width)
    new_mat = Material(name = mat.name, components = mat.components,
                       reactions = (new_rxn, Base.tail(mat.reactions)...),
                       mixing = mat.mixing,
                       lateral_shrinkage_law = mat.lateral_shrinkage_law,
                       depletion_limiter = mat.depletion_limiter,
                       gas_viscosity = mat.gas_viscosity, gas_transport = mat.gas_transport)
    return PyrolysisProblem(mesh = prob.mesh, material = new_mat, bc_set = prob.bc_set,
                            T_initial = prob.T_initial, ξ_initial = prob.ξ_initial,
                            tspan = prob.tspan, dt_initial = prob.dt_initial,
                            output_times = prob.output_times)
end

@everywhere extract_summary(sol) = (
    retcode = sol.retcode,
    peak_T  = isempty(sol.surface_T) ? NaN : maximum(sol.surface_T),
)

grid = [(A = a, E = e) for a in (1e12, 1e13, 1e14), e in (1.5e5, 2.0e5)]

results = parameter_sweep(
    problem, grid;
    modify  = modify_AE,
    extract = extract_summary,
    abstol  = 1e-8, reltol = 1e-6,    # solve_kwargs forwarded to every solve()
)
```

Notes on the parallel path:

- Define `modify` and `extract` with `@everywhere` (or in a module loaded
  `@everywhere`). A bare `function` defined only on the head process is not
  found on the workers and the sweep fails with an `UndefVarError`.
- `parallel` is computed once at call time from `nworkers()`. If you call
  `parameter_sweep` before `addprocs`, it runs sequentially even if you add
  workers afterward. Force the path explicitly with `parallel = true` /
  `parallel = false` to override the default.
- A parallel sweep returns the same values as the serial one: each point's solve
  is deterministic and independent of where it runs.
- There is no benefit to more workers than grid points; `pmap` leaves the extra
  workers idle.
- The order of the returned vector matches `collect(grid)`, *not* the order in
  which workers finished: `pmap` preserves input order.
- A whole `PyrolysisSolution` can be sent back from a worker (with the default
  `extract = identity`), but it is large; reduce on the worker instead.

For a sequential sweep (debugging, single core, or small grids where worker
start-up cost dominates) either omit `addprocs` or pass `parallel = false`:

```julia
results = parameter_sweep(problem, fluxes; modify = modify_flux,
                          extract = extract_summary, parallel = false)
```

Solves also run concurrently on threads: the inverse-analysis and MaCFP examples
(Chapter 14) start one `Threads.@spawn` task per scenario. `parameter_sweep`
itself distributes over processes only. The BLAS thread count is the process's:
on a mesh of two or three dimensions the solves running on threads share one
hold on it, which keeps it at one thread while any of their factorizations runs
and restores the count found when the last one ends (§8.4).

---

## 12.6 Sweeping resolution and solver settings

`modify` may change anything the problem holds, the mesh included, so a
grid-convergence study is a sweep whose points are cell counts:

```julia
const L_SAMPLE = 5.8e-3   # the thickness of the base problem's mesh [m]

function modify_cells(prob, n_cells)
    return PyrolysisProblem(
        mesh = uniform_mesh(L_SAMPLE, n_cells),
        material = prob.material, bc_set = prob.bc_set,
        T_initial = prob.T_initial, ξ_initial = prob.ξ_initial,
        tspan = prob.tspan, dt_initial = prob.dt_initial,
        output_times = prob.output_times,
    )
end

results = parameter_sweep(problem, [120, 60, 30, 15];
                          modify = modify_cells, extract = extract_summary,
                          radiation_model = SURFACE_ABSORPTION)
```

The fixed `output_times` make the saved series of every resolution share one time
base, so curves compare element by element (`examples/convergence_douglas_fir.jl`,
§14.3, builds each resolution's problem whole in its `build_and_solve(n)`, by
`douglas_fir_line(n; t_end, output_times)` of `examples/douglas_fir_deck.jl`, on one
fixed list of output times).
Since `T_initial` and `ξ_initial` are functions of position, they carry over to
any mesh unchanged.

The `solve_kwargs` of a sweep are the same at every point. To vary a solver
setting (the tolerances, the integrator policy, the linear solver) per point,
map over the settings yourself:

```julia
tolerances = [1e-5, 1e-6, 1e-7, 1e-8]
results = map(tolerances) do rt
    extract_summary(solve(problem; reltol = rt, abstol = 1e-8 * rt / 1e-6,
                          radiation_model = SURFACE_ABSORPTION))
end
```

(use `pmap` with `@everywhere` definitions for a parallel version). Settings that
`integrate` takes (`integrator_policy`, `dtmax`, `saveat`, …)
can be swept on one set-up problem: `cp = setup(problem; …)` once, then
`integrate(cp; integrator_policy = …)` per setting. Every `integrate` call starts
from the set-up initial state with every cell live, so repeated integrations of
one `cp` are independent of one another (Chapter 11). The tolerances, the
radiation model, `use_ale` and deactivation are `setup`'s and need a `setup` per
value.

---

## 12.7 Fault tolerance

A `solve` that throws aborts the whole sweep (the exception propagates out of
`pmap`/`map`). Most failures do not throw: a solve that cannot continue ends with
return code `:Failure` (or `:Terminated` with outcome `:interior`) and
returns a solution, which reaches `extract`; record
`sol.retcode`, `sol.outcome` and `succeeded(sol)` there (§12.4). Errors that do
throw are invalid input: an unknown `solve` keyword, a problem that fails
validation, an inadmissible initial state, a `modify` that cannot build the
point's problem. For long grids you usually want such a point to record a marker
and let the rest continue. The harness calls `modify` and `solve` itself, so to
own the error handling completely, take over the per-point body and drive it
through your own `map`/`pmap`:

```julia
@everywhere function point_result(prob, point)
    try
        sol = solve(modify_AE(prob, point); abstol = 1e-8, reltol = 1e-6)
        return (ok = succeeded(sol), retcode = sol.retcode, outcome = sol.outcome,
                peak_T = isempty(sol.surface_T) ? NaN : maximum(sol.surface_T),
                error = "")
    catch err
        return (ok = false, retcode = :Error, outcome = :none, peak_T = NaN,
                error = sprint(showerror, err))
    end
end

using Distributed
pts = collect(grid)
results = (nworkers() > 1 ? pmap : map)(p -> point_result(problem, p), pts)
```

If you stick with `parameter_sweep` itself, remember that its `extract` runs
*after* `solve` returns, so an `extract`-side `try` catches problems in your
reduction (e.g. `maximum` on an empty vector) but **not** an exception thrown
inside `modify` or `solve`.

---

## 12.8 Collecting and tabulating results

The result is a flat `Vector` in `collect(grid)` order. To turn it into something
you can plot or write out, zip it back against the grid.

**1-D sweep → paired vectors:**

```julia
fluxes  = [15e3, 25e3, 35e3, 50e3, 75e3]
results = parameter_sweep(problem, fluxes; modify = modify_flux,
                          extract = extract_summary, parallel = false)

peak_T = [r.peak_T for r in results]
for (q, pT) in zip(fluxes, peak_T)
    println("q = $(q/1000) kW/m²  ->  peak T_s = $(round(pT, digits=1)) K")
end
```

**2-D grid → reshape into a matrix.** Because a comprehension grid is a `Matrix`
and `map`/`pmap` traverse it column-major, reshape the result back to the grid's
shape:

```julia
A_vals = (1e12, 1e13, 1e14)
E_vals = (1.5e5, 2.0e5)
grid   = [(A = a, E = e) for a in A_vals, e in E_vals]   # 3×2 Matrix

results = parameter_sweep(problem, grid; modify = modify_AE,
                          extract = extract_summary)

peak_T = reshape([r.peak_T for r in results], size(grid))  # 3×2 again
# peak_T[i, j] corresponds to (A = A_vals[i], E = E_vals[j])
```

**Write to a delimited file** for external post-processing:

```julia
open("sweep_results.csv", "w") do io
    println(io, "A,E,peak_T,final_mass,retcode")
    for (p, r) in zip(vec(grid), results)
        println(io, "$(p.A),$(p.E),$(r.peak_T),$(r.final_mass),$(r.retcode)")
    end
end
```

(If you prefer a `DataFrame`, build one from the same `zip` of grid points and
result `NamedTuple`s; that requires the `DataFrames.jl` package, which is not a
dependency of Pyrolysis.jl.)

---

## 12.9 Worked example: heat-flux series on a cone-calorimeter problem

This puts the pieces together on a self-contained PMMA cone problem (the deck of
Chapter 2 and `examples/06_cone_calorimeter.jl` in condensed form, with a small
gas-transfer coefficient on the solids so that lumped gas transport does not
degenerate, §13.9). The sweep varies the incident cone flux and records peak
surface temperature, peak mass-loss rate and final mass.

```julia
using Pyrolysis

# --- Base material: PMMA (virgin -> char + MMA gas) ---
# Piecewise fits held constant outside their ~300–700 K range.
pmma_cp = CallableProperty(
    T -> T < 378.0 ? (-2290.0 + 11.2 * max(T, 300.0)) : (1040.0 + 3.08 * T),
)
pmma_k = CallableProperty(T -> T < 378.0 ? 0.15 : (0.34 - 3.9e-4 * min(T, 700.0)))

pmma = Material(
    name = :PMMA,
    components = (
        SolidComponent(:virgin, ρ = 1210.0, φ=.01, c = pmma_cp, k = pmma_k, ε = 0.96, λ = 1e-6),
        SolidComponent(:char,   ρ = 1210.0, φ=.01, c = pmma_cp, k = pmma_k, ε = 0.96, λ = 1e-6),
        GaseousComponent(:MMA,  M = 0.10012, c = 1500.0, k = 0.02,),
    ),
    reactions = (
        Reaction(:decomposition, 1 => (2, 3);
                 A = 1.5e14, E = 2.03e5, h = 820e3, n = 1.0,
                 yields = (0.002, 0.998)),     # h > 0 endothermic
    ),
    mixing = MaterialMixing(k = MixingSpec(WEIGHTED, 0.5), λ = MixingSpec(PARALLEL)),
)

# --- Mesh, boundary conditions and base problem ---
mesh = uniform_mesh(5.8e-3, 72)

base_bc = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(25e3, absorptivity = 0.96) +
              RadiativeBC(ε = 0.96, T_inf = 330.0) +
              ConvectiveBC(h = 7.2, T_inf = 330.0),
        bottom = RadiativeBC(ε = 0.95, T_inf = 307.0) +
                 ConvectiveBC(h = 4.0, T_inf = 307.0),
    ),
    mass = (
        top    = AmbientGasBC(GasReservoir(P=0., T=300.)),
        bottom = ImpermeableBC(),
    ),
)

problem = PyrolysisProblem(
    mesh = mesh, material = pmma, bc_set = base_bc,
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1210.0, z -> 0.0, z -> 0.0],
    tspan = (0.0, 600.0),
    output_times = collect(range(0.0, 600.0, length = 121)),
)

# --- The sweep: incident cone flux, 15..75 kW/m² ---
function modify_flux(prob, q_incident)
    bcs = prob.bc_set
    new_top =
        RadiativeFluxBC(q_incident, absorptivity = 0.96) +
        RadiativeBC(ε = 0.96, T_inf = 330.0) +
        ConvectiveBC(h = 7.2, T_inf = 330.0)
    new_bc_set = BoundaryConditionSet(
        thermal = (top = new_top, bottom = thermal_condition(bcs, :bottom)),
        mass    = bcs.mass,
    )
    return PyrolysisProblem(
        mesh = prob.mesh, material = prob.material, bc_set = new_bc_set,
        T_initial = prob.T_initial, ξ_initial = prob.ξ_initial,
        tspan = prob.tspan, dt_initial = prob.dt_initial,
        output_times = prob.output_times,
    )
end

extract_summary(sol) = (
    retcode    = sol.retcode,
    peak_T     = maximum(sol.surface_T),
    peak_MLR   = maximum(sol.mass_loss_rate),
    final_mass = sol.extras.total_mass[end],
)

fluxes  = [15e3, 25e3, 35e3, 50e3, 75e3]
results = parameter_sweep(problem, fluxes;
                          modify = modify_flux, extract = extract_summary,
                          parallel = false,
                          radiation_model = SURFACE_ABSORPTION,
                          abstol = 1e-8, reltol = 1e-6)

for (q, r) in zip(fluxes, results)
    println("q = $(q/1000) kW/m²: retcode=$(r.retcode), ",
            "peak T_s=$(round(r.peak_T, digits=1)) K, ",
            "peak MLR=$(round(r.peak_MLR*1000, digits=3)) g/(m²·s)")
end
```

This sweep runs on a fixed mesh because no `use_ale = true` is passed in
`solve_kwargs`. To sweep a moving-mesh problem instead (for example to study how
the swept flux changes the final sample thickness), add the moving-mesh and
burnout options to the sweep call and read the corresponding extras:

```julia
extract_ale(sol) = (
    retcode         = sol.retcode,
    outcome         = sol.outcome,
    live_cells      = sol.extras.live_cells[end],
    peak_T          = maximum(sol.surface_T),
    final_thickness = sol.extras.thickness_history[end],
    peak_MLR_gauge  = maximum(sol.extras.MLR_gauge),  # per initial area
)

results_ale = parameter_sweep(problem, fluxes;
    modify = modify_flux, extract = extract_ale, parallel = false,
    radiation_model = SURFACE_ABSORPTION,
    use_ale = true, deactivation = true, min_thickness = 0.01e-3,
    dtmin = 1e-14)
```

With `deactivation = true` the cells whose reactive inventory falls below the
threshold (1 % of their reference by default, §10.4) are deactivated into
the live cell beneath (Chapter 10). This PMMA leaves a 0.2 % char residue, so at
the higher fluxes the layer deactivates down to one cell, which holds the residue
of the whole layer, and the solve runs to the end of its time span
(`:Success`, outcome `:none`); `live_cells` and `final_thickness` show it.

On a variable cross section and a moving mesh, use `sol.extras.MLR_gauge` rather
than `sol.mass_loss_rate` when comparing across grid points: `mass_loss_rate` is
per *current* surface area, whereas `MLR_gauge` is per *initial* surface area
`A_0`, the like-for-like quantity for cone comparisons (Chapter 9, Technical
Reference §10).

---

## 12.10 Worked example: an activation-energy / pre-exponential grid

A 2-D kinetics grid maps how peak surface temperature and the timing of peak gas
release respond to the Arrhenius pair `(A_1, E_1)`. The PMMA reaction of §12.9 has
two products, so its `modify` passes both with their yields:

```julia
function modify_AE2(prob, point)
    mat = prob.material
    old = mat.reactions[1]
    (p1, y1), (p2, y2) = old.products
    new_rxn = Reaction(old.name, old.reactant => (p1, p2);
                       A = point.A, E = point.E, h = old.heat, yields = (y1, y2),
                       n = old.order, T_min = old.T_min, T_max = old.T_max,
                       gate_width = old.gate_width)
    new_mat = Material(name = mat.name, components = mat.components,
                       reactions = (new_rxn, Base.tail(mat.reactions)...),
                       mixing = mat.mixing,
                       lateral_shrinkage_law = mat.lateral_shrinkage_law,
                       depletion_limiter = mat.depletion_limiter,
                       gas_viscosity = mat.gas_viscosity, gas_transport = mat.gas_transport)
    return PyrolysisProblem(mesh = prob.mesh, material = new_mat, bc_set = prob.bc_set,
                            T_initial = prob.T_initial, ξ_initial = prob.ξ_initial,
                            tspan = prob.tspan, dt_initial = prob.dt_initial,
                            output_times = prob.output_times)
end

A_vals = (5e13, 1e14, 1.5e14, 3e14)
E_vals = (1.9e5, 2.03e5, 2.15e5)
grid   = [(A = a, E = e) for a in A_vals, e in E_vals]   # 4×3 Matrix

extract_kinetics(sol) = (
    retcode = sol.retcode,
    peak_T  = maximum(sol.surface_T),
    # time of peak gas-generation rate as a crude "ignition" proxy:
    t_peak  = sol.t[argmax(sol.extras.gas_generation_rate)],
)

results = parameter_sweep(problem, grid;
                          modify = modify_AE2, extract = extract_kinetics,
                          radiation_model = SURFACE_ABSORPTION)

peak_T = reshape([r.peak_T for r in results], size(grid))
t_peak = reshape([r.t_peak for r in results], size(grid))
# peak_T[i, j], t_peak[i, j] correspond to (A = A_vals[i], E = E_vals[j])
```

Run this one in parallel for the 12 points by `addprocs`-ing first and defining
the base problem's pieces, `modify_AE2` and `extract_kinetics` with `@everywhere`
(§12.5). Because the grid is a `Matrix`, the reshape recovers the `(A, E)` layout
for heatmaps or contour plots.

---

## 12.11 From sweeps to sensitivities

A parameter sweep gives you a **discrete map** of output against input: you
sample the input space and read off outputs. When you instead need the
**derivative** of an output with respect to inputs (for gradient-based
calibration, uncertainty propagation or optimization), take finite differences of
the same solves (Chapter 13); no derivative is taken through the solve. The
`p_inject` closure that Chapter 13 perturbs plays exactly the role `modify` plays
here: it rebuilds a problem from a parameter vector. A `modify` you write for a
sweep is usually one rename away from a `p_inject`; the only difference is the
parameter shape (`p_inject` takes a numeric vector `θ`, `modify` an arbitrary
grid point). A sweep over the perturbed parameter vectors runs the
finite-difference solves in parallel (§13.5).

The sweep harness is also the substrate for **global / variance-based (Sobol)**
sensitivity: you sample the parameter space (the grid), run the sweep, and feed
the input/output table into a Sobol estimator. Chapter 13 (§13.8) and Technical
Reference §17.5 give that workflow.

---

## 12.12 Quick reference

| Item | Value / note |
|---|---|
| Function | `parameter_sweep(problem, grid; modify, extract, parallel, solve_kwargs...)` |
| `modify` | required; leaving it out throws an `ArgumentError` |
| `extract` default | `identity` (returns the full `PyrolysisSolution`) |
| `parallel` default | `nworkers() > 1` (`pmap`), otherwise `map` |
| `progress` | `solve`'s default (`false`); pass `progress = true` in `solve_kwargs` for a bar per point |
| Return | `Vector` in `collect(grid)` order |
| Grid shapes | `Vector`, comprehension `Matrix`, `Iterators.product`, `Vector{Dict}` |
| Rebuild, don't mutate | no copy constructors; reuse struct fields (all of them, `depletion_limiter` and `gas_viscosity` included) and call the keyword constructors |
| Parallel safety | each solve sets up its own definition, workspace and Jacobian cache; nothing is shared between points |
| Define closures on workers | `@everywhere` for `modify`/`extract` and their helpers |
| Per-point solver settings | your own `map`/`pmap` over `solve`, or `setup` once and `integrate` per setting (§12.6) |
| Finished? | `succeeded(sol)` (`:Success`, or burnout / `min_thickness` termination); `completed(sol)` (`:Success` only) |
| Cross-grid MLR (moving mesh, variable area) | compare `sol.extras.MLR_gauge`, not `sol.mass_loss_rate` |
| Gradients instead of maps | Chapter 13 (finite differences of `solve`) |

---

# 13. Sensitivity Analysis

*Sensitivity analysis* asks how the outputs of a pyrolysis simulation change when
its inputs change. Pyrolysis.jl supports two complementary flavors: **local**
sensitivities (`∂output/∂θ` at one parameter point, by finite differences of
whole solves) and **global / variance-based** (Sobol) sensitivities built on the
parameter-sweep harness from Chapter 12. Neither has a dedicated API; both are
short scripts around `solve`. This chapter shows how to write them, what can
legitimately be a parameter, how to wire your parameters into a fresh problem,
how to choose a finite-difference step the solver's own noise does not swamp,
and the pitfalls that make a sensitivity ill-defined. For the mathematics — the
finite-difference error balance and the variance decomposition — see Technical
Reference §17.

> **Coordinate and symbol conventions.** `z = 0` is the back face (tag
> `:bottom` by default); `z = L` is the exposed surface (tag `:top` by default);
> heat enters from the top. The Arrhenius parameters are the
> pre-exponential `A_i` [s⁻¹], the
> activation energy `E_i` [J·mol⁻¹], and the heat of reaction `h` [J·kg⁻¹] with
> the **`h > 0` endothermic** storage convention (Technical Reference §2 and §6).
> Component cell masses are the integrated species states; mass concentrations
> `ξ_j = m_j/V` [kg·m⁻³] are derived and reported.

---

## 13.1 Overview: when to use which method

| Method | How | Returns | Cost | Best when |
|---|---|---|---|---|
| **Local** | central differences of `solve` with `FiniteDiff` (§13.3) | output + Jacobian `∂out/∂θ` | `2p + 1` solves for `p` parameters | a handful of parameters, one or many outputs, gradients for calibration |
| **Global (Sobol)** | `parameter_sweep` + a Sobol design (§13.8) | variance indices per parameter/group | `O(N_samples)` solves | uncertainty quantification, importance ranking over wide ranges |

Local sensitivities linearize about a single parameter point `θ`. Sobol is
**global**: it explores a distribution of inputs and attributes output variance
to inputs, but it gives no derivative.

Neither needs an extension. The local recipe uses `FiniteDiff`, which you add to
your own environment (`Pkg.add("FiniteDiff")`; the `examples/` environment
already has it); the Sobol path is `parameter_sweep` plus your choice of
sampling package.

Pyrolysis.jl gives sensitivities by finite differences of whole solves; no
derivative is taken through the solve. The material constructors convert every
number to `Float64` and the integrator is `Float64`-typed, so a `θ` carrying
`ForwardDiff.Dual` numbers fails at construction
(`MethodError: no method matching Float64(::ForwardDiff.Dual{…})`), and
reverse-mode tools have no parameter vector to differentiate (Technical
Reference §17.3). The forward-mode automatic differentiation inside the solver
builds the Jacobian with respect to the state, not to the parameters.

---

## 13.2 The `p_inject` pattern: turning a vector into a problem

Both methods share one idea: a **closure** that rebuilds a fresh
`PyrolysisProblem` from a **base problem** and a **parameter vector `θ`**:

```julia
p_inject(base_problem, θ) -> PyrolysisProblem
```

The local recipe evaluates `θ -> output(solve(p_inject(base, θ)))` at perturbed
copies of `θ`; a Sobol study evaluates it at sampled `θ`. You never touch the
residual.

> **Pyrolysis types are immutable: rebuild, do not mutate.** There is no
> `Material(existing; ...)` or `PyrolysisProblem(existing; ...)` copy
> constructor. `p_inject` must construct the components, reactions, material,
> mesh, BCs and problem **from scratch**, substituting the entries of `θ` where
> they belong — exactly like the `modify` closure for a parameter sweep
> (Chapter 12). The base problem is only there to supply the parts of the
> configuration you are *not* varying.

A minimal, correct `p_inject` for a single charring reaction whose
pre-exponential `A`, activation energy `E`, and heat of reaction `h` we want to
perturb (with `A` passed as `log10(A)`, see the rules below):

```julia
using Pyrolysis

# θ = [log10(A), E, h]
function p_inject(base, θ)
    A, E, h = 10.0^θ[1], θ[2], θ[3]

    # λ > 0 on the condensed components keeps gas transport non-degenerate (§13.9)
    virgin = SolidComponent(:virgin; ρ = 1190.0, φ=.3, c = 1500.0, k = 0.20, λ = 1e-6)
    char   = SolidComponent(:char;   ρ = 200.0, φ=.3,  c = 1200.0, k = 0.10, λ = 1e-6)
    gas    = GaseousComponent(:gas;   M = 0.100, c = 1500.0, k = 0.02,)

    rxn = Reaction(:decomp, 1 => (2, 3);
                   A = A, E = E, h = h,        # ← the perturbed parameters
                   yields = (0.2, 0.8), n = 1.0)

    material = Material(
        name       = :charring_polymer,
        components = (virgin, char, gas),
        reactions  = (rxn,),
    )

    mesh = uniform_mesh(10.0e-3, 40)          # 10 mm, 40 cells, 1 m² cross section

    bc_set = BoundaryConditionSet(
        thermal = (top    = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0)
                            + ConvectiveBC(h = 10.0, T_inf = 300.0),
                   bottom = AdiabaticBC()),
        mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
    )

    return PyrolysisProblem(;
        mesh     = mesh,
        material = material,
        bc_set   = bc_set,
        T_initial = z -> 300.0,
        ξ_initial = [z -> 1190.0, z -> 0.0, z -> 0.0],
        tspan    = (0.0, 300.0),
        output_times = collect(range(0.0, 300.0, length = 151)),
    )
end
```

A few rules that keep `p_inject` consistent:

- **Everything not in `θ` is fixed.** Read fixed values from `base` if it is
  convenient, or just hard-code them as above.
- **Keep the time grid and the mesh fixed.** `tspan`, `output_times`, mesh
  thickness and `n_cells` should be plain literals, never functions of `θ`, so
  every perturbed solve reports the same outputs at the same times. You perturb
  physical parameters, not the time grid or the mesh count.
- **Scale the parameters.** `A ~ 10¹³`, `E ~ 10⁵` and `h ~ 10⁶` differ by many
  orders of magnitude, and a finite-difference step is relative to each entry.
  Pass `log10(A)` rather than `A` and apply the inverse transform inside
  `p_inject`, as above; the same scaling helps an optimizer (§13.7).
- **`yields` must sum to 1.0** for mass conservation (Technical Reference §6.5);
  `Reaction(...)` validates this at construction. If you make a yield a parameter
  you must rebuild the complementary yields so they still sum to 1.

### What can be a parameter `θ`

Anything that enters a constructor as a number can be a parameter. Common, useful
handles:

| Parameter | Where it lives | Notes |
|---|---|---|
| `A_i`, `E_i` | `Reaction(...; A=, E=)` | the dominant kinetic sensitivities; pass `log10(A)` |
| `h` (heat of reaction) | `Reaction(...; h=)` | scalar, tuple `(a,b)` → linear, or a closure |
| `ρ_j`, `c_p`, `k_j` | `SolidComponent(...; ρ=, c=, k=)` | pass a number, or a `CallableProperty` closing over `θ` |
| `λ_j`, `κ_j` | component `λ=`, `κ=` | superficial matrix transfer / permeability |
| `ε_j`, `a_j`, `α_j` | component `ε=`, `absorptivity=`, `α=` | emissivity / surface absorptivity / mass-basis absorption coefficient |
| BC parameters | `HeatFluxBC(flux)`, `ConvectiveBC(h=,T_inf=)`, `RadiativeFluxBC(flux)`, … | external flux, `h_conv`, `T_∞` |
| mixing `β` | `MixingSpec(WEIGHTED, β)` | conductivity / transport blend weight |

For a temperature-dependent property whose coefficients are parameters, build the
property as a closure over `θ`:

```julia
# θ = [a, b]; c_p(T) = a + b*T
cp = CallableProperty(T -> θ[1] + θ[2] * T)
virgin = SolidComponent(:virgin; ρ = 1190.0, c = cp, k = 0.20)
```

`Reaction` accepts a scalar `h` (a constant), a tuple `h = (a, b)` (linear in `T`,
`a + b*T`), or a property object such as `StateDependentProperty((T, ξ) -> ...)`
for composition-dependent heats (Technical Reference §6.6).

---

## 13.3 Local sensitivity by finite differences

A central difference of the whole solve approximates the Jacobian of an output
`y` with respect to `θ`:

```text
∂y/∂θ_k ≈ [ y(θ + h_k e_k) − y(θ − h_k e_k) ] / (2 h_k)
```

`FiniteDiff.finite_difference_jacobian` does the bookkeeping. With the
`p_inject` of §13.2:

```julia
using Pyrolysis, FiniteDiff

θ0 = [13.0, 1.88e5, 8.70e5]          # [log10(A / s⁻¹), E (J/mol), h (J/kg)]
base = p_inject(nothing, θ0)          # this p_inject ignores `base`

solve_opts = (radiation_model = SURFACE_ABSORPTION, abstol = 1e-9, reltol = 1e-7)
qoi(sol) = [sol.extras.total_mass[end],                     # mass left [kg/m²]
            sum(sol.surface_T) / length(sol.surface_T)]     # mean surface T [K]
y(θ) = qoi(solve(p_inject(base, θ); progress = false, solve_opts...))

y0 = y(θ0)
J  = FiniteDiff.finite_difference_jacobian(y, θ0, Val(:central); relstep = 1e-4)
# J[i, k] = ∂y_i/∂θ_k; column 1 is per decade of A
```

- `y` must return a vector of the same length at every `θ`. Values on the fixed
  `output_times` grid are fine; anything whose length depends on the trajectory
  (the number of steps taken, a profile filtered of the `NaN` entries of
  deactivated cells) breaks the Jacobian assembly.
- For a scalar output use
  `FiniteDiff.finite_difference_gradient(f, θ, Val(:central); relstep)`.
- The step for entry `k` is `max(relstep * abs(θ_k), absstep)`, and `absstep`
  defaults to `relstep`. Pass `relstep` explicitly rather than relying on
  `FiniteDiff`'s default (about `6e-6` for central differences); §13.4 explains
  how to pick it.
- The cost is `2p` perturbed solves for `p = length(θ)`, plus the base solve.
  They are independent, so they parallelize (§13.5).

Pass every option that changes the solution — `radiation_model`, `use_ale`,
`energy_state`, `deactivation`, `threshold`, `band`, the tolerances,
`integrator_policy`, `dtmax`, `saveat` — identically to every
solve, here through `solve_opts` (Technical Reference §17.7.1). An option that
differs between the `+h` and the `−h` solve adds its own effect, divided by
`2h`, to the estimate.

---

## 13.4 Choosing the step

A finite difference balances two errors: truncation error, which grows as `h²`
for central differences, and the noise `ε` the time integration leaves in `y`,
which contributes about `ε/h`. On a well-posed problem the noise is small and
changes smoothly with `θ` — a small enough perturbation leaves the integrator's
step sequence unchanged — so the estimate settles over a wide range of steps.
On the §13.2 problem at `reltol = 1e-7` and `abstol = 1e-9` (the default
integrator; the base solve accepts 295 steps and rejects 23, in about 0.03 s
once compiled), the derivatives with respect to the three entries of `θ`
differ from those at `relstep = 1e-4` by at most (measured):

| Output | `relstep = 1e-2` | `1e-3` | `1e-5` to `1e-7` |
|---|---|---|---|
| peak surface temperature | 5.5 % | 0.061 % | ≤ 0.024 % |
| `T_s` at `t = 150 s` | 28 % | 0.40 % | ≤ 0.018 % |
| mean surface temperature | 0.19 % | 0.0016 % | ≤ 0.0065 % |
| final mass, `total_mass[end]` | 0.067 % | 0.0007 % | ≤ 0.0007 % |

The large steps are truncation error, worst for values at one time, which move
with the reaction front; the small steps differ by the integration error the
tolerance leaves. So:

1. **Start from `relstep = 1e-4`** for an output that passes no event, as here.
2. **Check** by repeating with a step ten times larger and ten times smaller. If
   the estimates agree, keep them. If they scatter, the output is not smooth in
   `θ` at this point; look for one of the causes in §13.9.
3. **Qualify a derivative you rely on** — for a calibration, an uncertainty
   estimate, or an objective that samples a burnout — with the convergence
   check of §13.4.1, which chooses the step and the tolerance together.
4. **Give the condensed components a small `λ`.** A closed matrix is often
   non-smooth in `θ` as well. The §13.2 material with `λ = 0` on its solids (§13.9)
   needs 2,016 accepted and 379 rejected steps
   where `λ = 1e-6` needs 295 and 23; a `1e-6` relative change in `A` moves
   `T_s` by up to 0.29 K (`8e-6` K with `λ = 1e-6`); and the derivative of the
   peak surface temperature with respect to `log10(A)` reads −1.08, −0.83,
   −3.1 and +48.8 K at `relstep = 1e-3`, `1e-4`, `1e-5` and `1e-6`, against
   −1.123 K at every one of those steps with `λ = 1e-6` (measured at
   `reltol = 1e-7`).

### 13.4.1 The convergence check

The step and the tolerance are chosen per case by a convergence check. Perturb
each parameter relatively by `±h` at `h` = 1, 2, 4 and 8e-3 and at two
tolerances (`reltol = 1e-7` and `1e-8`, `abstol` scaled with `reltol`), form
the central differences `D(h)` and the Richardson extrapolants of successive
steps,

```text
R(h) = (4 D(h) − D(2h)) / 3
```

which remove the `h²` truncation term, and take the value where the
extrapolants of two successive pairs agree within 5 % and the two tolerances
agree within 5 % at those steps. A step too large carries the objective's
curvature; a step too small carries the solve's error, or the objective's own
roughness where it samples an event, such as a deactivation, at the data's
times (§13.4.2). The check costs `8p` solves per tolerance for `p`
parameters; they are independent and parallelize like any other perturbed
solves (§13.5).

A self-contained helper for one parameter and a scalar output; `y(θ, reltol)`
solves the problem at `θ` with that tolerance and reduces the solution to a
number:

```julia
# The relative spread of two values; infinite when their signs differ.
spread(a, b) = sign(a) == sign(b) != 0 ? abs(a - b) / min(abs(a), abs(b)) : Inf

function fd_check(y, θ0, k; steps = (1e-3, 2e-3, 4e-3, 8e-3), reltols = (1e-7, 1e-8),
                  agree = 0.05)
    D = map(reltols) do rt                                # D[tolerance][step]
        map(steps) do η
            δ = η * abs(θ0[k])
            θp = copy(θ0); θp[k] += δ
            θm = copy(θ0); θm[k] -= δ
            (y(θp, rt) - y(θm, rt)) / (2δ)
        end
    end
    Dt = D[end]                                           # the tighter tolerance
    R = [(4Dt[j] - Dt[j+1]) / 3 for j in 1:length(steps)-1]
    s = [spread(R[j], R[j+1]) for j in 1:length(R)-1]     # windows of three steps
    j = argmin(s)
    s[j] <= agree || return (value = NaN, window = (), tolerances_agree = false, D, R)
    window = steps[j:j+2]
    ok = all(i -> abs(D[1][i] - Dt[i]) <= agree * abs(Dt[i]), j:j+2)
    return (value = R[j], window, tolerances_agree = ok, D, R)
end
```

A derivative is qualified when a window is found and `tolerances_agree` is
`true`; its value is the extrapolant of the window's smaller pair. On the
§13.2 problem:

```julia
opts_at(rt) = (radiation_model = SURFACE_ABSORPTION, reltol = rt, abstol = 1e-2 * rt)
Ts150(θ, rt) = solve(p_inject(base, θ); opts_at(rt)...).surface_T[76]   # T_s at 150 s

c = fd_check(Ts150, θ0, 1)            # ∂T_s(150 s)/∂log10(A)
c.value, c.window, c.tolerances_agree
# (1.99706…, (0.001, 0.002, 0.004), true)
```

Here the differences at `reltol = 1e-8` are 1.9929, 1.9803, 1.9304 and 1.7383 K
per decade of `A` at the four steps — the largest step 13 % off through its
truncation error — and the extrapolants 1.9971, 1.9969 and 1.9944; the window
is 1 to 4e-3 and the value lies within 0.02 % of the `relstep = 1e-4` estimate
at the same tolerance. All twelve derivatives of the four outputs of the table
above with respect to the three entries of `θ` pass, with the window 1 to 4e-3
or 2 to 8e-3 (measured).

For the V-BO-01 burnout deck (Technical Reference §18; 60 PMMA cells, the mean
square misfit `J` of the mass-loss rate against Gpyro V2, in
(g m⁻² s⁻¹)²), with each parameter perturbed relatively, `p = p₀ (1 ± h)`,
the check gives `dJ/d ln α` = −24.65 (the PMMA absorption coefficient),
`dJ/d ln q` = 957.7 (the incident flux) and `dJ/d ln A` = 32.57, with steps
of 1 to 4e-3, 2 to 8e-3 and 1 to 2e-3 usable within 5 % at `reltol` 1e-6 to
1e-8; a step of 2e-3 at `reltol = 1e-7` serves all three. These numbers are
that case's; repeat the check for another deck or objective.

### 13.4.2 Steps through a burnout

With `deactivation = true` (Chapter 10) a burnout rewrites the state in
events. A located event happens at the first root of the threshold margin, so
its time is a smooth function of the parameters and the derivative of an
output through the event exists. An objective that samples the solution at
fixed times sees the event's burst move across its sample times, which adds a
roughness with the period of one sample interval in the event time. On V-BO-01
the deactivation moves 0.46 s per 1e-3 of flux against the reference's 1 s
samples, and the difference at `h = 1e-3` departs by 6 % at every tolerance,
the misfit before the burnout staying smooth to 1e-5; the convergence check's
usable steps exclude that step, which is why the flux derivative uses 2 to
8e-3.

A perturbation that changes an event's decision — a cell moving into or out of
the near-threshold band, or one invocation splitting into two — changes the
merged state by a finite amount, and a pair of solves on the two sides of such
a change measures the jump, not the derivative. Compare
`sol.statistics.invocations` and `sol.events` between the perturbed solves;
they should match (on V-BO-01 every run of the check has one invocation).

## 13.5 Running the perturbed solves in parallel

The `2p` perturbed solves are independent. `parameter_sweep` (Chapter 12) runs a
list of parameter vectors with `p_inject` as its `modify` and distributes them
over `Distributed` workers when any are present:

```julia
h   = max.(1e-4 .* abs.(θ0), 1e-4)                           # FiniteDiff's step, relstep 1e-4
pts = [θ0 .+ s .* h[k] .* (eachindex(θ0) .== k) for k in eachindex(θ0) for s in (1, -1)]
ys  = parameter_sweep(base, pts; modify = p_inject, extract = qoi, solve_opts...)
J   = reduce(hcat, [(ys[2k-1] .- ys[2k]) ./ (2h[k]) for k in eachindex(θ0)])
```

This builds the same central-difference Jacobian as §13.3. Define `p_inject`
and `qoi` with `@everywhere` when you run on workers (Chapter 12). The `8p`
solves of a convergence check (§13.4.1) run the same way, with the points
`θ0 ± η |θ0[k]| e_k` for each step `η` and one sweep per tolerance (the
tolerances are `solve` keywords, the same for every point of a sweep).

---

## 13.6 What the derivative means

A finite difference of `solve` is the derivative of the *discretized* model —
mesh, tolerances and all — not of the continuum equations. It changes with the
mesh like any other output, so take sensitivities on the mesh you calibrate on,
and recheck them if you refine it. Near a point where the output is not smooth
in `θ` (§13.9) the two one-sided differences disagree and the central difference
averages them; compare `y(θ + h e_k) − y(θ)` with `y(θ) − y(θ − h e_k)` when you
suspect one.

---

## 13.7 Inverse analysis: fitting parameters to data

Sensitivities support **inverse analysis** — recovering material parameters from
TGA, DSC, MCC, or cone-calorimeter measurements. The pattern is:

1. **Write `p_inject(base, θ)`** that rebuilds the problem with the candidate
   parameters at the right places (§13.2). Make sure `output_times` matches the
   times at which you have data so simulated and measured curves align.
2. **Write a scalar loss** comparing the relevant simulated field
   (`sol.surface_T`, `sol.mass_loss_rate`, `sol.extras.total_mass`, …) to data.
3. **Minimize it.** A derivative-free optimizer needs only the loss; a
   gradient-based one also needs a finite-difference gradient (`2p` solves per
   gradient).

The shipped fitting workflow, `examples/inverse_analysis/inverse_white_pine.jl`,
is derivative-free: `Optim.jl`'s `Fminbox(NelderMead())` on the loss, with a
`FiniteDiff` Hessian at the optimum for the standard errors (§14.6). It is robust
to the non-smooth responses of §13.9 and is the recommended starting point.

A gradient-based alternative hands `Optim` a central-difference gradient:

```julia
using Pyrolysis, FiniteDiff, Optim

T_data = load_my_surface_temperature()   # Vector{Float64} at output_times, your data
loss(θ) = sum(abs2, solve(p_inject(base, θ); progress = false,
                          solve_opts...).surface_T .- T_data)
g!(G, θ) = FiniteDiff.finite_difference_gradient!(G, loss, θ, Val(:central);
                                                  relstep = 1e-4)

θ0  = [13.0, 1.88e5, 8.70e5]             # [log10(A), E, h]
res = optimize(loss, g!, θ0, LBFGS())
θ_fit = Optim.minimizer(res)
```

Gradient methods stall when the loss is not smooth in `θ` (§13.9); switch to
`NelderMead()` if the line search keeps failing. A loss that compares a curve
through a burnout with data at fixed times carries the roughness of §13.4.2;
take its gradient's step from the convergence check (§13.4.1).

> **Scale your parameters.** Optimize `log10(A)` rather than `A`, and
> non-dimensionalize the rest if their magnitudes differ widely, so the optimizer
> sees comparable scales; otherwise the line search struggles and the gradient is
> lopsided.

The fitting workflows live under `examples/inverse_analysis/`.

---

## 13.8 Global (Sobol) sensitivity via the sweep harness

Variance-based global sensitivity quantifies how much of an output's variance each
input (or group of inputs) is responsible for, over a *distribution* of inputs
rather than at a single point. Pyrolysis.jl has no dedicated Sobol function;
instead you build a sampling design, run it through `parameter_sweep`
(Chapter 12), and post-process.

The workflow has three stages:

**1. Sample the parameter space.** Owen-scrambled Sobol quasi-random samples
from `QuasiMonteCarlo.jl` suit this, transformed to each input's distribution
(correlated groups through the Cholesky factor of their covariance):

```julia
using QuasiMonteCarlo, Distributions, LinearAlgebra

# n_sobol unit-hypercube points, then map to each group's distribution.
sobol_unit = QuasiMonteCarlo.sample(
    n_samples, zeros(n_sobol), ones(n_sobol),
    SobolSample(R = OwenScramble(base = 2, pad = 32)),
)
# ... Φ⁻¹ to standard normal, Cholesky of the group covariance, t-scaling ...
# samples[:, j] is the j-th 16-parameter realization θ_j
```

**2. Solve every sample.** Each column of `samples` is a full parameter vector
`θ`; a `build_and_solve(θ)` function, the `p_inject` of §13.2, rebuilds the
material and problem and solves it. Because every solve
is independent, this parallelizes cleanly with `Distributed.jl`:

```julia
using Distributed
@everywhere using Pyrolysis

# build_and_solve(θ) rebuilds the material/problem from θ and returns a solution.
# extract_qois(sol) reduces it to scalar QoIs + curves.
results = pmap(j -> extract_qois(build_and_solve(samples[:, j])), 1:n_samples)
```

This is the same separation as `parameter_sweep`: an immutable base, a `modify`/
`build_and_solve` that materializes a fresh problem per point, and an `extract`
that pulls out quantities of interest (peak MLR, time to ignition, total mass
loss, peak surface temperature, MLR/temperature curves, …). For a long study,
run `pmap` over the sample ids that have no result on disk yet, wrap each solve
in `try`/`catch` and write each run's results as it finishes, so an interrupted
study resumes where it stopped (§12.7 treats the same fault tolerance for
sweeps).

**3. Decompose the variance.** A Polynomial Chaos Expansion (PCE) surrogate
fitted to each scalar QoI gives first-order and total Sobol indices analytically
from its coefficients, for single inputs or for *groups* of them (Technical
Reference §17.5); a bootstrap of the fit gives confidence intervals. Grouping the
inputs by the measurement that supplied them reports how much of each QoI's
variance each *source* explains. A lighter-weight alternative is
**Standardized Rank Regression Coefficients (SRRC)**, which need only the sampled
`(θ, QoI)` pairs and no surrogate.

> **You do not need PCE to get useful global sensitivity.** SRRC (rank regression
> of standardized inputs against the QoI) is a few lines on top of the sweep
> output and is robust for monotone responses. Use PCE when you want variance
> *decomposition* with interaction terms. Either way, the expensive part is the
> `N_samples` solves, which the harness parallelizes.

Global sampling spans parameter ranges far wider than a finite-difference step,
so the solver noise of §13.4 is small next to the response it measures.

For the theory of variance-based sensitivity and its relation to the sweep
harness, see Technical Reference §17.5.

---

## 13.9 Pitfalls

Sensitivities are only meaningful where the map `θ -> output` is well-behaved.
The package uses smooth constructions where it can (tanh temperature gates, the
one-sided depletion limiter, limited face values, C¹ guards — Technical
Reference §17.6), but several configurations still spoil a derivative:

- **Transport support and local roots.** Closed channels are legal. A changing
  series barrier, an unsupported matrix endpoint, a singular interface root or
  a donor switch can limit differentiability. Check the diagnosed root residual
  and qualify finite differences within the same constitutive branch (§7.5).

- **Each solve from its own initial state.** Every perturbed solve must
  integrate the same map from the initial state its own problem defines.
  `solve` always does: `setup` evaluates the problem's `T_initial` and
  `ξ_initial` at the cell centres. On the custom-loop path (`setup` and
  `integrate`, §11.8), set up each perturbed problem afresh and keep
  `integrate`'s default `u0`; a state carried over from another solve makes
  the result depend on history that `p_inject` does not rebuild. A parameter
  that enters the initial condition (an initial density) also sets the cells'
  reference condensed masses, and with them the mass tolerances and the
  deactivation threshold; the finite difference includes that dependence, as
  it should.

- **Non-smooth lateral-shrinkage laws.** Under a `lateral_shrinkage_law` the
  cross section follows `A = A₀ · law(χ̄)`, closed by two algebraic rows, one of
  which differentiates the law with ForwardDiff along the column's conversion
  rates (Technical Reference §17.6, item 3, and §17.7.2). A `law` with a kink
  (a hard `min`/`max`, or a piecewise definition with a slope discontinuity)
  makes the output non-smooth in any parameter that moves `χ̄` across the kink.
  Use smooth shrink/swell laws.

- **Deactivation events.** With `deactivation = true` the located event's time
  is a smooth function of the parameters, so the derivative through a burnout
  exists; but an objective sampled at fixed times sees the event's burst move
  across its sample times, and a perturbation that changes which cells an
  event takes changes the state by a finite amount. §13.4.2 shows how the
  convergence check handles the first; compare `sol.statistics.invocations`
  and `sol.events` between the perturbed solves to detect the second.

- **Tanh-gate leakage.** A reaction with a finite `T_min` or `T_max` is gated
  by `0.5·(1 + tanh((T − T_min)/gate_width))` (mirrored at `T_max`), with
  `gate_width` 1 K by default (Technical Reference §6.2). The factor is 0.5 at
  the edge, about 0.12 one gate width outside the window and 0.02 two widths
  outside. Near those edges, `∂r/∂T_min` and `∂r/∂T_max` are smooth but not
  physically meaningful at the very edge of the window; interpret
  gate-boundary sensitivities with care.

---

## 13.10 Quick reference

| Task | Call |
|---|---|
| Jacobian of an output | `FiniteDiff.finite_difference_jacobian(θ -> y(solve(p_inject(base, θ))), θ0, Val(:central); relstep)` |
| Gradient of a scalar loss | `FiniteDiff.finite_difference_gradient(loss, θ0, Val(:central); relstep)` |
| Qualify a derivative | `fd_check(y, θ0, k)`: steps 1, 2, 4, 8e-3, `reltol` 1e-7 and 1e-8, Richardson extrapolants within 5 % (§13.4.1) |
| Perturbed solves in parallel | `parameter_sweep(base, pts; modify = p_inject, extract)` (§13.5) |
| Global/Sobol | sample → `pmap`/`parameter_sweep` → PCE or SRRC (§13.8) |

**Defaults to remember.** Start from `relstep = 1e-4` and check it with steps
ten times larger and smaller (§13.4); qualify a derivative you rely on, and any
derivative through a burnout, with the convergence check (§13.4.1); pass
`log10(A)`, not `A`; give the condensed components a small `λ` (§13.9). For sensitivity-safe solves: start every
solve from its own problem's initial state, pass the same `solve` options to
every perturbed solve, and compare `sol.statistics.invocations` between them
when `deactivation = true`.

For parameter sweeps (discrete response maps) see Chapter 12; for the solution
fields and accessors used in the outputs see Chapter 9; for the solver options
see Chapter 8; for the underlying theory see Technical Reference §17.

---

# 14. Worked Examples and Tutorials

This chapter walks through the example scripts shipped in the `examples/`
directory of Pyrolysis.jl. Each example is a complete, runnable workflow that
exercises a different combination of physics (radiation models, lumped gas
transport, moisture, ALE shrinkage), solver options, and post-processing. For
each one we state what is being modeled, which simulation modes and boundary
conditions are configured, how to run it, what outputs to look at, and which
chapters of the Technical Reference derive the underlying physics. The code
fragments here are drawn from the shipped scripts; where a snippet is
abbreviated, the original file is cited so you can read it in full.

All example code uses the package's coordinate convention: `z = 0` is the back
face (tag `:bottom` by default) and `z = L` is the exposed surface (tag `:top` by
default); heat enters from the top and the material recedes downward. SI units are used throughout
(see Technical Reference §2).

The examples live in `examples/` with their own `Project.toml` environment that
adds `Plots` (and a few helper packages) on top of Pyrolysis. Run them from the
repository root:

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate()'   # first time only
julia --project=examples examples/06_cone_calorimeter.jl
```

or from a Julia session started in the repository root:

```julia
using Pkg
Pkg.activate("examples")
Pkg.instantiate()         # first time only

include("examples/06_cone_calorimeter.jl")
```

Scripts that write files write them into the working directory (the repository
root: `cone_calorimeter_*.png`, `douglas_fir_*`, `ptw_*`), into `output/`, or
into `results/` directories beside the scripts. Every simulation script takes
the environment variable `PYROLYSIS_SMOKE=1`: a short run (10–20 s of simulated
time, and a subset of the cases where a script loops over many) that checks the
script works and writes the same files as a full run:

```bash
PYROLYSIS_SMOKE=1 julia --project=examples examples/06_cone_calorimeter.jl
```

`examples/README.md` lists every script with its fixtures, its outputs and its
smoke command. `examples/douglas_fir_deck.jl` is not a script: it defines the Douglas
fir deck the convergence study solves (§14.3) and runs nothing of its own.

A roadmap of what each example demonstrates:

| Example file | Physics highlighted | Modes | §14 |
|---|---|---|---|
| `06_cone_calorimeter.jl` | PMMA cone, single-step kinetics, incident flux at the surface (`SURFACE_ABSORPTION`) | ALE, deactivation | 14.1 |
| `07_douglas_fir_cone.jl` | Wood, multi-step kinetics, lumped gas transport, the phase change of the moisture | ALE, SURFACE_ABSORPTION, LumpedTransfer | 14.2 |
| `convergence_douglas_fir.jl` | Grid-convergence study of the Douglas fir deck of `douglas_fir_deck.jl` | the wood of 07 at 50 kW/m², ALE, swept over `n_cells` | 14.3 |
| `08_pressure_treated_wood_cone.jl` | Treated wood transcribed from ThermaKin, its one-way drying step, lumped gas transport | ALE, SURFACE_ABSORPTION, LumpedTransfer | 14.4 |
| `08_gas_transport.jl` | Lumped and dusty-gas transport, finite film | Moving mesh, both transport models | 14.5 |
| `macfp/macfp_gasification.jl` | MaCFP-4 white-pine gasification targets (10/30/60 kW/m², 6/18 mm), the calibrated model of §14.6 at a constant cross section | ALE, SURFACE_ABSORPTION, threads | — |
| `inverse_analysis/inverse_white_pine.jl` (with `validate_thickness.jl`, `plot_diagnostics.jl`, `plot_stage2_theta.jl`) | Parameter estimation from data | ALE, optimization | 14.6 |

---

## 14.1 PMMA cone calorimeter (`06_cone_calorimeter.jl`)

The executable example defines virgin polymer, residual char, MMA and inert
air, with temperature-dependent thermal properties and decomposition into
MMA. The condensed phases declare nominal pore volume and superficial
lumped transfer. `PYROLYSIS_PMMA_POROSITY` selects the nominal porosity for
sensitivity studies. The atmospheric reservoir contains air, and the initial
air inventory follows the pore EOS at 300 K.

The top receives radiation, reradiates, and exchanges with a 330 K heat and
mass film. Incoming air carries that reservoir enthalpy. The bottom is
insulated and impermeable. The solve uses ALE, surface absorption and
surface deactivation.

```bash
PYROLYSIS_SMOKE=1 julia --project=examples examples/06_cone_calorimeter.jl
```

Inspect `sol.gas.pressure`, `sol.gas.porosity` and `get_boundary_exchange` alongside
temperatures, mass loss and thickness. Mesh, nominal porosity and pressure
error budget must be varied jointly when assessing dense-polymer results.

---

## 14.2 Douglas fir cone calorimeter (`07_douglas_fir_cone.jl`)

The wood example includes multi-step pyrolysis, bound moisture and its vapour,
and inert pore air. The moisture and its vapour exchange through a two-way phase
change on the CAST spruce isotherm, held by the wood and its four intermediates and
not by the char (§4.14):

```julia
phase_changes = (
    PhaseChange(:moisture, :MOISTURE => :WATER_VAPOR;
                activity = CAST_SPRUCE,
                sorbents = (:DF, :DF_int1, :DF_int2, :DF_int3, :DF_int4)),
),
```

The water evaporates where the wood heats and condenses where the vapour driven
inward meets cooler wood, so the moisture rises ahead of the drying front and the
back face holds near the temperature at which the bound water's equilibrium pressure
meets the pore pressure. The pore vapour starts in equilibrium with the water and the
air at the rest of 101325 Pa (`equilibrium_vapour_pressure`,
`equilibrium_vapour_concentration`, `background_gas_concentration`), and the ambient
air carries the humidity in equilibrium with the initial moisture at 300 K (30.7 %),
so the conditioned sample is at rest before the heater acts. Condensed phases provide
skeletal densities, lumped matrix transfer and permeability. The complete atmospheric
reservoir has incoming air at the same temperature as the external thermal film.

```bash
PYROLYSIS_SMOKE=1 julia --project=examples examples/07_douglas_fir_cone.jl
```

The moving mesh, radiation and deactivation choices are explicit solve
keywords. Use the species boundary diagnostics to separate combustible-gas
escape from vapor transport and air ingress. Reconstructing flux from the
initial mesh or only the pressure gradient would omit parts of this balance.

The script reports the water evaporated and condensed over the run from
`extras.evaporation_rate` and `extras.condensation_rate` (§9.3), and its results CSV
carries the net water-vapour production (`mlr_gen_water`, evaporation less
condensation) and the net exchange at the drying front (`phase_change_rate_front`).
At the default exchange rate about 40 % of the water evaporated condenses again, and
the vapour runs at most 11 % above its equilibrium pressure; the results are flat in
the exchange rate from `1e2` to `1e4` 1/s (Technical Reference §6.7.5).

---

## 14.3 Grid-convergence study (`convergence_douglas_fir.jl`)

### What it models

The Douglas fir cone case of §14.2 at 50 kW/m² (14 components, five reactions and
the phase change of the moisture), solved at six spatial resolutions
(480, 240, 120, 60, 30, 15 cells → 0.025–0.8 mm cells) to quantify how coarse
the mesh can be before the quantities of interest (peak MLR, time to ignition,
total mass loss, peak surface temperature, solve time) drift from the finest-grid
reference. This is the spatial half of the verification workflow in Technical
Reference §18.

### How it is structured

The deck lives in `examples/douglas_fir_deck.jl`, which loads with `Pyrolysis` alone
and runs nothing of its own. It defines `douglas_fir_material(; grain = false)`, the
fourteen-component wood (§14.2's, with the phase change of its moisture);
`douglas_fir_line(n_cells; t_end = 600.0, output_times)`, the 12 mm line of `n_cells`
equal cells at 50 kW/m², the top heated, convective and re-radiating and open to the
ambient air through an explicit film, the back adiabatic and impermeable, the wood at
6 % moisture on a dry basis with its pore vapour in equilibrium with the bound water
and the rest of 101325 Pa air;
`douglas_fir_section(nx, ny; sides = :open, grain = false, fixed = true, t_end = 60.0,
output_times)`, the same deck on a planar section 5 cm wide and 12 mm deep, its mesh fixed
or, with `fixed = false`, built to move with the solid; and
`DOUGLAS_FIR_SOLVE`, the solve keywords beside `use_ale` (`abstol = 1e-9`,
`reltol = 1e-7`, `dtmin = 1e-14`, `radiation_model = SURFACE_ABSORPTION`,
`min_thickness = 0.5e-3`). The script includes the file on every worker and wraps the
build and the solve in a function of the cell count, so each resolution builds its
problem afresh and the workers share no mutable state:

```julia
const DECK = joinpath(@__DIR__, "douglas_fir_deck.jl")
@everywhere include($DECK)

@everywhere function build_and_solve(n_cells::Int)
    t_end = SMOKE ? 10.0 : 600.0   # [s]
    problem = douglas_fir_line(
        n_cells;
        t_end,
        output_times = collect(range(0.0, t_end, length = SMOKE ? 11 : 3601)),
    )

    # --- Solve ---
    solution = solve(problem; DOUGLAS_FIR_SOLVE..., progress = false, use_ale = true)

    return solution
end
```

`SMOKE`, defined on every worker at the top of the script, is whether
`PYROLYSIS_SMOKE=1` is set.

### How to run it

The grid sizes are independent, so the study parallelizes trivially with
`Distributed.pmap`. The script loads packages on all workers and calls
`pmap(build_and_solve, GRID_SIZES)`:

```bash
julia --project=examples examples/convergence_douglas_fir.jl            # sequential (1 worker)
julia -p auto --project=examples examples/convergence_douglas_fir.jl    # parallel (all cores)
julia -p 4 --project=examples examples/convergence_douglas_fir.jl       # 4 workers
```

```julia
using Distributed
@everywhere begin
    using Pyrolysis
    using LinearAlgebra
end
solutions = pmap(build_and_solve, [480, 240, 120, 60, 30, 15])
```

The script writes its tables and figures to `examples/convergence_results/`; its
smoke run solves the two coarsest grids over 10 s.

### What to look at

The script tabulates scalar QoIs and their relative error versus the 480-cell
reference, and computes curve-level `L2` errors for the MLR, surface, and back
temperature traces. The takeaway you want from any convergence study is the
coarsest mesh whose QoI error is below your tolerance (e.g. 1%). Because output
is saved to a fixed `output_times` grid, the curve `L2` comparison is
element-wise across resolutions:

```julia
mlr_l2 = norm(r.mlr_curve .- ref.mlr_curve) / norm(ref.mlr_curve) * 100   # [%]
```

Cross-reference: the same kind of distributed sweep is also available through the
package's `parameter_sweep` helper, with a `modify` that replaces the mesh
(§12.6 and §14.7); this script calls `pmap` over its own `build_and_solve(n)`, which
builds the whole problem at each resolution through
`douglas_fir_line(n; t_end, output_times)` and solves it with `DOUGLAS_FIR_SOLVE` on a
moving mesh.

The same deck file builds the wood on a planar section: `douglas_fir_section(nx, ny)`
is the line's deck on a `box_mesh` of `nx × ny` equal cells, fixed at every node, 5 cm wide
and 12 mm deep, its top and bottom as the line's and its sides open to the ambient air (both
convective and re-radiating at 300 K and exchanging gas with the line's reservoir
through the film the heat–mass analogy gives), or with `sides = :sealed` adiabatic and
impermeable; `grain = true` gives the six solids their gas transfer coefficient ten
times and their permeability a thousand times larger along the grain than across it,
under `orientation = grain_along(1; radial = 2)`, the grain along the section's width.
It is solved on the fixed mesh:

```julia
include("examples/douglas_fir_deck.jl")
problem = douglas_fir_section(20, 10; grain = true)
solution = solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = false)
```

The first solve of a process compiles the section's residual and Jacobian: with its
grain, alone on one core, the first `setup` takes about 10 s, the first `residual!`
about 11 s and the first `jacobian!` about 24 s, at 5,000 cells as at 2×10⁴
(§15.13.2, §15.13.3).

`fixed = false` builds the same section to move with the solid: the nodes of its bottom are
pinned, and its columns are the lines of nodes through its depth. It is solved with
`use_ale = true`:

```julia
problem = douglas_fir_section(20, 10; grain = true, fixed = false)
solution = solve(problem; DOUGLAS_FIR_SOLVE..., use_ale = true, pressure_tolerance = 10.0)
```

No closure is named: a mesh of quadrilaterals that declares its columns takes the column
closure, which keeps every node to its column (§8.7) and under which the gas moves and the
grain turns with the rows (§6.8.4, §6.8.5). The deck's `min_thickness` of 0.5 mm is then the
least length of a column, 12 mm at the start, and not of a cell, so cells thinner than it
run. `pressure_tolerance` is the call's and not the deck's: 10 Pa is what the section's long
runs take (§15.13.3). `solution.columns.thickness` holds the length of every line of nodes
through the depth at each output time and `solution.extras.thickness_history` their mean over
the width (§9.7). Over 600 s
(`t_end = 600.0`) the solve reaches its end on 20 × 10 and on 40 × 20 cells, its columns
0.61 of their 12 mm on average. On the way its columns shrink unevenly and its rows tilt, by
at most 20.3° on 20 × 10 cells and 31.2° on 40 × 20, between 410 and 425 s: there the
two-point flux leaves out 0.037 and 0.060 of a face's conductance along the grain, against
the limit of 0.3 at which a solve ends, a limit that bounds no error of the flux (§6.8.4).
At 600 s the rows are back to 3.3° and 5.2°.
These largest tilts are read over every accepted step: output times far apart miss them.
§15.13.4 sizes such a run.

---

## 14.4 Pressure-treated wood (`08_pressure_treated_wood_cone.jl`)

### What it models

Cone pyrolysis of fire-retardant pressure-treated wood (PTW) with moisture, at
50 kW/m², 12 mm on 240 cells, transcribed from a ThermaKin deck (`PTW.cmp`) for
comparison with it. Structurally similar to Douglas fir but with a different
component ordering (water and water vapor come first), three solid intermediates
between the virgin wood and the char instead of four, and five reactions. Its water
leaves by ThermaKin's one-way drying reaction, not by a phase change, so the vapour it
drives inward does not condense (§4.14.5). It exercises the same lumped gas transport +
surface-absorption + ALE stack.

### Material highlights

Twelve components: `WATER` (liquid), `WATER_VAPOR` (gas), `PTW`/`PTW1`/`PTW2`/
`PTW3`/`Char` (solids, with skeletal densities `ρ_intrinsic`), `PTW_gas1`…`PTW_gas4`
(gases), and the background `AIR` (gas, initialized to 1 atm in the pores by
`background_gas_concentration`). The liquid water is bound water absorbed into
the cell walls, not a separate phase:

```julia
LiquidComponent(:WATER;
    ρ = 1000.0,        # liquid water [kg/m³]
    c = water_cp,
    k = 0.6,           # liquid water [W/(m·K)]
    ε = 0.81,
    α = 1000.0,        # not used with SURFACE_ABSORPTION
    κ = 0.0,           # liquid blocks Darcy flow
)
```

The water holds its own volume, so drying shrinks the wood, and it conducts
and emits by its volume share. It declares neither `λ` nor `κ`, so it is no
part of the gas-transport matrix; its mass, heat capacity, evaporation energy
and skeletal occupancy remain. A liquid that should join the matrix, such as
a melt, declares its transport coefficients explicitly.

### Reaction heats and rates

Pyrolysis.jl uses `h > 0` for endothermic reactions and `h < 0` for
exothermic reactions. Water evaporation (ThermaKin's step, with its heat sign
flipped) and the first decomposition step absorb heat; the third decomposition step
releases it:

```julia
Reaction(:water_evaporation, 1 => 2; A = 15532.2434, E = 43528.868,
         h = 2.78e6, n = 1.0),                     # evaporation: endothermic
Reaction(:ptw_step1, 3 => (4, 8); A = 19175814.8751, E = 106116.6114,
         h = 6.82e3, n = 1.0, yields = (0.73075, 0.26925)),    # endothermic
Reaction(:ptw_step3, 5 => (6, 10); A = 179027.4062, E = 100963.197,
         h = -1.82e5, n = 1.0, yields = (0.81744, 0.18256)),   # exothermic
```

These reactions use Arrhenius rates without explicit temperature cutoffs.
`Reaction` also supports smooth `tanh` gates through `T_min`, `T_max` and
`gate_width` (Technical Reference §6).

### Solve and outputs

The solve call is the same as Douglas fir's (ALE + `SURFACE_ABSORPTION`,
`abstol = 1e-9`, `reltol = 1e-7`, `min_thickness = 0.5e-3`, the default
integrator). The script writes two CSVs — a per-time summary
(`ptw_results_50kWm2.csv`) and a spatial dump (`ptw_spatial_50kWm2.csv`) sampling
`solution.T` and `solution.ξ` at selected times and cell positions — which is the
pattern to copy when exporting profiles for external plotting.

---

## 14.5 Gas transport example (`08_gas_transport.jl`)

The example solves a charring slab with `LumpedTransfer` and `DustyGas`, using
independent wall-transfer data for the two constitutive closures. Both use the
same matrix permeability, skeletal pore volume, atmospheric air initialization,
complete reservoir and optional species film. It prints pressure, product
escape and species ledger defects using saved diagnostics.

```sh
PYROLYSIS_SMOKE=1 julia --project=examples examples/08_gas_transport.jl
```

The full example uses a moving mesh. The reported Darcy velocity is distinct
from total species flow, which includes wall/molecular transport.

---

## 14.6 Inverse analysis: parameter estimation (`inverse_analysis/inverse_white_pine.jl`)

### What it models

Recovery of unknown material parameters (component thermal conductivities of a
white-pine model) by fitting simulated back-surface temperature traces to
experimental CAPA cone data at multiple heat-flux levels. This is the practical
calibration workflow: wrap the forward solve in a loss function, minimize it over
the parameters, and quantify the uncertainty of the fit. The white-pine model
lives in three included files: `wp_properties.jl` (properties, kinetics and
constants), `wp_forward.jl` (the forward model) and `wp_objective.jl` (data
loading and the loss).

### The pattern

The driver is built from three pieces (the heavy lifting is in
`wp_objective.jl`, included at the top):

1. **`build_and_solve(θ, scenario; stage)`** (in `wp_forward.jl`) — builds a
   problem from a parameter vector `θ` and a scenario (flux level, BCs,
   thickness, cross section), then `solve`s it. This is the only place the
   package API appears; the rest is optimization plumbing. The mesh is
   `uniform_mesh(L, n_cells; cross_section = A_0)` with the sample's
   pre-test area, and the solve keywords are

   ```julia
   (abstol = 1e-7, reltol = 1e-7,
    dtmin = 1e-8, dtmax = 2.0, maxiters = 200_000,   # fail fast instead of grinding
    progress = verbose,
    use_ale = true, radiation_model = SURFACE_ABSORPTION, min_thickness = 0.5e-3)
   ```

   It returns a `PyrolysisSolution` (or `nothing` when the solve throws), from
   which the fit reads `sol.extras.back_temperature` (and `sol.surface_T` for
   the FSRI front-surface panels). A residual is formed only from a solve with
   `retcode == :Success`; a failed scenario adds a fixed penalty to the loss.

2. **A loss function** that, for each scenario `k`, interpolates the simulated
   back temperature onto the experimental time grid and accumulates a
   `σ`-weighted mean-square residual with the scenario weight `w[k]` (`1/N` for
   `N` scenarios by default), plus an optional conductivity prior:

   ```julia
   T_sim = interpolate_at(t_exp[mask], sol.t, sol.extras.back_temperature)
   r     = T_sim .- T_back_exp[mask]
   data_contrib += w[k] * mean((r ./ σ) .^ 2)
   ```

   The scenarios of one loss evaluation are solved concurrently, one
   `Threads.@spawn` task each, when Julia runs with more than one thread.

3. **A box-constrained optimizer.** The example uses `Optim.jl`'s
   `Fminbox(NelderMead())` (derivative-free, robust to the small loss-surface
   kinks that come from solver tolerances and interpolation), with multi-start
   initialization seeded by a Sobol sequence and an optional Stage-1 grid scan:

   ```julia
   using Optim
   res = optimize(loss_fn, lower, upper, θ0, Fminbox(NelderMead()),
                  Optim.Options(iterations = max_iter))
   θ_hat = Optim.minimizer(res)
   ```

### Uncertainty quantification

After the fit, parameter covariance is estimated either from the finite-
difference Hessian of the loss (default) or by residual bootstrap
(`--bootstrap=N`). The Hessian path uses `FiniteDiff.finite_difference_hessian`
and the weighted-NLS covariance `Σ_θ = (2·L(θ̂)/(N−p))·H⁻¹`, with `N` the number
of data points and `p` the number of parameters. Standard errors are
`sqrt.(diag(Σ))`.

### How to run it

```bash
julia -t auto --project=examples examples/inverse_analysis/inverse_white_pine.jl
julia -t auto --project=examples examples/inverse_analysis/inverse_white_pine.jl --stage=3
julia -t auto --project=examples examples/inverse_analysis/inverse_white_pine.jl --prior-weight=0
julia -t auto --project=examples examples/inverse_analysis/inverse_white_pine.jl --bootstrap=200
```

Each invocation writes a timestamped results directory
(`examples/inverse_analysis/results/run_<timestamp>_s<stage>_pw<weight>/`) with
the per-evaluation trace, the best parameters (`best.json` with standard errors
and the correlation matrix), and fit-vs-experiment plots. Its smoke run
(`PYROLYSIS_SMOKE=1`) makes one objective evaluation at the initial `θ` over
20 s and exits. Beside it, `validate_thickness.jl` runs the calibrated model
with its lateral shrinkage law (a variable cross section) at 30, 50 and
70 kW/m² and compares the final thickness, area and mass ratios with the CAPA
measurements, reading the area from `sol.extras.cross_section_area_history`;
`plot_diagnostics.jl` and `plot_stage2_theta.jl` forward-solve the scenarios at a
given conductivity vector and plot them against the experiments.

### Gradient-based alternative

This example uses a derivative-free optimizer on top of bare `solve` calls. A
gradient-based optimizer can use a central-difference gradient of the same loss,
at `2p` solves per gradient for `p` parameters (Chapter 13, §13.7; §13.4 for the
step):

```julia
using FiniteDiff, Optim

g!(G, θ) = FiniteDiff.finite_difference_gradient!(G, loss_fn, θ, Val(:central);
                                                  relstep = 1e-4)
res = optimize(loss_fn, g!, lower, upper, θ0, Fminbox(LBFGS()))
```

> Caveat: non-smooth lateral-shrinkage laws, deactivation events sampled at the
> data's times, and the solve's own error at small steps make the loss rough
> on the scale of a finite-difference step, which can confuse gradient-based
> methods; the derivative-free NelderMead route is robust to them. See §13.4,
> §13.9 and Technical Reference §17.

---

## 14.7 The `parameter_sweep` helper

For sweeps that do not need a fully bespoke driver, the package provides
`parameter_sweep(problem, grid; modify, extract)`. The `modify` closure builds a
fresh problem from each grid point (it must not mutate the base), and `extract`
reduces each solution to a small summary so workers ship little data back:

```julia
using Distributed
addprocs(4)
@everywhere using Pyrolysis

grid = [(A = a, E = e) for a in (1e12, 1e13), e in (1.5e5, 2.0e5)]

@everywhere function modify(prob, p)
    m = prob.material
    new_rxn = Reaction(:decomp, 1 => 2; A = p.A, E = p.E, h = 200e3)
    new_mat = Material(; name = m.name, components = m.components,
                       reactions = (new_rxn,), phase_changes = m.phase_changes,
                       mixing = m.mixing,
                       gas_viscosity = m.gas_viscosity, gas_transport = m.gas_transport)
    return PyrolysisProblem(mesh = prob.mesh, material = new_mat, bc_set = prob.bc_set,
                            T_initial = prob.T_initial, ξ_initial = prob.ξ_initial,
                            tspan = prob.tspan, output_times = prob.output_times)
end

@everywhere extract(sol) = (peak_T = maximum(sol.surface_T),
                            final_mass = sol.extras.total_mass[end])

results = parameter_sweep(problem, grid; modify, extract)
```

Here `problem` is a base problem whose material has a component 1 that
decomposes into a component 2. The sweep runs in parallel via
`Distributed.pmap` when `nworkers() > 1`, otherwise sequentially; the workers
need `modify` and `extract` (`@everywhere`). Every keyword besides `modify`,
`extract` and `parallel` goes to `solve`, the same at every point. See
Chapter 12 for the full contract.

---

## 14.8 Common patterns across the examples

Reading the examples together, a few idioms recur and are worth internalizing:

- **Build, do not mutate.** For sweeps and parallel work, wrap material/problem
  construction in a function that takes the varied parameters and returns a fresh
  `PyrolysisProblem`. Each `solve` sets up its own definition, workspace and
  Jacobian cache from the problem, so nothing of a solve is shared between
  concurrent solves, whether on `Distributed` workers or on threads; solves on
  threads share the process's BLAS thread count, which a factorization of a
  mesh of two or three dimensions holds at one thread while it runs (§8.4).
- **Temperature-dependent properties are closures.** `CallableProperty(T -> ...)`
  for `c_p(T)`, `k(T)`; `StateDependentProperty((T, ξ) -> ...)` for properties or
  reaction heats that depend on local composition (e.g. a conversion-dependent heat). A bare
  number becomes a `ConstantProperty`.
- **Combine BCs with `+`.** `RadiativeFluxBC(...) + RadiativeBC(...) + ConvectiveBC(...)`
  forms a `CombinedThermalBC`. Assign one complete mass closure to each tag.
- **Declare the model and geometry choices.** `Material` selects
  `LumpedTransfer` or `DustyGas`, each with independent Darcy permeability. The moving mesh, the radiation model and deactivation
  are explicit `solve` keywords (`use_ale`, `radiation_model`, `deactivation`).
  A variable cross section turns on when the `Material` is given a
  `lateral_shrinkage_law` (a function `χ̄ -> A/A_0` of the column's conversion,
  e.g. `chi -> 1 - 0.2chi`), which needs `use_ale = true`. See Chapter 7 and
  Technical Reference §10.
- **Pore air and complete reservoirs.** In `07_douglas_fir_cone.jl`,
  `08_pressure_treated_wood_cone.jl` and `08_gas_transport.jl` the solids
  declare skeletal densities (`ρ_intrinsic`) and an inert gas component starts
  at a 1 atm partial pressure (`background_gas_concentration`), so the pore
  space is not a vacuum against the atmospheric pressure boundary (Technical
  Reference §9).
- **Read the right MLR.** `solution.extras.surface_mass_flux` is the physical
  surface efflux; `solution.extras.gas_generation_rate` is the gas the
  reactions produce; `solution.mass_loss_rate` is the outflow per current area
  and `solution.extras.MLR_gauge` the outflow per initial area, as a cone
  calorimeter reports it (they differ under a variable cross section). The
  efflux and the production coincide only at quasi-steady state.
- **Use the boundary-flux extras for energy accounting.** `surface_heat_flux_*` and
  `surface_emissivity`/`surface_conductivity` in `extras` give the surface energy
  balance without re-deriving it; under `RADIATIVE_TRANSFER` add
  `extras.radiation_absorbed − radiation_emitted − radiation_back`, the radiation the
  cells take in, which the face fluxes exclude.

### Caveats to keep in mind

- **Radiation models.** The radiation models are `SURFACE_ABSORPTION` and
  `RADIATIVE_TRANSFER`. The shipped examples use `SURFACE_ABSORPTION` (flux via the BC,
  applied in the surface balance). `06_cone_calorimeter.jl` runs under
  `RADIATIVE_TRANSFER` once its `RadiativeFluxBC` drops `absorptivity` and its
  `RadiativeBC` members drop `ε` (§2.6.2).
- **Boundary energy.** Incoming gas carries reservoir enthalpy and outgoing
  gas carries surface enthalpy. The coupled LTE film converts heat to the
  reservoir control surface; adiabatic and prescribed-heat boundaries use the
  incoming enthalpy directly. `get_boundary_exchange` reports the assembled
  species flux, carried enthalpy, heat and total energy (§5.4).
- **Experimental validation.** The cone examples need validation of their
  material parameters against experimental data. Numerical convergence and
  conservation alone do not establish that calibration (§14.1).

For deeper troubleshooting (rejected steps, ledger imbalance, crossed mesh
nodes, radiation surprises), see the Troubleshooting and Performance chapter
(Chapter 15); for the full keyword reference, see the Running the Solver and
API Reference chapters (Chapters 8 and 16).

---

# 15. Troubleshooting and Performance

This chapter is a field guide for when a Pyrolysis.jl simulation fails, runs
slowly, or produces results you do not trust. It is organised by symptom: each
section names a class of failure, explains where in the solver it arises, and
gives the `solve` keywords, the solution fields or the model changes that
address it. Most failures can be localised before any input is changed, from
four things every solve leaves behind: the return code, the outcome, the solver
statistics and the warnings `solve` prints. For the keywords themselves see
Chapter 8 and the reference tables of Chapter 16; for the numerics behind them,
the Technical Reference chapters named in each section.

Coordinate and sign conventions follow the unified nomenclature: `z = 0` is the
back face (tag `:bottom` by default), `z = L` is the exposed surface (tag `:top`
by default); positive flux is transport in `+z`; boundary heat and mass fluxes are positive
into the domain; heat of reaction `h > 0` is endothermic with
`Q_rxn = −Σ h_r r_r`.

---

## 15.1 First steps: the return code, the outcome and the statistics

Once integration has started, `solve` always returns a `PyrolysisSolution`; a
solve that fails returns the solution up to the last state the integrator
accepted. Read how it ended before changing anything.

### 15.1.1 The return code and the outcome

Two fields say how a solve ended: `retcode`, the integrator's return code as a
`Symbol`, and `outcome`, which an event sets when it ends the solve (the
deactivation, the thickness stop, a cell of a moving mesh about to fold, the end
of the transport domain, the gas transport's two-point flux past a limit), and the
domain test when the integrator stopped while it was rejecting a gas-bearing
cell or, on a moving mesh of two or three dimensions, a cell that is not valid
(on a meridian section also a node at negative radius).

```julia
sol = solve(problem; use_ale = true, deactivation = true)

sol.retcode        # :Success, :Terminated, :Failure, :DtLessThanMin, :MaxIters, …
sol.outcome        # :none, :burned_out, :min_thickness, :interior, :invalid_cell, :matrix_exhausted, :misaligned, …
succeeded(sol)     # :Success, or :Terminated by a complete burnout or the thickness stop
completed(sol)     # :Success only: the solve reached tspan[2]
```

| `retcode` | Meaning | Typical cause | See |
|---|---|---|---|
| `:Success` | reached `tspan[2]` | — | — |
| `:Terminated` | an event ended the solve | the last live cell deactivated (outcome `:burned_out`); a moving mesh thinner than `min_thickness` (`:min_thickness`); on a moving mesh of two or three dimensions, a live cell about to fold (`:invalid_cell`); a cell below the deactivation threshold beneath live cells it cannot leave through (`:interior`); a cell at the end of its transport domain (`:matrix_exhausted`, `:unsupported_endpoint_occupancy`); on a mesh of two or three dimensions, the gas transport's two-point flux past a limit at an accepted state (`:misaligned`); a `terminate!` in a callback of yours (outcome `:none`) | §15.4, §10.7, §15.8.1, below |
| `:Failure` | the solve's own checks ended it | more than 50 consecutive proposals rejected on a constraint residual; an inadmissible state, or no consistent node velocities, after a deactivation event; an inadmissible state accepted by a fixed-step solve | §15.3, §15.4.4 |
| `:DtLessThanMin` | the step fell below `dtmin` (default `1e-12` s) | every proposal rejected: a cell driven to absolute zero, a trajectory leaving the physical domain, a folded cell of a moving mesh of more dimensions or a node of a moving meridian section at negative radius (`:invalid_cell`), a boundary's surface solve that fails in every proposal (`statistics.transport_rejections`) | §15.3.2, §15.8.1, §15.10 |
| `:MaxIters` | the step count reached `maxiters` (default `1_000_000`) | a step size that collapsed long before the end | §15.3 |
| `:Unstable`, `:DtNaN` | a non-finite state or step | a property law, rate or boundary function of yours returning `NaN` or `Inf` | §15.6.3 |

| `outcome` | Set when | `succeeded(sol)` |
|---|---|---|
| `:none` | neither an event of the solve's own nor a rejection named in this table ended it (it reached the end, failed, or a callback of yours ended it) | `true` only with `:Success` |
| `:burned_out` | the last live cell deactivated | `true` |
| `:min_thickness` | on a moving mesh, the thickness fell below `min_thickness`: on a line the distance from the back node to the outermost live node; on a mesh of two or three dimensions that declares its columns the length of the shortest line of nodes along them (the warning names the line by its end nodes and their tags), and on one that declares none the smallest extent of a live cell (the warning names the cell) | `true` |
| `:interior` | a cell below its threshold lies beneath live cells it cannot leave through, a cavity | `false` |
| `:matrix_exhausted`, `:unsupported_endpoint_occupancy` | a cell reached the end of its transport domain (§7.5.2, §10.7) | `false` |
| `:misaligned` | with gas transport on a mesh of two or three dimensions, an accepted state past a limit of the two-point flux (§9.3), the solve ending at the first such step with a warning naming the face: on a fixed mesh a K-orthogonality defect above 1°; on a moving mesh of two dimensions a dropped conductance above 0.3, or rows that alternate from one column to the next by a slope above 0.2 | `false` |
| `:pore_closure`, `:negative_gas_pressure`, `:negative_surface_pressure` | the integrator stopped while the domain test was rejecting a gas-bearing cell (§8.3) | `false` |
| `:invalid_cell`, `retcode` `:Terminated` | on a moving mesh of two or three dimensions, a live cell is about to fold: the Jacobian determinant of its map at a corner has fallen to 0.05 of its mean over the corners (§6.8.4, §15.8.1); the state there is valid, and the warning names the cell | `false` |
| `:invalid_cell`, the integrator's own `retcode` (as a rule `:DtLessThanMin`) | on a moving mesh of two or three dimensions, the integrator stopped while the domain test was rejecting a cell whose map has a non-positive Jacobian determinant at a corner, or on a meridian section a node whose radius lies below minus its position tolerance (§8.3, §15.8.1) | `false` |

`succeeded(sol)` is the test to use for a burnout run, which normally ends with
`:Terminated`; `completed(sol)` is the strict test that the solve reached the
end of its time span.

**A solve that ends `:misaligned`.** On a fixed mesh of two or three dimensions the
two-point gas flux between two cell centres is the flux through their face only where
the transport coefficients carry gas along the line between them (§9.3). `setup` holds
the defect to 1° at the start; where it depends on the state, because the coefficients
along axes of different transport laws change in different ratios and the frame turns
those axes off the face normals, the solve watches it at every accepted step and ends
at the first one past 1°, the state there saved:

```text
solve(): the solve ends at t = …, where the gas transport's flux direction lies …° off the line of the two-point flux at the face … (:misaligned; at most 1° is accepted)
```

`sol.gas.orthogonality` shows how the defect grew up to there. The remedy is the one
for `setup`'s refusal (§15.2.3): a frame whose axes of different transport laws lie
along the face normals (a grain along a coordinate direction of a `box_mesh`,
`grain_along`, or rings about an annulus's centre, `rings_about`), or a mesh whose faces
follow the frame.

On a moving mesh of two dimensions the rows tilt as the body shrinks, and either of two stops
ends the solve, the state there saved (§6.8.4). The first reads the share of a face's gas
conductance along the grain that the two-point flux leaves out, the second how far the rows
zigzag from one column to the next:

```text
solve(): the solve ends at t = …, where the two-point flux leaves out … of the gas conductance along the grain at the face … (its row tilted by …°): :misaligned
solve(): the solve ends at t = …, where the mesh's rows alternate from one column to the next by a slope of … at the face … (at most 0.2 is accepted): :misaligned
```

The first is given where a state passes both limits, 0.3 and 0.2. `gas.dropped_conductance`,
`extras.row_tilt` and `extras.row_alternation` show how the rows came to it.

- *The dropped conductance* passes 0.3 at a tilt of 17° where the material passes gas alike in
  every direction. Along a grain that passes gas more easily than the directions across it the
  flux leaves out less, by the ratio of the two: where the material has one, give its
  permeability and its gas transfer coefficient per axis (`PerAxis`) with the problem's
  `orientation`, the grain along the rows or the columns.
- *The alternation* passes 0.2 where neighbouring columns shrink by unequal amounts. A finer
  mesh does not reliably lower it. On slabs of wood 2 cm wide and 1 cm thick that lose 40 % of
  their volume, solved without gas transport, its largest value over the saved states was
  1.0, 0.75 and 0.37 on 20 × 10, 40 × 20 and 80 × 40 cells under even heating between
  convective sides, but 0.94 and 1.3 on 21 × 10 and 41 × 20; with half of the top heated it
  was 2.0, 1.8 and 2.1 on the first three meshes.

On a fixed mesh (`use_ale = false`) the rows do not tilt and neither stop applies, and the body
keeps its shape.

### 15.1.2 The solver statistics

`sol.statistics` is a `SolverStatistics`; `sol.solve_time` is the wall time of
the solve [s].

| Field | Counts | A large value points at |
|---|---|---|
| `accepted`, `rejected` | accepted and rejected steps | a stiff transient, or proposals the domain test rejects |
| `rhs_evaluations`, `jacobians`, `linear_solves` | residual evaluations, colored Jacobian evaluations, linear solves | the cost of the solve |
| `nonlinear_failures` | nonlinear-solver failures; always zero under the default Rosenbrock policy, which has no nonlinear iteration | a front the Newton of `fbdf_policy` or `kencarp4_policy` cannot converge on (§15.5) |
| `domain_rejections` | proposals the domain test rejected | §15.3.1 |
| `transport_rejections` | evaluations of the residual and of its Jacobian in which a face's transport solve failed | §15.10 |
| `largest_constraint_residual` | the largest scaled residual of the algebraic rows over the accepted states; one or below passes; zero without algebraic rows or with a fixed step | §15.3.3 |
| `invocations` | deactivation callback invocations that deactivated cells | §15.4.1 |
| `linear_products` | products with the integrator's matrix `W` under the split linear solve (`SplitUMFPACK`), each iteration's and the one that checks its solution; zero under any other | at most 11 for each of `linear_solves`: a mean near that is an iteration that converges slowly (§11.4) |
| `whole_factorizations` | matrices `W` the split linear solve factored whole, where its iteration did not serve; zero under any other | a split that does not serve the problem, each such matrix costing the factorization the split avoids (§11.4) |

`show(sol)` in the REPL prints the return code, the outcome, the saved times
and their range, the live cells, the invocations, the accepted steps and the
solve time.

### 15.1.3 The warnings `solve` prints

| Warning (abridged) | Meaning | See |
|---|---|---|
| `solve(): stopped at t = …: the last proposed state, at t = …, takes cell i to or below absolute zero` | the solve stopped while rejecting proposals that cool a cell to 0 K | §15.3.2 |
| `solve(): stopped at t = …: the domain test rejected the proposals after the last accepted state, …: …` | the solve stopped while the domain test was rejecting a gas-bearing cell or a cell that is not valid; the warning ends with the outcome and the reason of the last rejection | §8.3, §15.1.1 |
| `solve(): stopped at t = …: a proposal after the last accepted state, at t = …, raised …` | a face's transport solve failed in the proposals the solve stopped on | §15.10 |
| `solve(): a constraint residual stayed above its tolerance for N consecutive steps at t = … (scaled residual r)` | the domain test gave up; the solve ends with `:Failure` | §15.3.3 |
| `solve(): the fixed step accepted at t = … is inadmissible …` | a fixed-step solve left the physical domain; `:Failure` | §15.3.4 |
| `solve(): cell i is below its threshold beneath live cells it cannot leave through at t = …; the solve ends with outcome :interior` | a cavity: on a fixed mesh an emptied cell roofed by one that holds its material, on a moving mesh a run of porous cells whose gap is wide | §15.4.2 |
| `solve(): the state after deactivating cell(s) at t = … is inadmissible` | an event left the receiver outside its tolerances; `:Failure` | §15.4.4 |
| `solve(): no consistent node velocities after deactivating cell(s) at t = …` | the mesh closure has no solution after an event; `:Failure` | §15.4.4 |
| `solve(): the solve ends at t = …, where cell i leaves its transport domain (matrix_exhausted): matrix occupancy … and skeletal occupancy …, against blend[2] = …`, or `(unsupported_endpoint_occupancy)`, `… and the endpoint's max_skeletal_occupancy = …` | a cell reached the end of its transport domain; `:Terminated` | §7.5.2, §10.7 |
| `integrate(): the outputs at t = … are unknown: the residual there raised …` | a face's transport solve failed when an output was evaluated: that entry of every series is `NaN`, a count's `-1` | §15.10 |
| `integrate(): the conservation ledger is unknown from t = … on: the residual inside the step to t = … raised …` | the same inside a step a `ConservationRecorder` integrates | §9.8 |
| `solve(): the solve ends at t = …, where cell i is about to fold: the Jacobian of its map at a corner is … of its mean over the corners (:invalid_cell)` | on a moving mesh of two or three dimensions a live cell's corner fraction fell to 0.05; `:Terminated`, outcome `:invalid_cell` | §6.8.4, §15.8.1 |
| `solve(): the solve ends at t = …, where the line of nodes from node a (:tag) to node b (:tag) is … m long, at min_thickness = … m (:min_thickness)`; without columns, `… where cell i is … m across, …` | on a moving mesh of two or three dimensions the shortest line of nodes along the columns, or the thinnest live cell of a mesh that declares none, reached `min_thickness`; `:Terminated`, outcome `:min_thickness` | §8.7 |
| `solve(): the solve ends at t = …, where the gas transport's flux direction lies …° off the line of the two-point flux at the face … (:misaligned; at most 1° is accepted)` | on a fixed mesh of two or three dimensions the K-orthogonality defect of the gas transport passed 1° at an accepted state; `:Terminated`, outcome `:misaligned` | §15.1.1 |
| `solve(): the solve ends at t = …, where the two-point flux leaves out … of the gas conductance along the grain at the face … (its row tilted by …°): :misaligned` | on a moving mesh of two dimensions the dropped conductance passed 0.3 at an accepted state; `:Terminated`, outcome `:misaligned` | §6.8.4, §15.1.1 |
| `solve(): the solve ends at t = …, where the mesh's rows alternate from one column to the next by a slope of … at the face … (at most 0.2 is accepted): :misaligned` | on a moving mesh of two dimensions with gas transport the rows' alternation passed 0.2 at an accepted state, the dropped conductance being within its limit; `:Terminated`, outcome `:misaligned` | §6.8.4, §15.1.1 |
| `setup(): the gas transport is K-orthogonal to within …° (face …; mean …° over … faces)` (an `@info`) | the defect at the start lies above `1e-8` rad and within 1° | §9.3 |
| `setup(): the reservoir of the :tag mass condition does not name :vapour, the vapour of phase change :name, so the face is a perfectly dry sink for it …` | a wet material's `AmbientGasBC` or `ConvectivePressureBC` whose reservoir leaves the vapour out | give its mole fraction, `RH * WATER_SATURATION(T∞) / P`, or zero for a dry ambient (§5.3.2) |
| `setup(): the pore vapour :vapour starts off equilibrium with the liquid of phase change :name, farthest in cell i: … It relaxes in about 1/K = … s` | the initial vapour of some cell lies more than 1 % from equilibrium with its water | start it with `equilibrium_vapour_concentration` (§4.14.3), or accept the relaxation |

The surface energy balance prints nothing when its Newton iteration does not
converge (§15.6.2).

### 15.1.4 Inspecting the last state

The state a solve ends on is always saved, whether or not `saveat` names its
time, and a solve that fails ends on the last state the integrator accepted.
`sol.t[end]` is therefore where the solve stopped, and the fields there show
why:

```julia
k = length(sol.t)                 # the last saved state
sol.t[k]                             # where the solve stopped [s]
get_profile(sol, :T, k)              # cell temperatures [K], NaN in a dead cell
get_profile(sol, :m, k)              # component masses, NC × n_cells [kg]
sol.cell_centers[:, k]      # cell centres [m], NaN in a dead cell
sol.extras.live_cells[k]             # cells still live
```

The conservation audit separates a modelling problem from a numerical one.
With a `ConservationRecorder` as the `callback`, `conservation_audit(sol, rec)`
closes mass and energy over the accepted steps against the live inventories
and the deactivation events; a relative defect far above the tolerance points
at the integration, not at the model (Chapter 9; Technical Reference §16).

```julia
rec = ConservationRecorder()
sol = solve(problem; use_ale = true, deactivation = true, callback = rec)
audit = conservation_audit(sol, rec)
audit.mass.relative, audit.energy.relative
```

---

## 15.2 Errors before integration starts

Errors that stop `solve` before its first step are thrown as exceptions whose
message names the remedy.

### 15.2.1 Keywords

`solve` accepts exactly the keywords of its reference table (§16.7); any other is an
ordinary Julia `MethodError`:

```julia
solve(problem; tstops = [10.0])   # MethodError: solve has no keyword `tstops`
```

It also refuses an `energy_state` other than `:temperature` or `:enthalpy`, a
non-positive `min_thickness`, a `pressure_tolerance` that is not finite and
positive, and a `band` outside `[threshold, 1)`.

### 15.2.2 Problem validation

Validation checks mesh tags, reaction indices, the initial field count and
time span. The boundary conditions may name only the mesh's boundary tags.
Reservoir fractions must name gases in the material and sum to one;
non-vacuum reservoirs need incoming temperature and composition, at every face
of a condition with `AtFace` parameters. Every gas-bearing state needs
physical pore volume in each cell that holds gas, including sealed gas.
Setup then checks its uncertainty margin, the matrix support path and any
endpoint domain. See §7.9 and §7.5 for the governing conditions; the regions
and interfaces of a problem are checked when it is built (§7.1.4, §15.2.4).

---

### 15.2.3 What `setup` refuses

`solve` hands the problem to `setup`, which refuses, with an `ArgumentError`,
a combination it does not implement:

| Message (abridged) | Cause | Remedy |
|---|---|---|
| `material … has a lateral_shrinkage_law, which needs a moving mesh: solve with use_ale = true` | a variable cross section on a fixed mesh | `use_ale = true` |
| `a lateral shrinkage law needs planar coordinates`; `in-depth radiation needs planar coordinates` | a `Cylindrical()` or `Spherical()` line with a lateral law or `RADIATIVE_TRANSFER` | a planar line; no lateral law, or `SURFACE_ABSORPTION` |
| `a lateral shrinkage law moves a mesh of quadrilaterals, not of hexahedra`; `a lateral shrinkage law takes no prescribed mesh velocity` | a material with a lateral law and `use_ale = true` on a mesh of hexahedra, or on a mesh of quadrilaterals under a `PrescribedCorrection` | a mesh of quadrilaterals that declares its columns, moved by the column closure (§7.6.2) |
| `a lateral shrinkage law needs the column closure (closure = :column): under :potential the lateral velocities are the norm's, not the law's` | a lateral law on a mesh of quadrilaterals under the potential closure, named or the default of a mesh that declares no columns | a mesh that declares its columns along a coordinate axis (§6.8.1), with `closure = :column` or no closure named |
| `a lateral shrinkage law needs columns along a coordinate axis; the mesh declares none`, or `… declares them node by node` | a lateral law with `closure = :column` on a mesh that declares no columns, or on one whose columns are directions given node by node: a box a `transform` shears, the rays of a `sector_mesh`, `cell_mesh` with a vector of directions | columns along a coordinate axis: `box_mesh` without a `transform` that turns its lines off the axes, `cell_mesh(...; columns = k)` |
| `a lateral shrinkage law on a meridian section needs its columns along the axis: along the radius the lateral direction is the axis of revolution` | a lateral law on a meridian section whose columns run along the radius (`columns = 1`) | columns along the axis of revolution, `box_mesh`'s default |
| `a lateral shrinkage law needs every wall and symmetry plane normal to a coordinate axis; :x is not` | a lateral law with a slip wall or a symmetry tag whose shared normal is no coordinate axis | walls and symmetry planes normal to the coordinate axes |
| `a lateral shrinkage law needs every wall and symmetry plane across axis 1 to lie in one plane of it; the nodes of :x do not` | a lateral law with a tag held along the lateral axis (numbered in the message) whose nodes do not share one coordinate of that axis: a side that runs along it, as in `slip = (:top => 1,)` on a slab, or one tag on both lateral sides | no hold along the lateral axis on a side that runs along it, whose nodes move with the law; a tag of its own for each lateral side |
| `a lateral shrinkage law shrinks the section towards one plane across axis 1; :left and :right hold it at two` | a lateral law on a planar section between two slip walls or symmetry planes across the lateral axis at different coordinates, between which the section cannot shrink | a wall or a symmetry plane on one side alone, towards which the section shrinks, or on neither, and it shrinks towards its middle (§7.6.2) |
| `a lateral shrinkage law shrinks a meridian section towards its axis of revolution; :right holds it at the radius …` | a lateral law on a meridian section with a slip wall or a symmetry plane across the radius anywhere but on the axis, the inner side of a hollow cylinder among them | no wall or symmetry plane across the radius: both radii follow the law |
| `radiative transfer needs a RadiativeBC or a RadiativeFluxBC on an end of the line (:bottom or :top)` | `RADIATIVE_TRANSFER` with no radiative member on either end | add a `RadiativeBC(T_inf = …)` or the heater's `RadiativeFluxBC` to the heated end |
| `radiative transfer takes beams through one end of the line; the conditions on :bottom and :top both carry them` | a collimated or cone `RadiativeFluxBC` on both ends | `distribution = Diffuse()` on one of them |
| `with deactivation the radiation must enter the line at its last face, where cells leave it; it enters at :…, the face at the first node` | deactivation on a column whose entry is its first face | build the line with the heated end at its last node (`line_mesh`'s `bottom` and `top` keywords keep the tags you use), or turn deactivation off |
| `under radiative transfer a face's emissivity is that of its cell: give the RadiativeBC on :… no ε` | a `RadiativeBC(ε = …)` under `RADIATIVE_TRANSFER` | drop `ε`: the face transmits the cell's `ε_eff` both ways |
| `diffuse radiation enters at the emissivity of the cell: give the diffuse RadiativeFluxBC on :… no absorptivity`; `… component :… sets its own absorptivity` | a diffuse `RadiativeFluxBC` with an `absorptivity`, or on a material where a component sets one, under `RADIATIVE_TRANSFER` | drop the `absorptivity`, or send the heater in as beams (`distribution = Collimated()` or `Cone(θ₁, θ₂)`) |
| `the lateral shrinkage law must be positive and finite on [-0.001, 1.001]; law(…) = …`; `the lateral shrinkage law must equal one at zero conversion; law(0) = …` | a law that vanishes or is not one at `χ̄ = 0` | a law such as `χ̄ -> 1 - 0.3χ̄` |
| `a lateral shrinkage law needs dry solid mass: the column's conversion is the dry gas produced over the initial dry solid mass, which is zero` | a lateral law on a mesh whose cells start with no solid | no lateral law, or a start that holds the solid |
| `use_ale = true needs a mesh whose nodes are not all pinned` | `use_ale = true` on a mesh built with `fixed = true` | build the mesh without `fixed`, or `use_ale = false` |
| `component :x of material m has a bulk density that is a law of temperature, which a moving mesh cannot use: … Give ρ as a number, or solve on a fixed mesh` | `use_ale = true` with a solid or a liquid whose `ρ` is not a constant | a constant `ρ`, or a fixed mesh |
| `a correction moves the mesh relative to the solid, which needs use_ale = true` | a `correction` other than `NoCorrection()` on a fixed mesh | `use_ale = true` |
| `reaction :r has an order other than one, whose cells must keep their material, … give no correction` | a `correction` with a reaction of order other than one | give no correction (§4.16) |
| `reaction :r has an order other than one in a solve whose sources add mass: its lineage has no initial inventory`; `` reaction :r: cell … holds :x and the ancestors it is formed from, so its reference is ambiguous: give `basis` ``; `reaction :r has basis = …: a basis below 1e-6 is refused`; `reaction :r: the lineage fraction … of cell … is below 1e-12, too small to be a normalisation` | a reaction of order other than one whose reference the initial fields do not give (§4.5): a mass source, a start that holds both the reactant and what forms it, a `basis` or a lineage too small | `basis` where a cell holds both, a `basis` of `1e-6` or more; no mass source beside such a reaction |
| `a prescribed mesh velocity needs use_ale = true`, and its siblings | `PrescribedCorrection` on a fixed mesh, on a reacting material or one with phase changes, or with `deactivation` | `PrescribedCorrection` is a verification hook (§16.7) |
| `the cells beside node(s) … start with different condensed components: give the layer interfaces as lagrangian nodes …` | an explicit `lagrangian` list that omits a layer interface under the equidistribution correction | leave `lagrangian` at its default, which lists the interfaces, or add them |
| `lagrangian node ids must lie in 1:…` | a `lagrangian` list with an id that is no node of the mesh | ids from 1 to the number of nodes |
| `the boundary conditions name :x, which the mesh does not have as boundary tags (mesh tags: …)` | a thermal or mass condition, or a symmetry tag, keyed by a tag the mesh lacks | key the conditions by the mesh's tags |
| `the mesh tags interior faces :x, which is no interface of the problem: a problem rebuilt from the fields of another passes regions = problem.regions and interfaces = problem.interfaces` | a problem built on another's tagged mesh without its interfaces | pass `regions` and `interfaces` (§7.1.4) |
| `the interface :x has a finite contact conductance or a seal, which deactivation does not support`; `the regions hold different components, which deactivation does not support` | an interface of finite contact conductance or a seal, or regions holding different components, with `deactivation = true` | turn deactivation off, or give the regions `:all` components and perfect, open contact |
| `… which a prescribed mesh velocity would move over the solid` | the same interfaces or regions under a `PrescribedCorrection` | another correction |
| `under a correction the nodes of the interfaces with a finite contact conductance or a seal, and between regions that hold different components, move with the solid: lagrangian lacks […]` | an explicit `lagrangian` list without those nodes under a correction | leave `lagrangian` at its default or add the nodes |
| `an interface with a finite contact conductance or a seal is supported on a line only` | such an interface on a mesh of more dimensions | a line |
| `in-depth radiation is a line's: the mesh has 2 dimensions`, and the same of `deactivation` and `the equidistribution correction` | one of these on a mesh of two or three dimensions: `RADIATIVE_TRANSFER`, `deactivation = true`, a correction other than `PrescribedCorrection` | a line, or `SURFACE_ABSORPTION`, no deactivation, no correction but `PrescribedCorrection` |
| `gas transport under a prescribed mesh velocity is a line's: the mesh has 2 dimensions` | a `PrescribedCorrection` on a mesh of two or three dimensions with a gas-bearing material whose gas can move: a mass condition that is neither impermeable nor a zero `MassFluxBC`, or a transfer coefficient or permeability that is not zero | a fixed mesh (`use_ale = false`), or a mesh of two dimensions that the column closure moves (§6.8.4) |
| `gas transport on a moving mesh needs a line or a mesh of two dimensions: the mesh has 3 dimensions`; `gas transport on a moving mesh is supported under the column closure alone (closure = :column, on a mesh that declares its columns)` | a gas that can move, with `use_ale = true`, on a mesh of hexahedra, or on a mesh of two dimensions under the potential closure, named or the default of a mesh that declares no columns | a fixed mesh (`use_ale = false`), on which it runs (§6.8.4); or a mesh of quadrilaterals that declares its columns (§6.8.1), with `closure = :column` or no closure named |
| `the mesh is not aligned with the gas transport: at the face … of :… the flux direction K n lies …° off the line the two-point flux is taken along (at most 1° is accepted; mean …° over … faces)`, which on a moving mesh ends `…; a moving mesh carries gas from a start that meets this, its rows normal to its columns and the grain along either` | on a mesh of two or three dimensions, fixed or moving, gas transport whose coefficients, at the start, carry gas through some face more than 1° off the line its two-point flux is taken along, between the two cell centres of an interior face or the cell centre and the face centre of a boundary face under an `AmbientGasBC`, a `ConvectivePressureBC` or a `NeumannPressureBC` (§9.3): a mesh whose faces are not normal to the lines between the centres (distorted quadrilaterals of `cell_mesh`; a tapered sample, or a mesh built from the end of an earlier run, whose rows start tilted by more than 1°, even with the grain along them), or under an orientation a frame that turns axes of different transport laws off the face normals | a mesh whose faces are normal to those lines (`box_mesh`, `annulus_mesh`), and a frame whose axes lie along the faces' normals (`grain_along` on a box, `rings_about` the centre of an annulus), or a mesh whose faces follow the frame; a defect above `1e-8` rad and within 1° is reported by an `@info` |
| `the pooling film of :… is the model of an apparatus's upward sample face: on a mesh of 2 dimensions it applies on a flat tag that looks along the last coordinate direction, and the face … does not` | a `PoolingFilm` (the `blowing` of a tag's `ConvectiveBC`) on a tag of a fixed mesh of two or three dimensions with a face whose outward normal is not the last coordinate direction (a side, the bottom, a curved tag) | the pooling film on the upward tag alone; on the other tags another blowing model (`CouetteFilm`, `PropertyRatioFilm`) or none |
| `a pooling film on a moving mesh is a line's: the mesh has 2 dimensions, and the film of :x is the model of a face that keeps looking along the last coordinate direction` | a `PoolingFilm` on any tag of a mesh of two or three dimensions with `use_ale = true`, whatever moves the mesh | another blowing model or none, a fixed mesh, or a line |
| `the orientation turns by more than 50° between the two cells of the face …: a frame is shared by the two cells of a face, so two layers whose axes differ cannot meet at one` | where gas moves, under an orientation whose conductivity or transport laws differ between axes, a frame that turns those axes by more than 50° between the two cell centres of an interior face: two layers whose axes differ, or rings about a pith whose neighbouring cell centres lie more than 50° apart about it (eight cells around a pith turn 45°) | a frame that turns gradually from cell to cell, more cells about the pith or a pith off the mesh; two layers whose axes differ do not meet where gas moves |
| `active series κ channel can change support of zero-coefficient component(s) … in cell …; specify a continuous physical mixing closure or an explicit support event (along material axis 2)`, and the same of the `λ` channel | a series mixture (or `WEIGHTED` with `β < 1`) of `κ` or `λ` in which a component of zero coefficient can appear in or vanish from a cell (§15.5); under an orientation on a mesh of two or three dimensions, where the material's laws differ between its axes, it is checked along each material axis that has a part in the mesh's directions at some face, and the message names the axis, so a `PerAxis` coefficient zero along one axis is checked there | a parallel mixture of that channel, a coefficient that is not zero along that axis, or a barrier that persists |
| `cell …: matrix_exhausted along material axis 2, matrix occupancy …, skeletal occupancy …; supply applicable endpoint data or stay in the declared matrix domain`, and the same with `unsupported_endpoint_occupancy` | under an orientation on a mesh of two or three dimensions, a cell that holds gas and starts outside its transport domain along a material axis in the mesh's directions whose transport-matrix membership differs from the first axis's: a liquid that takes part in the matrix along one axis and not along another (§3.3.4) | an `endpoint` that supports the cell's occupancies (§7.5.2), or a start inside the domain along every axis |
| `cell … starts outside the declared transport domain`; `cell …: raw porosity … is outside the resolved pore domain (uncertainty …)` | a cell that holds gas and starts outside its transport domain, or with a porosity that its tolerances do not tell from zero, or that exceeds one by more than they allow (§7.5.2) | a start inside the domain, with a porosity above its uncertainty |
| `pressure_tolerance must be finite and positive` | a `pressure_tolerance` that is zero, negative or not finite | a positive pressure [Pa] (§7.5.2) |
| `` `slip` applies to meshes of two or three dimensions`` (and the same of `history` and `deformation`); `a line's mesh moves by its balance rows: give no closure` | `setup`'s `history` or `deformation` on a line; `slip`, or a `closure` other than `:balance`, on a moving line | drop them: a line moves by its balance rows |
| `` `closure` moves no node on a fixed mesh (use_ale = false): remove it``; `` `closure` moves no node under a prescribed mesh velocity, which gives every node's velocity: remove it`` (and the same of `slip`) | `closure` or `slip` where no closure moves the nodes: on a fixed mesh, or under a `PrescribedCorrection`; on a line too, its own `closure = :balance` included | drop them, or `use_ale = true` with no `PrescribedCorrection` |
| `closure must be :column or :potential, got :…` | another `closure` on a moving mesh of two or three dimensions, a line's `:balance` among them | `:column` or `:potential`, or no closure named (§8.7) |
| `` the column closure needs a mesh that declares its columns (`columns` of its generator)`` | `closure = :column` on a mesh that declares no columns: an `annulus_mesh`, a `cell_mesh` built without `columns`, a box whose `transform` bends its lines of nodes | declare them (`columns`, §6.8.1); a full ring as a `sector_mesh` between two symmetry planes; or `closure = :potential` |
| `the line of nodes from node … (:inner) to node … (:outer) has no node at rest: under the column closure one end of every line is held, by a pinned tag, a symmetry plane or the axis` | under the column closure, named or the default, a mesh neither of whose tags across the columns is held: a `sector_mesh`, which pins no node unless `pinned` names a tag, a box built with `pinned = ()` | name the tag the columns start from in `pinned` (`sector_mesh(r, θ; pinned = (:inner,))`), or declare it a symmetry plane where it is one |
| `the line of nodes from node … (:bottom) to node … (:top) has 2 nodes at rest, held by :top: under the column closure every line has one, at one of its ends` | under the column closure, a line of nodes held at both its ends, inside it or along its length: both `:bottom` and `:top` pinned or held along the columns, a side pinned or held along its columns (`slip = (:left => 2,)` on a slab) | pin one end; hold a side by `tag => :normal` or a symmetry tag, which leaves its nodes free along their columns |
| `the column at node … crosses the wall :x obliquely: under the column closure a wall holds the columns it contains in its plane, or the end of the columns normal to it at rest` | under the column closure, a slip wall or a symmetry tag whose plane neither contains the columns that reach it nor is normal to them | walls along the columns or normal to them, or `closure = :potential` |
| `the closure's rows do not determine the mesh's motion` | a body held on every side, so that its volume cannot change (every side pinned); under the column closure, a closed ring of an even number of cells whose rays are declared as its columns | leave a side free; a full ring as a `sector_mesh` between two symmetry planes |
| `` the slip wall :x holds `(1.0, 1.0)`: a slip wall holds a component `k` or `:normal`, the normal every face of the tag shares, and no vector written out``; `` the slip wall :x holds `:tangent`: a slip wall holds a component `k` or `:normal` `` | a `slip` pair whose second member is a vector, or a symbol other than `:normal` | `:x => k`, or `:x => :normal` for a plane wall at any angle (§8.7) |
| `` the slip wall :x is not a plane: `:x => :normal` holds the normal every face of the tag shares`` | `:x => :normal` on a tag whose faces share no normal: a circle of a polar mesh, a tag on two sides at an angle to each other | one tag per plane side, or a component, `:x => k` |
| `a slip wall fixes a component in 1:2`; `mesh has no boundary tagged :x (has [:bottom, :left, :right, :top])` | a `slip` pair `:x => k` with `k` outside the mesh's dimensions; a `slip` tag the mesh lacks | a component of the mesh's own axes; a tag of the mesh |
| `the axis :axis takes no boundary condition: its faces have no area` | a thermal or mass condition on the `:axis` of a meridian section | drop it: the axis is adiabatic and impermeable, and its cells take the mirror datum (§5.1.1) |
| `the axis :axis is a symmetry line of the mesh: it is not declared one` | `:axis` among the set's `symmetry` tags on a meridian section | drop it from `symmetry` |
| `the face … of :x takes the mirror datum, but its normal is not a principal direction of the material's frame there` | under an orientation, a face of a symmetry tag, or of the axis of a meridian section, whose normal is not a principal direction of each group of the material's axes that share a conductivity law, at the face's centre (§5.1.1), whichever form the conduction takes, the two-point form of a mesh aligned with the transport included (§11.2.1) | a frame with an axis along the normal there (on the axis, the radial direction), or no symmetry tag there |
| `the face … of :x takes the mirror datum, but its normal is not a principal direction of the material's frame there for the gas transport coefficients` | where gas moves under an orientation, a face of a symmetry tag, or of the axis of a meridian section, whose normal is not a principal direction of each group of the material's axes that share a permeability and a gas transfer coefficient law, at the face's centre (§5.1.1), whatever the conductivity | a frame with an axis along the normal there (on the axis, the radial direction), or no symmetry tag there |
| `the face … of :x takes the mirror datum, but at the start the material's conductivities turn the flux through it off its normal: the tangential part is … of the flux, above 1.0e-8` | under an orientation, a frame within `1e-8` of principal at such a face whose cell's conductivities, at the initial temperature and composition, differ enough between the axes to turn the flux off the normal by more than `1e-8` of it | a frame with an axis exactly along the normal there, such as `grain_along` gives on a plane normal to a coordinate direction |
| `an orientation needs a mesh that moves with the solid: a prescribed mesh velocity moves the mesh through a solid at rest, whose frame the mesh's motion does not turn` | an `orientation` under a `PrescribedCorrection`, whatever the material | no orientation and an isotropic material; or `use_ale = false`, or a mesh that the column closure moves (§6.8.5) |
| `an orientation on a moving mesh needs two dimensions: the frame at a face is convected along the face's edge`; `an orientation on a moving mesh is supported under the column closure alone (closure = :column, on a mesh that declares its columns)` | an `orientation` with `use_ale = true`, whatever the material, on a mesh of hexahedra, or on a mesh of two dimensions under the potential closure, named or the default of a mesh that declares no columns | `use_ale = false`; or a mesh of quadrilaterals that declares its columns (§6.8.1), with `closure = :column` or no closure named; otherwise no orientation and an isotropic material |
| `face …, tagged :…: the orientation at … is not a 3 × 3 matrix of material axes`; `face …, tagged :…: the orientation at … holds a value that is not a finite real number`; `face …, tagged :…: the material axes at … are not orthonormal: an entry of QᵀQ − I reaches …, above 1.0e-8` | an orientation whose frame at that face's centre is not a 3 × 3 matrix, holds a value that is not a finite real number, or has columns that are not orthonormal to `1e-8` in every entry of `QᵀQ − I` | a 3 × 3 matrix of unit, mutually orthogonal columns, the material axes in the mesh's directions (§6.8.5); the frame is used as given, not orthonormalised |
| `face …, tagged :…: the ring orientation is undefined on the pith's line, at …: no direction points away from it`; `face …, tagged :…: the pith (…) has 2 coordinates, the position … has 3` | `rings_about` with a face centred on the pith's line where that line meets the section in a point (`grain = 3` on a mesh of two dimensions) or runs through a mesh of hexahedra; a pith of two coordinates on hexahedra | a pith off every face centre (in the hole of an annulus, or outside the mesh); on a meridian section from its axis `rings_about((0.0, 0.0); grain = 2)`; a pith of three coordinates on hexahedra |
| `the material is not symmetric about the axis at the face … of :…: a meridian section holds a material whose frame has the azimuth as a principal direction (a body with the grain across its axis is a planar section)` | on a meridian section, a frame whose azimuth is not a principal direction of each group of the material's axes that share a conductivity law or, where gas moves, a transport law, at some face (to an absolute `1e-8`) | the grain along `z` or along `r` (`grain_along(2; radial = 1)`, `rings_about((0.0, 0.0); grain = 2)`, `grain_along(1; radial = 2)`); a grain across the axis on a planar section (§6.8.5) |
| `the symmetry tag :x is not a plane: a symmetry face of a moving mesh must be` | a symmetry tag of a moving mesh of two or three dimensions whose faces share no normal: a circle of a polar mesh, a tag on two sides at an angle to each other | one symmetry tag per plane side, at any angle; or a fixed mesh |
| `the symmetry tag :x is not normal to a coordinate axis: under a prescribed mesh velocity a symmetry face must be` | under a `PrescribedCorrection`, a symmetry tag whose plane lies at an angle to the coordinate axes | a symmetry plane normal to a coordinate axis |
| `the deformation gradient needs a moving mesh` | `setup(...; deformation = true)` on a fixed mesh of two or three dimensions | `use_ale = true`, or no deformation gradient |
| `the regions hold different components, and external mass sources would add mass to components a cell does not hold` | a `VolumetricSources` mass source with masks | no mass source |
| `component :x of material m has a property per material axis, and the line declares no material axis: line_mesh(x; material_axis = 1, 2 or 3)`; `component :x of material m has a property per material axis, and on a mesh of more than one dimension the problem gives the material's orientation: PyrolysisProblem(...; orientation = ...)` | a `PerAxis` property on a line built without `material_axis`, or on a mesh of more dimensions whose problem gives no `orientation` | `line_mesh(x; material_axis = 1, 2 or 3)` (or the same keyword of `uniform_mesh`, `stretched_mesh`); on more dimensions `PyrolysisProblem(...; orientation)` (§6.8.5) |
| `gas :x is produced from the solids (reactions …) and is the vapour of phase change :y, so whether it is dry pyrolysis gas is ambiguous`, and the same of a gas produced `from outside their lineage (reactions …)` | a lateral-shrinkage law on a material whose pyrolysis water and moisture vapour are one species, or whose solids and some other reactant give off one gas | split it into one species per origin (§4.14.1, §7.6.1) |

`integrate`, which `solve` calls next, refuses an inadmissible initial state ("a
live component mass below its tolerance, a live cell at or below absolute zero,
or crossed nodes"): a `T_initial` at or below 0 K, or a negative `ξ_initial`. It
also refuses an initial state `u0` of your own that "holds mass of a component in
a cell whose region does not hold it" (§7.1.4) or that "leaves the declared transport
domain", and `solve` and `integrate` refuse
a `surface`, `back` or `outflow` keyword that names no boundary tag of the mesh, and on a meridian
section `surface = :axis` (`surface = :axis is the axis of the meridian section, whose
faces have no area: the surface's per-area series divide by it`); `back = :axis` is
accepted. On a moving mesh
of two or three dimensions, whether a closure or a prescribed mesh velocity moves it,
`integrate` refuses a start whose shortest line of nodes along the mesh's columns is not
longer than `min_thickness` (`the line of nodes from node … (:bottom) to node … (:top) is
… m long at the start, not more than min_thickness = … m`), or, on a mesh that declares no
columns, whose thinnest live cell is not thicker than it (`cell … is … m across at the
start, not more than min_thickness = … m`). It refuses there too a start with a live cell
about to fold (`cell … starts about to fold: the Jacobian of its map at a corner is … of
its mean over the corners, not more than 0.05`).
`solve` and `integrate` refuse `snapshots`, `snapshot_file` and
`probes` on a line (`… is refused on a line, whose solution holds its fields at every
saved time (saveat)`), `probes` under a prescribed mesh velocity, a probe point that lies
in no cell of the mesh, and a `snapshot_file` path that exists.

### 15.2.4 Constructor checks

The constructors reject a deck before a problem exists:

- **Property laws.** `SolidComponent`, `LiquidComponent` and `GaseousComponent`
  sample every law on the property bracket `[200, 3000]` K at 1 K steps: `ρ`,
  the intrinsic density, `c` and `k` must be positive (a gas may have `c = 0`),
  `λ` and `κ` non-negative and `ε` within `[0, 1]`. The message names the first
  failing temperature and suggests holding the fit constant outside its measured
  range, `T -> law(clamp(T, T_lo, T_hi))`, or `validate_properties = false`
  (§15.6.3).
- **Component keywords.** `absorptivity` must lie in `[0, 1]`; a gas
  needs `M > 0`; `ρ_intrinsic` and `φ` exclude each other, and `φ` needs a
  constant `ρ`. Only a solid's or a liquid's `k`, `κ` and `λ` take a `PerAxis`
  (`component :w: ρ takes one value`); its entries are checked axis by axis
  (`thermal conductivity along axis 2 …`), and an entry may not be a `PerAxis`.
  `line_mesh` and its siblings refuse a `material_axis` other than `1`, `2` or `3`.
- **Orientations** (§6.8.5). `grain_along` refuses two directions that coincide or
  lie outside 1 to 3 (`grain_along(1; radial = 1): the grain and the radial axis lie
  along two different directions among 1, 2 and 3`); `rings_about` a grain direction
  outside 1 to 3 (`rings_about: the grain lies along direction 1, 2 or 3, not 4`), a
  pith of other than two or three coordinates (`rings_about: the pith (0.0,) has 1
  coordinates; it is a point of a mesh of two or three dimensions`) and a pith that is
  not a finite point (`rings_about: the pith (NaN, 0.0) is not a finite point`);
  `PyrolysisProblem` an orientation on a line (`a line takes no orientation: its
  material runs along the axis its mesh declares, line_mesh(x; material_axis)`;
  §3.3.4). The frame itself is checked by `setup`, at every face (§15.2.3).
- **Meshes of more dimensions.** `box_mesh` and `cell_mesh` refuse a cell that is
  not valid (`cell 4 is not valid: the Jacobian of its map is not positive at its
  corner node 9`), as the domain test does on a moving mesh (§15.8.1). They refuse
  spherical coordinates (`spherical coordinates are a line's`), cylindrical
  coordinates on hexahedra (`a mesh of hexahedra is planar: …`), a `cross_section`
  that is not finite and positive, or on hexahedra not 1, and on a meridian section a
  wedge angle above `2π` (`the cross_section of a meridian section is its wedge angle,
  in (0, 2π]`), a node at negative radius (`node 3 lies at the negative radius …: a
  meridian section lies in r ≥ 0`) and a `tag` that returns `:axis` for a face off the
  axis (`the tag :axis is the axis's on a meridian section: face 12, off r = 0, takes
  another tag`). Their `columns` (§6.8.1) name an axis the mesh has (`the columns run
  along an axis in 1:2`), or in `cell_mesh` give one direction per node (`the columns
  need one direction per node, 9 of them`), a finite vector that is not zero (`the
  column's direction at node 4 is zero or not finite`), and the lines of nodes along
  them must be straight columns: `cell_mesh` refuses a declaration that a side between two
  columns departs from (`the mesh's lines of nodes are not straight columns: at cell 4 a
  motion along the columns declared would sweep a side that lies between two of them`),
  and `box_mesh` a `columns = k` whose lines its `transform` bends (`the mesh's lines of
  nodes along axis 2 are not straight columns`); a box that is asked for no columns and
  whose `transform` bends its lines declares none. The four constructors refuse a
  `pinned` tag the mesh lacks (`cannot pin :x, which tags no face`).
  `annulus_mesh` and `sector_mesh` refuse fewer than two radii, radii
  that do not increase strictly, an inner radius that is not positive (`a polar mesh
  needs a positive inner radius: a solid disc is not a mesh of quadrilaterals about its
  centre`); `annulus_mesh` fewer than three cells around (`an annulus needs at least
  three cells around`); `sector_mesh` fewer than two node angles, angles that do not
  increase strictly, a span of a full turn or more (`a sector spans less than a full
  turn: a full ring is an annulus_mesh`) and, through the validity test, a cell
  spanning more than π.
- **Boundary-condition set.** `BoundaryConditionSet` refuses a condition of the
  wrong kind in a slot (`thermal[top] must be an AbstractThermalBC, …`), a symmetry
  tag that is not a `Symbol`, and a symmetry tag also named under `thermal` or `mass`
  (`the symmetry tag :left takes no condition: a symmetry plane is adiabatic and
  impermeable`).
- **Material.** `gas_viscosity` must be positive and finite at 200, 300, 500,
  800, 1200 and 1800 K. Under `DustyGas` with the capillary pore diameter
  `sqrt(32τκ/φ)` (no `pore_diameter` and no `capillary_regularization`), the permeability
  of the components that take part in the transport must be mixed by `CARMAN_KOZENY`, be
  zero in every one of them, or be a positive constant in every one of them, a `PerAxis`
  permeability a positive constant along each of its three axes:
  `capillary pore diameter may cross κ=0: specify pore_diameter or capillary_regularization`.
- **Reaction.** The order `n ≥ 0`, `gate_width > 0`, one yield per product, yields
  `≥ 0` summing to one.
- **Phase change.** `PhaseChange` needs at least one sorbent with a positive weight,
  finite non-negative weights, a positive finite `exchange_rate` and a finite
  `latent_heat`; `Material` refuses a liquid that is not a `LiquidComponent`, a vapour
  that is not a `GaseousComponent` with a positive molar mass, a sorbent that is not a
  `SolidComponent` or is named twice, and two phase changes of one liquid (§4.14.1).
  `CASTIsotherm` needs positive finite `β`, and every activity law positive finite
  `δ` and `X0`.
- **Mixing.** `MixingSpec(CARMAN_KOZENY)` needs a positive `length_scale`;
  `TableProperty` needs strictly increasing temperatures.
- **Regions and interfaces** (§7.1.4). `Region` takes `components` as `:all` or a
  tuple of names; `Contact` needs two different regions, a positive
  `conductance` (`Inf` for perfect contact) and `gas` `:open` or `:sealed`.
  `PyrolysisProblem` refuses `regions` together with `ξ_initial`, `interfaces`
  without `regions`, a cell in no region or in two, a region naming a component
  the material lacks or an initial concentration of one it does not hold, held
  components that are not closed under the reactions and phase changes or that
  hold some of the gases but not all, an interface named as a boundary tag or
  `:interior`, naming a region the problem lacks, doubling another between the
  same regions or between regions that share no face, and a region holding gas
  meeting one holding none across anything but a sealed interface.

---

## 15.3 Domain rejections and a collapsing step

### 15.3.1 What the domain test rejects

The integrator hands every proposal its error test accepts to `DomainCheck`,
the domain test. A proposal is rejected, and the step cut by the controller's
smallest factor, when

- it is **inadmissible**: a live component mass below minus its absolute
  tolerance (`reltol · threshold · mˢᵢ(0)`, with `mˢᵢ(0)` the cell's initial
  condensed mass), a live cell at or below absolute zero, and on a moving mesh a
  cell that is not valid (on a line, crossed nodes; on more dimensions, a map
  whose Jacobian determinant is not positive at a corner, §15.8.1), a node of a
  meridian section whose radius lies below minus its position tolerance, or a
  non-positive cross-section area;
- under **lumped gas transport**, a live cell's porosity
  `1 − Σⱼ mⱼ/(ρⱼ(T) V)` lies outside `[0, 1]` by more than the skeletal volume of
  its mass tolerances;
- an **algebraic row's** scaled residual exceeds one: the node-velocity balance
  rows on a moving line, on more dimensions the cells' multiplier rows of either
  closure (§8.7) or the rows of a prescribed mesh velocity, the radiation rows under
  `RADIATIVE_TRANSFER`, the cross section and its lateral rate under a lateral
  shrinkage law (§15.3.3).

`sol.statistics.domain_rejections` counts them. A few are normal on a fast
transient: the trial states of an implicit step leave the physical domain, and
the smooth guards of the state mapping keep the residual finite there
(Technical Reference §15). Many rejections together with a shrinking step mean
the trajectory itself is heading out of the domain.

### 15.3.2 `:DtLessThanMin` and the absolute-zero warning

The step falls below `dtmin` when the integrator cannot find a proposal that
both tests accept. Read `sol.outcome` first: a gas-transport domain outcome
(`:pore_closure`, `:negative_gas_pressure`, `:negative_surface_pressure`, §10.7)
comes with a warning naming the cell and the quantity that left the domain,
and a smaller `dtmin` does not help it. When the last rejection was a cell at or below
absolute zero, `solve` names it:

```text
solve(): stopped at t = …: the last proposed state, at t = …, takes cell i to or below absolute zero
```

A cell reaches absolute zero only under a heat sink that does not weaken as it
cools: a `HeatFluxBC` that draws heat out at a fixed rate, or an endothermic
reaction whose rate does not fall with temperature (`E = 0`, or a heat of
reaction given in kJ/kg where J/kg is meant, a thousandfold sink). Inspect the
last saved state around the named cell (§15.1.4) and the boundary conditions
and heats of reaction that act on it. When the trajectory itself leaves the
domain, a smaller `dtmin` or other tolerances move the time at which the solve
stops, not whether it stops.

### 15.3.3 Constraint rejections and `:Failure`

The algebraic rows carry no time derivative: on a moving mesh the node
velocities (on more dimensions, under either closure, the cells'
multipliers) satisfy the cells' volume balance, under `RADIATIVE_TRANSFER` the
radiative face fluxes satisfy the transfer across each cell and the boundary rows, and under
a lateral shrinkage law the cross section and its lateral rate satisfy their
closure. The domain test holds each row to `rtol · S + a`, with `S` the scale of
its own equation and `a` the absolute tolerance of its unknown, so tightening
`reltol` tightens this test with the error test.

After more than 50 consecutive constraint rejections
(`Pyrolysis.Integration.MAX_CONSTRAINT_REJECTIONS`) the solve ends with
`:Failure` and the warning of §15.1.3. On a solve that
completes, `sol.statistics.largest_constraint_residual` reports the largest
scaled residual over the accepted states; one or below passes.

### 15.3.4 Fixed-step solves

With `adaptive = false` the integrator steps at `dt` and the domain test never
runs, since it reads only the proposals of an adaptive error test. Each
accepted state is held to admissibility instead, and the first inadmissible one
ends the solve with `:Failure` and the warning "the fixed step accepted at t = …
is inadmissible". `largest_constraint_residual` is zero for a fixed-step solve.
Fixed steps serve convergence studies of the time discretization; production
runs use the adaptive default.

---

## 15.4 Burnout runs

With `deactivation = true`, cells whose reactive inventory, the mass of each
reaction's condensed reactant, falls below the fraction `threshold` (`ε_m`, default
`1e-2`, at a reaction order other than one `conversion_threshold/10`) of their
reference deactivate, and their inventories pass to the live cell beside them. Chapter 10
states the rule, the band, the equidistribution correction, located events and the
supported envelope; this section covers what goes wrong.

### 15.4.1 Reading a burnout run

```julia
sol.statistics.invocations          # deactivation callback invocations
sol.extras.deactivation_times       # one time per deactivated cell [s]
sol.extras.live_cells               # live cells at each saved time
[(e.t, e.cell, e.receiver, e.invocation) for e in sol.events]
```

Each `DeactivationEvent` in `sol.events` records one dead cell: its time, the
invocation it belongs to, the cell and the receiver as cells of the initial mesh
(the receiver zero when the last live cell went), the condensed-mass fraction it
held, the masses and enthalpy the event lost, the initial cell in each slot after
it (`origin`), and any reference it gave a receiver with no lineage of a reaction
(`reference_updates`). The fields of the solution are by slot: after a cell has
left from under live ones a slot holds another cell, and `e.origin[s]` says which.
The number of invocations per vanishing layer is reported, not a criterion of
correctness.

The integrator's interpolant on the step that ends at an event is not the
trajectory, so `sol(t)` refuses a time
strictly between two saved states that an event separates, with an
`ArgumentError` naming the event. Read such a time from the saved states, or
save it with `saveat`.

### 15.4.2 The interior void (`:interior`)

```text
solve(): cell i is below its threshold beneath live cells it cannot leave through at t = …; the solve ends with outcome :interior
```

On a fixed mesh a run leaves from the exposed side only, so a cell that empties
beneath a cell that still holds its material is a cavity and ends the solve with
`:Terminated`, outcome `:interior`, and `succeeded(sol) == false`. The solution up to
the stop is valid. A cell that empties beneath spent cells, each below `band`, leaves
with them when they reach the exposed face: a layer that empties from within, as one
does when the temperature maximum lies below the surface under radiative transfer,
burns through that way (V-BO-05 runs the PMMA-on-Kaowool deck of V-BO-01 under
radiative transfer on a fixed mesh; §10.2.1). On a moving mesh a cell under live cells
goes while the gas it holds beyond its own pores is below `VOID_VOLUME` of its
initial volume, which a cell whose volume follows its mass always satisfies (§10.7). A material that regresses
belongs on a moving mesh (`use_ale = true`), where its cells thin instead of
emptying; V-BO-01 burns the same layer out on a moving mesh in two invocations, with the
correction. Without the correction, and at an order other than one, which has none, a
tail's void under live cells closes while its gap is thin and is reported by
`interior_events(sol)`, and a cavity stops the solve here too.

### 15.4.3 A step pinned on a thin cell

A moving-mesh deck can take a run of steps near `1e-10` s on a sub-micron cell at a low
porosity, at a very tight `pressure_tolerance` and `reltol`. On a moving mesh the pore
volume is a difference of node positions, resolved no better than a few units in the
last place of the positions: the pressure-error norm takes as unresolved, in each cell,
the share `16 eps(r) A_max/W` of its pressure: the volume its largest face, of area
`A_max`, sweeps when its nodes move by 16 units in the last place of `r`, the largest
coordinate of the cell's nodes, over its pore volume `W` (`PORE_VOLUME_ROUNDOFF`,
§16.13.6; on a line `16 eps(z)/(φ h)`), on a mesh of any dimension; on a fixed mesh,
where no node moves, the share is zero. A pressure tolerance below
`16 eps(r) A_max P/W` cannot be met, and
the error norm stops the pressure budget at that round-off, so the step recovers;
what remains is the cost of the events and of the thin cells' gas. Where a deck still
crawls, raise `threshold`, which lets the cell leave thicker, or `reltol`, or
`pressure_tolerance`.

### 15.4.4 Inadmissible or inconsistent states after an event

Two warnings end a burnout run with `:Failure`, the outcome left `:none`:

- "the state after deactivating cell(s) at t = … is inadmissible": the receiver,
  holding the merged inventories, fails admissibility against its own
  tolerances, or a lumped gas transport porosity leaves its range;
- "no consistent node velocities after deactivating cell(s) at t = …": the sweep
  of the balance rows leaves a velocity row above round-off.

Neither occurs on the decks of the supported envelope (Chapter 10). Report the
deck and the time the warning names.

### 15.4.5 The thickness stop

On a moving mesh the solve ends with `:Terminated` and outcome `:min_thickness`
when the distance from the back node to the outermost live node falls below
`min_thickness` (default `1e-6` m, which must be positive); on a mesh of two or
three dimensions, when the shortest line of nodes along the columns the mesh
declares, or the smallest extent of a live cell where it declares none, reaches it,
with a warning naming the line or the cell (§8.7). `succeeded` counts it as a finished solve. On a fixed mesh the thickness does not change and the stop
never fires. Without `deactivation`, a cell that gasifies completely thins
toward zero width and the step collapses as it approaches it; turn on
`deactivation`, or raise `min_thickness` to end the run first.

### 15.4.6 The end-of-layer burst

Just after a layer deactivates, the per-step mass-loss rate can spike. On the
verification decks the largest per-step rate stays below the main peak except on
a mesh graded toward the surface at 30 cells, where it exceeds it by up to 9.5 %;
from 60 cells it stays below there too. Inside the supported envelope the burst converges under
refinement; outside it, at 100 kW/m² on the V-BO-01 deck for instance, it may not,
and a quantity read at every accepted step (with a callback) needs a refinement
study (Chapter 10).

---

## 15.5 Closed channels and disappearing matrix support

Zero `λ` and zero `κ` are legal explicit channel choices. A positive-weight
zero in an exact series mixture closes that channel; a disappearing barrier
can make its support discontinuous. Setup checks reachable support changes
instead of adding a numerical conductance floor. Choose a continuous physical
mixing closure or a persistent barrier when the material trajectory requires it.
An exactly closed gas-bearing material still computes its pore EOS and enforces
physical pore volume in every cell that holds gas; a region that holds no gas
(§7.1.4) has no pore state, which suits a substrate with no pores. A matrix-free endpoint is separate data with a declared
skeletal-occupancy domain (§7.5).

---

## 15.6 Temperatures at the edges of the property bracket

### 15.6.1 The bracket and the trial temperature

Every property law is evaluated at its temperature argument clamped to the
property bracket `[200, 3000]` K (`T_PROPERTY_MIN`, `T_PROPERTY_MAX` in
`Pyrolysis.Materials`), and every temperature-sensitive kernel (Arrhenius
factors, gas densities, radiation) evaluates at the trial temperature, the
cell temperature smoothly clamped into the bracket with 1 K transitions. The
trial temperature is the cell temperature on every physical state; it keeps the
residual finite with a finite derivative on the integrator's trial states.

The domain test rejects only a cell at or below absolute zero. An accepted state
with a live cell above 3000 K is not rejected, but the model there evaluates
the cell at the bracket's end: its properties, its rates and its emission are
those at 3000 K. Check the live temperatures of a solve that heats strongly:

```julia
T_live = filter(isfinite, sol.T)       # dead cells are NaN
extrema(T_live)                        # inside (200, 3000) K
```

### 15.6.2 The surface balance at the trial clamp

The gas-free surface balance solves `q_bc(T_s) = k (T_s − T_cell)/d`.
Gas-bearing boundaries solve the mass and thermal equations together when
coupled, with qualified roots and implicit derivatives. A failed coupled
root raises a diagnostic; it is not accepted as a boundary flux. The saved
`get_boundary_exchange(sol, tag)` fields include its residual and iteration
count. Material properties use their declared trial-temperature bracket
(§5.4; Technical Reference §12).

On an accepted state, a surface temperature
within 1 K of either end of the bracket, or beyond it, means the condition was
evaluated at the bracket's end: the re-radiation and convection are those of
3000 K (or 200 K), not of `T_s`. Check the saved surface temperatures:

```julia
Ts = filter(isfinite, sol.surface_T)
all(T -> 201.0 <= T <= 2999.0, Ts)     # the surface balance stayed inside the bracket
```

A surface pinned at the clamp points at the deck: an incident flux on a face
with no loss term (no `RadiativeBC` or `ConvectiveBC`), a flux in the wrong
unit, or an exposed cell emptied of its solid on a fixed mesh without
`deactivation`, which conducts like its pore gas. The verification cases count
the accepted states whose surface balance did not converge or sits on the clamp
(V-BO-01's surface quantity); a custom loop reads the per-face state of the
thermal boundary kernel (`converged`, `iterations`, `T_surface`) through
`Pyrolysis.Internal` (Chapter 11).

### 15.6.3 Property laws outside their measured range

A law is evaluated on the whole bracket, not only where it was measured:

- `TableProperty` holds its end values outside its table; a table that stops at
  600 K returns its 600 K value at 900 K.
- `LinearProperty`, `PolynomialProperty` and `CallableProperty` extrapolate their
  formula to the bracket's ends. A fit that turns non-positive on the bracket is
  rejected by the component constructor; hold it constant outside its range
  instead, as the PMMA example does (`examples/06_cone_calorimeter.jl`):

  ```julia
  k_fit = CallableProperty(T -> T < 378.0 ? 0.15 : 0.34 - 3.9e-4 * min(T, 700.0))
  ```

- `validate_properties = false` skips the check, for laws built from search
  parameters where an unphysical value should reach the objective function; a
  law that is negative on the bracket then reaches the residual.

A law that returns `NaN` or `Inf` (a logarithm or a fractional power of a
negative argument) produces a non-finite state; §15.1.1 lists the return codes.

---

## 15.7 Concentrations near zero

The component masses are the state, and the face fluxes move mass between cells
exactly, so mass is conserved by construction. A component mass may dip below
zero by up to its absolute tolerance, `reltol · threshold · mˢᵢ(0)`; the domain
test rejects anything below that. Small negative values of that order in
`sol.m` or `sol.ξ` are expected, not an error.

- **The depletion limiter.** Each reactant's rate factor is exactly zero at and
  below zero mass and C¹ through it, for every reaction order:
  `DepletionLimiter(; threshold = 1.0, join = 1.0, base_scale = 1e-8, enabled = true,
  conversion_threshold = 1e-3, conversion_base = 1e-8)`, the `threshold` [kg·m⁻³]
  the concentration scale of the roll-off at first order and the
  `conversion_threshold` its conversion scale at any other order. With
  `enabled = false` the factor is one, an absent reactant reacts at the rate of
  a base-scale concentration, and the admissibility check is the only guard
  (§4.10; Technical Reference §6.3).
- **Upwind advection.** The Darcy flux of each half cell, on a line as through every face
  of a mesh of two or three dimensions, carries the upwind cell's composition at that
  half cell's own mean pressure, the mean of its two end pressures: exact for one
  isothermal ideal gas, otherwise second order in the relative pressure change across a
  cell, first order and diffusive in a composition gradient, and stable (Technical
  Reference §9).
- **A reactant initialized at zero.** A reaction consumes only what `ξ_initial`
  seeds; check that every reactant a scheme needs starts with mass.

The smooth temperature gates `½(1 + tanh((T − T_min)/w)) · ½(1 + tanh((T_max − T)/w))`,
`w` the reaction's `gate_width` (default 1 K), switch over about ten widths
around `T_min` and `T_max` (Technical Reference §6.2); a reaction that appears
to fire slightly early or late is that switch, not a defect.

---

## 15.8 Moving meshes

With `use_ale = true` the back node of a line stays at rest and every other node moves
with the solid velocity plus the correction, `w = v_s + c` (Technical Reference
§11). On a mesh of two or three dimensions the pinned nodes stay at rest and the
closure of §8.7 moves the rest, along their columns under the column closure and in
every direction no wall holds under the potential closure; under either, slip walls
and symmetry planes hold their nodes' component across them, and on a meridian section
the nodes on the axis keep `r = 0`, as they do under a prescribed mesh velocity.

### 15.8.1 Crossed nodes and vanishing cells

A proposal whose nodes have crossed (a cell of non-positive width) or whose
cross-section area is non-positive is inadmissible, so the domain test rejects
it: a mesh that tangles shows as domain rejections and, when the trajectory
itself inverts a cell, as `:DtLessThanMin`. The node positions at the saved
times are `sol.z` (`NaN` beyond the outermost live node):

```julia
any(d -> d <= 0, filter(isfinite, diff(sol.z[:, k])))   # a crossed cell at saved state k
```

On a mesh of two or three dimensions a cell is valid when the Jacobian
determinant of its map is positive at each of its corners, which on a
quadrilateral makes it positive throughout the cell; a proposal with a live cell
that is not valid is rejected, the domain monitor names the cell and the corner
node, and a solve that stops on such rejections ends with outcome
`:invalid_cell` and the warning of §8.3. On a hexahedron positive corners do not
prove the cell unfolded. On a meridian section the corner test does not see a
node that crosses the axis without folding a cell (the inner surface of a hollow
body, for one), so a proposal with a node whose radius lies below minus its
position tolerance is rejected as well, and the monitor names the node and its
radius where no cell is invalid. The positions of snapshot `k` are
`snapshot(sol, k).x`.

A solve on such a mesh also ends before a cell folds, where the corner fraction of a
live cell, the smallest of its corner determinants over their mean, falls to 0.05:
return code `:Terminated`, outcome `:invalid_cell` and a warning naming the cell
(§6.8.4, §8.3). Between two parallel columns that is a cell whose side on one column is
2.6 % as long as its side on the other, so the two columns have shrunk very unequally
there, as they do beside a sharp edge of the heating once most of the solid under it is
gone. The saved states up to that end are those of a valid mesh, and
`extras.corner_fraction` holds the smallest fraction at each output time (§9.3). A mesh
that starts with such a cell is refused (`cell 2 starts about to fold: …`): pose it with
cells whose sides differ less.

A cell that gasifies completely thins toward zero width; burnout belongs to
`deactivation` (§15.4), a line's, which `setup` refuses on a mesh of two or three
dimensions (§15.2.3). A lateral shrinkage law that drives a cell's volume
through zero is a modelling error; `setup` already
refuses a lateral law that is not positive on the conversion range (§15.2.3).

### 15.8.2 The correction and the layer interfaces

Where the mesh moves, deactivation is on and some layer can vanish, `setup`
installs the equidistribution correction, which moves the nodes of a vanishing
layer relative to its solid so that its cells thin together; the node
corrections `c = w − v_s` at the saved times are `sol.correction_velocity`
(zero where no correction acts). The correction never moves a node between
cells that start with different condensed components: those layer interfaces
are Lagrangian nodes, listed by default. A layered deck should therefore put
nodes on its interfaces, so that each cell starts with one composition;
`line_mesh` builds such a mesh (Chapter 6, Chapter 10).

### 15.8.3 Mass-loss rate under a variable cross section

`sol.mass_loss_rate` is per unit **current** area of the surface faces, and
`sol.extras.MLR_gauge` per unit **initial** area (the cone-gauge convention).
They coincide where that area is constant. An MLR that looks off by a factor
that tracks `A(t)/A_0`, the area of the surface faces over its start
(`sol.boundary_area[:top]`), is being read from the wrong one. On a section under
a lateral shrinkage law `A/A_0` is not the ratio of
`sol.extras.cross_section_area_history`: that series is the depth of a planar
section, whose ratio is the square root of the law's, and the constant wedge
angle of a meridian one (§7.6.2).

---

## 15.9 Radiation surprises

The radiation model is the `radiation_model` keyword of `solve` (default
`SURFACE_ABSORPTION`).

### 15.9.1 Model selection

| Model | An incident `RadiativeFluxBC` | Absorption coefficients `α_j` | Rows added |
|---|---|---|---|
| `SURFACE_ABSORPTION` | its absorbed share enters the surface energy balance | not read | none |
| `RADIATIVE_TRANSFER` | carried through the solid by the radiation rows, crossing the exposed face at the cell's `ε_eff` (diffuse) or as beams (collimated, cone); it contributes nothing to the surface balance | read; every cell also emits | two hemispherical fluxes per node, plus one per beam direction (algebraic); on a fixed mesh these make the system a mass-matrix DAE |

Under `SURFACE_ABSORPTION` the absorbed share `a·q` is the condition's
`absorptivity`, or the exposed cell's mixture absorptivity, times the incident
flux. `RADIATIVE_TRANSFER` needs a planar line and a radiative condition on an end of
the line, the column's entry (§5.6), and refuses a `RadiativeBC` with its own `ε` and a
diffuse `RadiativeFluxBC` with its own `absorptivity` (§15.2.3).

### 15.9.2 "Nothing absorbs", or "it never burns out"

`solve` prints no warning for a model that does not match the material:

- Under `RADIATIVE_TRANSFER` with every `α_j = 0` the radiation crosses the slab:
  a mirror back (no radiative condition on the back) returns it, an open back lets
  it go. `sol.extras.radiation_absorbed`, `radiation_emitted` and `radiation_back`
  show where it went (per unit face area).
- Under `SURFACE_ABSORPTION` the `α_j` are not read at all; switch to
  `RADIATIVE_TRANSFER` for depth penetration.
- Under `RADIATIVE_TRANSFER`, a semi-transparent layer on a non-absorbing substrate
  with an open back absorbs a falling share of the radiation as it thins, so its last
  fraction burns slowly; V-BO-03 measures the share that leaves through the back
  face of a transparent substrate rising toward one.

### 15.9.3 Optical-thickness regime

Choose the model by the optical thickness `τ = α L`:

| `τ = α·L` | Regime | Model |
|---|---|---|
| > 10 | optically thick | `SURFACE_ABSORPTION` |
| < 10 | semi-transparent | `RADIATIVE_TRANSFER` |

`SURFACE_ABSORPTION` on a semi-transparent sample concentrates the absorbed flux
at the surface and overheats it; `RADIATIVE_TRANSFER` on an opaque char adds the
radiation rows and their coupling for little benefit, and an optically thick cell
adds a radiative conductivity of about `4σT³Δz` unless the mesh resolves the emission
(`α_eff·Δz ≤ 0.5`; Technical Reference §8.6).

### 15.9.4 Time-varying incident flux

A flux given as a function of time (`RadiativeFluxBC(t -> 25e3 * (1 - exp(-t / 10)))`)
is evaluated at every residual evaluation. `solve` has no list of times the
integrator must step to, so a flux feature shorter than the steps the error
test would take across it (a short pulse) can be stepped over: bound the step
with `dtmax` (§15.13.1). Under `RADIATIVE_TRANSFER` the radiation rows' tolerances
scale with the largest radiation arriving over the time span, sampled at 101 times,
or with `σT⁴` of the hottest initial cell if that is larger.

---

## 15.10 Gas pressure and surface-solve diagnostics

Use `sol.gas.pressure` and `sol.gas.porosity` for current pore states on a line, and on
a mesh of two or three dimensions the snapshots' `P`, `φ` and `p` (`snapshot`, `probe`,
`line_profile`, `contour`, §9.4) with `sol.gas.pressure_min` and `pressure_max` at every
saved time; `get_boundary_exchange(sol,tag)` for signed species exchange and local
residuals, on every tag; and `gas_species_audit(sol,recorder)` to separate generation,
escape, ingress and vented species. Do not rebuild boundary fluxes from initial cell
widths. On a mesh of two or three dimensions `sol.gas.orthogonality` is the angle by
which the two-point flux at the worst face may miss the direction the transport
coefficients carry gas (§9.3): `setup` holds it to 1° at the start, and a solve on a fixed
mesh whose defect passes 1° ends `:misaligned` (§15.1.1). On a moving mesh of two dimensions
read `extras.row_tilt`, `gas.dropped_conductance` and `extras.row_alternation` before a pressure
or a flux on tilted rows is relied on: the solve ends `:misaligned` where either of the last two
passes its limit, and neither limit bounds the error (§6.8.4).

A local `TransportFailure` identifies an unresolved interface or surface root.
Raised in a residual of a step's intermediate states or in the step's Jacobian,
it rejects the step, which is retried smaller;
`sol.statistics.transport_rejections` counts these evaluations, those of the
step's later stages at the state a first failure left not finite among them. A
solve whose every proposal fails so ends `:DtLessThanMin`, and a solve that
stops after a failure warns with the reason of the failure raised last, which
can be such a later stage's (`nonfinite_local_residual`, or
`coefficient_overflow` under the dusty-gas law) and not the first. Check coefficient support, complete
reservoir data, physical pore volume and the reported failure reason. Very strong nearly isobaric coupling may exceed
Float64 pressure resolution. A failed root is not an accepted boundary flux. A hydraulic
resistance (`ConvectivePressureBC`) on a face whose permeability along its normal is
very large, as where a grain permeable along it ends at the face, is such a case: at
`1e-10` m² the surface solve's residual stalls above its tolerance of `2e-12` and raises
the failure at most states, on a line as on a mesh of two dimensions (§5.5); a reservoir
with a film (`AmbientGasBC`) on that face keeps off it.
Pressure-aware error control tracks proposed temperature and pore geometry;
validate solution accuracy against a tighter solve, particularly during shrinkage.

---

## 15.11 Parameter sweeps and parallelism

`parameter_sweep(problem, grid; modify, extract = identity, parallel = nworkers() > 1, solve_kwargs...)`
solves one problem per grid point (Chapter 12). The contract that keeps it
correct and fast:

```julia
using Distributed
addprocs(4)
@everywhere using Pyrolysis

grid = [(A = a, E = e) for a in (1e12, 1e13), e in (1.5e5, 2.0e5)]

# `modify` returns a fresh problem and leaves the base problem alone; it may
# share the base problem's mesh, which a solve never changes.
@everywhere function modify(problem, p)
    m = problem.material
    reaction = Reaction(:decomp, 1 => 2; A = p.A, E = p.E, h = 2e5)
    material = Material(; name = m.name, components = m.components,
                        reactions = (reaction,), mixing = m.mixing,
                        gas_viscosity = m.gas_viscosity, gas_transport = m.gas_transport)
    return PyrolysisProblem(; mesh = problem.mesh, material, bc_set = problem.bc_set,
                            T_initial = problem.T_initial, ξ_initial = problem.ξ_initial,
                            tspan = problem.tspan, output_times = problem.output_times)
end

# `extract` keeps the result small, and records how each solve ended.
@everywhere extract(sol) = (ok = succeeded(sol), peak_T = maximum(sol.surface_T))

results = parameter_sweep(problem, grid; modify, extract)
```

- **`modify` is required.** Without it `parameter_sweep` throws an
  `ArgumentError`. There is no copy-with-overrides constructor of `Material` or
  `PyrolysisProblem`: rebuild what changes from the base problem's fields.
- **Return small results.** `extract` defaults to `identity`, the whole
  solution; on workers that is costly to send back.
- **Workers need the definitions.** `modify`, `extract` and anything they call
  go to every worker with `@everywhere`.
- **Failures.** A solve that runs and fails returns its solution, so record
  `sol.retcode` or `succeeded(sol)` in `extract`; an exception in `modify` or
  before integration (a validation error) propagates and ends the sweep.

`parallel = false` forces a serial `map` for debugging. `solve` draws no
progress bar unless `progress = true`.

---

## 15.12 Wet materials

- **The sample dries before the heater acts.** A conditioned sample at room
  temperature should be at rest until the flux arrives. If its mass falls, or its
  back face cools, from the first seconds, check three things. The reservoir names
  the vapour at the humidity the sample was conditioned at: a dry reservoir pulls
  water out of the face, and `setup` warns when the vapour is missing. The pore
  vapour starts in equilibrium with the water: `setup` warns when it is more than 1 %
  off. No one-way drying `Reaction` runs at the ambient temperature: an Arrhenius step
  whose rate is not negligible at 300 K dries the interior before it heats (§4.14.5).
  `examples/07_douglas_fir_cone.jl` takes the reservoir's humidity in equilibrium with
  the initial moisture, `p_eq(X₀, T∞) / P`, so its sample stays at rest.
- **The ledger closes to 1e-4, not 1e-8.** The pore vapour is a trace on its cell's
  mass scale, and the exchange multiplies its integration error by `K`: at the default
  `reltol` the closures of a wet deck are the tolerance's, not a conservation defect.
  Read a closure at `reltol = 1e-8` or tighter (§4.14.4).
- **The enthalpy form stops on the domain test.** A gas that starts absent, as the
  air of a deck started at the boiling point or in steam, is held only to the cell's
  mass tolerance and can go negative enough to fail the domain test. Tighten
  `reltol`: the drying front of V-PC-04 started at the boiling point solves at
  `1e-9`.
- **The steps are many.** A wet deck takes about twice the steps of the same deck dried
  by a one-way reaction, and a larger `exchange_rate` takes more (1.29 times at `1e4`
  against the default). Raise `K` only where a convergence check asks for it.
- **Free water that moved stays.** `FreeLiquid` has an activity of one at every
  moisture content, so water a heating cycle moved has no vapour-pressure gradient to
  bring it back; a bank of free water never relaxes. Bound water on an isotherm does.

---

## 15.13 Performance

### 15.13.1 Checklist

Work top to bottom; each item is cheap to try and the early ones dominate.

1. **Cells.** Each cell carries its `NC` component masses and one energy
   unknown; a moving line adds a position and a velocity per node, a mesh of two or
   three dimensions that moves with the solid the coordinates of each node and one
   multiplier per cell,
   `RADIATIVE_TRANSFER` two fluxes per node and one more per beam direction, and a
   lateral shrinkage law two history unknowns
   per cell and two global rows that read every cell. Use the smallest mesh
   that converges the quantities you need (Technical Reference §18.5 and
   `examples/convergence_douglas_fir.jl`), and grade cells toward the surface
   with `stretched_mesh(L, n, stretch)` rather than refining uniformly.
2. **Tolerances.** `reltol` (default `1e-6`) is the most direct speed knob: it
   scales every row's tolerance but the temperature's, and the constraint test
   with them. `abstol` (default `1e-8`) is the temperature tolerance in kelvin.
   `threshold` scales the mass tolerances (`reltol · threshold · mˢᵢ(0)`), so a
   lower threshold also tightens them. Loosen for exploration; tighten for
   verification.
3. **The integrator policy.** The default is `Rodas5P`, a Rosenbrock method
   that evaluates the colored Jacobian at every step and has no nonlinear
   iteration. `integrator_policy = fbdf_policy()` (variable-order BDF) and
   `integrator_policy = kencarp4_policy()` (an SDIRK method) are the
   alternatives. Which is fastest depends on the deck: time a representative
   solve with each (`sol.solve_time`, `sol.statistics`), at matched accuracy.
   Chapter 11 describes their restart and flag rules, and §11.3.4 compares the
   three on a mesh of two dimensions.
4. **The linear solver.** The default is the mesh's, `StructuredKLU()` on a
   line, `StructuredUMFPACK()` on a fixed mesh of two or three dimensions and
   `SplitUMFPACK()` on one that moves with the solid; each
   factors the integrator's `W` on the entries that have counted at some
   step of the solve (§11.4.1) rather than on every entry the connectivity allows. On a
   fixed mesh of two dimensions `StructuredKLU()` is the faster over the first
   seconds of heating and `StructuredUMFPACK()` from then on (§11.4.2). On one that
   moves with the solid keep the default, which factors the physics' unknowns and the
   mesh's apart, and read `sol.statistics.whole_factorizations`: where it nears the
   number of steps the split gains nothing, and `StructuredUMFPACK()` is the solver to
   name (§11.4.3).
   `integrator_policy = default_policy(UMFPACKFactorization())` (`using LinearSolve`)
   factors every entry the connectivity allows.
5. **Threads.** Nothing inside a solve runs on threads. On a mesh of two or
   three dimensions UMFPACK's dense kernels run on the process's BLAS, which
   the factorization holds at one thread, restoring the count it found
   afterwards: a result does not depend on the machine's cores or the
   process's pinning, and repeated solves are bit-identical. On the Douglas
   fir section's union at 600 s, its mesh fixed, OpenBLAS's threads would have made the
   factorization at most 1.16 times faster at 5,000 cells and 1.41 times at
   2×10⁴ cells, with last bits that change with the thread count. Run
   independent solves side by side instead (§15.11).
6. **`dtmax`.** The step-size ceiling (default `Inf`) does not speed a solve up.
   Set it when a time-dependent condition has features shorter than the steps
   the error test would take across them (§15.9.4).
7. **The radiation model.** `RADIATIVE_TRANSFER` adds two algebraic rows per face,
   and one more per beam direction of a collimated or cone heater, each family two
   more Jacobian colors; the rows are banded, and the step count follows where the
   heater's energy is absorbed. Do not pay for radiative transfer the optical
   thickness does not call for (§15.9.3).
8. **Observers.** A `ConservationRecorder` evaluates the residual, per
   accepted step, once per stage in the inventory form under KenCarp4 (six)
   and Rodas5P (eight, and one more in dual numbers), three times on the
   interpolant otherwise, and twice for the inventories after the step, in a
   workspace of its own: use it for audits, not for production sweeps. Saving
   more times does not change the steps; each saved state costs one residual
   evaluation when `solve` reconstructs the fields. `progress = true` draws a
   progress bar at the cost of one update per accepted step.
9. **Parallelise sweeps** (§15.11) and **keep one Julia session for many solves**
   (§15.13.2).

### 15.13.2 Compilation and precompile workloads

Integrator code is shared across problems with the same solver configuration.
Kernels and colored Jacobians compile for concrete material, boundary,
transport and energy-state types. Changing numerical values within these
types reuses compiled methods; creating a new callable property type can
require compilation.

`src/precompile.jl` exercises representative lines, fixed and moving,
radiation, deactivation, lumped and dusty gas, and both energy formulations.
`test/integration/test_precompile_workloads.jl` executes these workloads.
Separate first-call compilation from warmed timing, and compare complete
solves at matched temperature, pressure and species accuracy. The pressure
error budget and local nonlinear work are part of that comparison.

The workloads are lines; a mesh of two dimensions compiles its integrator with its
linear solve at its first solve and, where it moves gas, its own residual and Jacobian,
the longer the more components and the more material axes its laws distinguish. Alone
on one core, in a fresh process after `using Pyrolysis`, a box of 8 × 6 cells of four
components that moves gas takes about 30 s to its first solve, about 36 s with per-axis
laws and about 38 s with a side held at a prescribed temperature (a line of six cells of
the same material, about 22 s). The Douglas fir section of `examples/douglas_fir_deck.jl`
(fourteen components, §14.3) compiles its first residual for about 11 s and its first
Jacobian for about 24 s with its grain, at any mesh size (§15.13.3); the Douglas fir line
of `examples/07_douglas_fir_cone.jl` takes about 75 s to its first solve over 60 s of
exposure. A mesh of two dimensions that moves with its solid compiles code of its own, for
its state, its closure, its linear solve and the frames that turn with it. Its Jacobian runs
the residual in dual numbers of its own width, the colors shared evenly over the fewest
passes of at most 24: 22 for the 219 colors of the moving Douglas fir section, 19 for the 75
of the fixed one. A session that has solved the fixed section therefore compiles again for
the first solve of the moving one. Later solves of the same types in the same
session reuse that code.

### 15.13.3 Sizing a run of two dimensions

The Douglas fir section with its grain, `douglas_fir_section(nx, ny; grain = true)`
(§14.3: fourteen components, the grain along the section), solved on its fixed mesh
with `DOUGLAS_FIR_SOLVE`'s tolerances, sets the scale of a mesh of two dimensions that
moves gas. The figures below were each measured alone on one performance core of an
Intel Core Ultra 7 155H laptop on AC power under its `performance` profile, with one
Julia thread and one BLAS thread, at `pressure_tolerance = 10` Pa (the default is 1 Pa),
under the default `Rodas5P` and `StructuredUMFPACK()`:

| | 100 × 50 (5,000 cells) | 200 × 100 (2×10⁴ cells) |
|---|---|---|
| unknowns; prototype entries | 75,000; 5.56 million | 300,000; 22.4 million |
| colors | 75, in 4 passes | 75, in 4 passes |
| `setup`, the first of a process; again | 9.2 s; 0.3 to 0.5 s | 10.1 s; 1.4 s |
| the first `residual!`; the first `jacobian!` (their compilation included) | 11.2 s; 23.7 s | 11.2 s; 24.8 s |
| a `residual!`; a `jacobian!` | 0.010 to 0.011 s; 0.28 to 0.33 s | 0.038 to 0.045 s; 1.26 to 1.48 s |
| accepted steps over the first 60 s | 461 | 590 |
| UMFPACK's factors over the first 60 s | 15 to 24 million entries | 86 to 160 million entries |
| the 600 s in a fresh process, `setup` and compilation included | 1,822 s (0.51 h) | 12,071 s (3.35 h) |

A `residual!` and a `jacobian!` allocate nothing. The steps grow with the mesh, and
the time of a step faster still: at 2×10⁴ cells a step of the first 60 s takes 9.05 s
(5,342 s for the 590), most of it the factorizations of the early unions (§11.4.2);
over the 600 s an accepted step takes 6.5 s on average, and 1.07 s at 5,000 cells.
Over the 600 s at 5,000 cells the solve takes 1,666 accepted and 24 rejected steps,
and its union grows 257 times, to 3.09 million of the prototype's 5.56 million
entries, on which UMFPACK's factors hold 18.5 million. At 2×10⁴ cells it takes 1,851
accepted and 23 rejected steps, and its union grows 280 times, to 12.4 million of the
prototype's 22.4 million entries.

**Memory.** Beside the factors, the parts that scale with the cells: the Jacobian cache's
own arrays (its passes' dual numbers, which share one residual vector, and its pattern)
22 kB a cell, counted at 5,000 cells; the residual workspace with its dual buffers about
47 kB a cell; the Jacobian and `W`, which have the prototype's structure, 16 bytes an entry
of it each (0.36 GB each at 2×10⁴ cells); the linear solver's union filter 16 bytes and a
bit an entry of the prototype (its copy of the prototype, and a bit an entry for the union;
0.09 GB at 5,000 cells). UMFPACK's factors take about 10 bytes an
entry (1.1 GB for 108.5 million entries), and those a growth or a factorization
supersedes are freed at once. A snapshot is one state vector, 8 bytes a row, so the
default of one a second over 600 s takes 1.4 GB at 2×10⁴ cells; `integrate` reports a
store above 1 GB before it integrates (§8.12). The process's resident peak over the
600 s is 3.8 GB at 5,000 cells and 7.7 GB at 2×10⁴ cells, of which the first 60 s
already reach 7.4 GB.

**The pressure budget.** On a mesh of two dimensions that moves gas, at the default
budget of 1 Pa, `pressure_tolerance` (§7.5.2) is what sets the step count. On the
section at 20 × 10 over 600 s the default takes 2,131 accepted steps and 10 Pa 1,222,
where at 1 Pa ten times looser or tighter `abstol` and `reltol` take 2,024 and 2,337.
At 100 × 50 the default takes 3,036 accepted steps and runs the 600 s in 3,220 s
(0.89 h), against the 1,822 s at 10 Pa. Keep the default where the pressure field is
itself a result, and loosen it for a long run that asks for the temperatures, the mass
loss and the inventories.

### 15.13.4 Sizing a run whose mesh moves with the solid

The same section built to move with the solid,
`douglas_fir_section(nx, ny; grain = true, fixed = false)`, its bottom held and its sides
open, is solved with `DOUGLAS_FIR_SOLVE`'s tolerances, `use_ale = true` and
`pressure_tolerance = 10.0` (§14.3), under the column closure and the default `Rodas5P` with
the moving mesh's own linear solver, `SplitUMFPACK()` (§8.4):

| | 100 × 50 (5,000 cells) | 200 × 100 (2×10⁴ cells) |
|---|---|---|
| unknowns; prototype entries | 90,302; 16.3 million | 360,602; 66.0 million |
| colors | 219, in 10 passes | 219, in 10 passes |

Beside the fixed section's 15 unknowns a cell the state holds one multiplier a cell and two
positions a node. A cell's rows read up to thirteen cells, those within two faces of it, and
the heights of the twenty-four nodes about them, where the fixed section's read five cells:
the prototype holds about 2.9 times the fixed section's entries. A `jacobian!` runs the
residual ten times in dual numbers of 22 partials, where the fixed section's runs it four
times with 19.

**Steps.** The motion adds few. Over 600 s the moving section takes 1,237 accepted and
71 rejected steps at 20 × 10 cells and 1,396 and 52 at 40 × 20, where the fixed one takes
1,222 and 72, and 1,377 and 50: 1.01 times the attempts at both sizes.

**Memory.** The Jacobian and `W` take 16 bytes an entry of the prototype each: 0.26 GB each
at 100 × 50 and 1.06 GB each at 200 × 100. The default solve's union filter reads the
structure of `W` itself and keeps no copy of it, so that beside the union and the factors it
holds a bit an entry and at most three numbers an unknown: 0.13 MB at 20 × 10, where a copy would add
9.5 MB. A `SplitUMFPACK()` named by the caller keeps the copy, 16 bytes an entry more, and
takes the same steps to the same values. The Jacobian cache's own arrays take 64 kB a cell
and the residual workspace with its dual buffers 57 kB a cell, counted at 20 × 10.

**Saved output times.** Each output time keeps the whole state, 8 bytes an unknown, and one
entry of every series: 2.89 MB at 200 × 100. The section's own `output_times`, one a second,
keep 601 of them over 600 s, 1.74 GB; `output_times = collect(0.0:10.0:600.0)` keeps 61,
0.18 GB, and takes the same steps. `snapshots` keeps the fields at fewer times than the
series, and `snapshot_file` keeps them out of memory (§8.12).

`scripts/timing/douglas_fir_section_run.jl` makes such a run from the command line
(`NX NY T_END PRESSURE_TOLERANCE --moving`, with `--output-every S` for the spacing of its
output times) and prints its counts, the factors' entries and the resident peak as it goes,
the largest tilt, dropped conductance and alternation of its rows, and the largest residual
of its linear solves; with `--unit-costs` it adds the bytes each part of the solve holds and
the time of each part of a step.

---

## 15.14 Where to look next

- The `solve` keywords and what each does: Chapter 8; every keyword and default:
  Chapter 16.
- The solution, its accessors and the conservation audit: Chapter 9; the ledger
  and what it proves: Technical Reference §16.
- Burnout, the band, the correction and the supported envelope: Chapter 10;
  deactivation as implemented: Technical Reference §14.
- The integrator policies, the linear solver, `setup` and `integrate` for custom
  loops, and `Pyrolysis.Internal`: Chapter 11; the time integration, the domain
  test and the colored Jacobian: Technical Reference §15.
- Sweeps and finite-difference sensitivities: Chapters 12 and 13.

The escape hatch for anything not on the curated top-level surface is the
`Pyrolysis.Internal` umbrella (`using Pyrolysis.Internal`), which re-exports
every submodule's public symbols: the residual, the colored Jacobian, the state
layout, the kernels and the closures. Symbols reached that way are not part of
the stable public API and may move between minor releases.

---

# 16. API and Parameter Reference

This chapter is the consolidated reference for the public API of Pyrolysis.jl:
every name `using Pyrolysis` exports, with its signature, keywords and defaults;
the keyword tables of `solve`, `setup` and `integrate`; the fields of the
solution; and the defaults and constants built into the package. Earlier
chapters teach the workflow; this one is the lookup table you return to for the
exact keyword, the default value, or the module a name lives in. Every
signature and default here is read from the source. A name that `using
Pyrolysis` does not bring into scope is marked with the submodule that holds
it, so a copied snippet never raises an `UndefVarError`. For the physics behind
a quantity, follow the Technical Reference pointers.

The whole API assumes four conventions (Technical Reference §2 and §3):

- `z = 0` is the **back face** (boundary tag `:bottom` by default), `z = L` the
  **exposed surface** (tag `:top` by default). Heat enters from the top.
- The fluxes a boundary condition applies are **positive into the domain**. The
  solution reports the mass leaving the sample as a positive outflow
  (`mass_loss_rate`, `boundary_mass_flux`).
- Concentrations are **mass concentrations** `ξ_j` in kg·m⁻³, not mass
  fractions. The solver's states are the component masses per cell
  `m_ij = ξ_j V_i` [kg]; initial conditions and boundary data are given as
  concentrations.
- The heat of reaction is stored **`h > 0` endothermic** (absorbs heat),
  `h < 0` exothermic (Technical Reference §6).

---

## 16.1 What `using Pyrolysis` gives you, and what it does not

The top-level `Pyrolysis` module exports a curated surface of 146 names. The
package is organized in submodules, and most of their names are not
re-exported at the top level. There are three ways to reach a name:

1. **Top-level export**, available after `using Pyrolysis`. This is the stable
   public API; prefer it in production code.
2. **Submodule**, for example `Pyrolysis.Meshes.n_cells`, or imported by name:
   `using Pyrolysis.Meshes: n_cells`.
3. **`Pyrolysis.Internal`**, an umbrella namespace that re-exports every name
   the submodules export, in one place:

   ```julia
   using Pyrolysis            # the curated top-level surface
   using Pyrolysis.Internal   # every name the submodules export
   ```

   A name that two submodules export as different objects is left out of
   `Internal`; reach it through its submodule. Names reached through
   `Internal` are not part of the stable API and may move or change between
   minor releases (Chapter 11, §11.9).

The 146 top-level exports, by group:

| Group | Exports | Section |
|---|---|---|
| Components and materials | `SolidComponent`, `LiquidComponent`, `GaseousComponent`, `Material`, `phase`, `molar_mass`, `is_gas`, `is_solid`, `is_liquid` | 16.2.1, 16.2.5 |
| Gas transport | `LumpedTransfer`, `DustyGas`, `LumpedEndpoint`, `DustyEndpoint` | 16.2.5 |
| Reactions | `Reaction`, `DepletionLimiter`, `VapourPressureLimit` | 16.2.3, 16.2.5 |
| Phase changes | `PhaseChange`, `CASTIsotherm`, `CAST_SPRUCE`, `CAST_BEECH`, `FreeLiquid`, `ActivityFunction`, `WATER_SATURATION`, `equilibrium_vapour_pressure`, `equilibrium_vapour_concentration` | 16.2.7 |
| Mixing | `MixingRule`, `PARALLEL`, `SERIES`, `WEIGHTED`, `BRUGGEMAN`, `CARMAN_KOZENY`, `MixingSpec`, `MaterialMixing` | 16.2.4 |
| Property functions | `ConstantProperty`, `LinearProperty`, `PolynomialProperty`, `SutherlandProperty`, `ArrheniusProperty`, `TableProperty`, `CallableProperty`, `StateDependentProperty`, `PerAxis`, `along_axis` | 16.2.2, 16.2.5 |
| Radiation models | `RadiationModel`, `SURFACE_ABSORPTION`, `RADIATIVE_TRANSFER`, `AngularDistribution`, `Diffuse`, `Collimated`, `Cone` | 16.2.6 |
| Thermal conditions | `AdiabaticBC`, `HeatFluxBC`, `ConvectiveBC`, `RadiativeBC`, `RadiativeFluxBC`, `DirichletThermalBC`, `CombinedThermalBC` | 16.4.1 |
| Mass conditions | `ImpermeableBC`, `MassFluxBC`, `AmbientGasBC`, `GasReservoir`, `MassTransferFilm`, `AnalogyFilm` | 16.4.2 |
| Pressure conditions | `NeumannPressureBC`, `ConvectivePressureBC` | 16.4.3 |
| Condition set, face parameters and pore air | `BoundaryConditionSet`, `thermal_condition`, `mass_condition`, `AtFace`, `background_gas_concentration` | 16.4.5, 16.4.1, 16.4.6 |
| Blowing models and gas data | `AbstractBlowingModel`, `NoBlowing`, `CouetteFilm`, `PropertyRatioFilm`, `PoolingFilm`, `FunctionBlowing`, `GasSpecies`, `NITROGEN`, `AIR`, `OXYGEN`, `ARGON`, `CARBON_DIOXIDE`, `WATER_VAPOUR`, `nasa7_heat_capacity`, `eucken_viscosity`, `fuller_diffusivity`, `BlowingFace`, `blowing_state`, `blowing_ratio`, `blowing_factor` | 16.4.7 |
| Meshes | `uniform_mesh`, `stretched_mesh`, `line_mesh`, `box_mesh`, `cell_mesh`, `annulus_mesh`, `sector_mesh`, `Planar`, `Cylindrical`, `Spherical`, `MeshTopology`, `MeshGeometry` | 16.3 |
| Problem and solve | `PyrolysisProblem`, `Region`, `Contact`, `grain_along`, `rings_about`, `validate_problem`, `solve`, `setup`, `integrate`, `PreparedProblem`, `parameter_sweep` | 16.5.1, 16.7, 16.9 |
| Correction | `NoCorrection`, `EquidistributionCorrection`, `ActivationTime`, `PrescribedCorrection` | 16.11 |
| Integrator and linear solver | `default_policy`, `rodas5p_policy`, `fbdf_policy`, `kencarp4_policy`, `StructuredKLU`, `StructuredUMFPACK`, `SplitUMFPACK` | 16.8 |
| Solution and accessors | `PyrolysisSolution`, `SolverStatistics`, `succeeded`, `completed`, `get_profile`, `interior_events`, `displaced_residue`, `GasDiagnostics`, `get_gas_composition`, `get_boundary_exchange` | 16.5 |
| Snapshots and fields of more dimensions | `SnapshotStore`, `snapshot`, `snapshot_times`, `open_snapshots`, `probe`, `line_profile`, `boundary_distribution`, `contour`, `write_vtk` | 16.5.3, 16.1.2 |
| Conservation | `ConservationRecorder`, `conservation_audit`, `gas_species_audit` | 16.12 |

**Names that are not top-level exports.** The names below are often needed
and live in submodules (all of them are also in `Pyrolysis.Internal`). Import
them by name, for example `using Pyrolysis.Problem: initial_fields`.

| Names | Submodule |
|---|---|
| `initial_fields`, `step_profile`, `linear_profile`, `gaussian_profile`, `tanh_profile`, `held_components` | `Pyrolysis.Problem` |
| `n_cells`, `n_nodes`, `n_faces`, `boundary_tags`, `boundary_faces`, `interior_tags`, `interior_faces`, `axis_faces`, `is_fixed`, `geometry!`, `node_lines`, `corner_fraction`, `row_alternation`, `hoop_stretch` | `Pyrolysis.Meshes` |
| `n_components`, `n_reactions`, `n_phase_changes`, `per_axis`, `conductivity_groups`, `activity`, `sorption_heat`, `R_GAS`, `STEFAN_BOLTZMANN`, `T_REF`, `P_REF`, `T_PROPERTY_MIN`, `T_PROPERTY_MAX`, `RHO_CP_FLOOR`, `Phase` (`SOLID`, `LIQUID`, `GAS`) | `Pyrolysis.Materials` |
| `SolutionExtras`, `ledger_rates`, `live_inventories`, `series_tags` | `Pyrolysis.Outputs` |
| `DeactivationEvent`, `CellDeactivation`, `replay_events!`, `top_live_cell`, `threshold_margin` | `Pyrolysis.Deactivation` |
| `residual!`, `ResidualDefinition`, `ResidualWorkspace`, `NoSources`, `VolumetricSources` | `Pyrolysis.Assembly` |
| `jac_prototype`, `jacobian!`, `jacobian_pattern`, `color_count`, `dense_jacobian`, `missing_entries`, `compare_entries` | `Pyrolysis.ColoredJacobian` |
| `StateLayout`, `state_length`, `mass_index`, `energy_index`, `position_index`, `velocity_index`, `multiplier_index`, `deformation_index`, `radiation_index`, `is_differential`, `mass_matrix` | `Pyrolysis.States` |
| `IntegratorPolicy`, `DomainCheck`, `consistent_state!`, `default_linear_solver`, `DT_AFTER_EVENT`, `CORRECTION_BAND`, `MAX_CONSTRAINT_REJECTIONS`, `FAILURE_MEMORY_GROWTH`, `FAILURE_MEMORY_STEPS` | `Pyrolysis.Integration` |
| `residues`, `vanishes`, `EQUIDISTRIBUTION_TIME`, `ACTIVATION_TIME_FACTOR` | `Pyrolysis.Closures` |
| `moisture_content`, `phase_change_rate`, `phase_change_heat` | `Pyrolysis.Physics` |
| `PhaseChangeKernel`, `phase_change_exchange` | `Pyrolysis.Kernels` |

`to_property` is not exported by any submodule; call it as
`Pyrolysis.Materials.to_property`. Neither are the constants of `solve`'s stops on a
moving mesh and of the split linear solve, read as
`Pyrolysis.Integration.CORNER_FRACTION_LIMIT` and its siblings (§16.13.5, §16.13.6).

### 16.1.1 Submodule map

The package is a layered set of submodules, loaded in the order of the table,
each using only those before it. Everything a submodule exports is reachable as
`Pyrolysis.<Submodule>.X` and is bundled into `Pyrolysis.Internal`.

| Submodule | Owns |
|---|---|
| `Materials` | components, `Material`, `Reaction`, `DepletionLimiter`, the property-function types, the mixing rules, the blowing-model types and gas data, the `RadiationModel` enum, the physical constants |
| `Properties` | the mixture rules (volume fractions, density, skeletal volume) and the effective properties (conductivity, emissivity, absorptivity, absorption, gas transfer, permeability, gas diffusivity) |
| `BoundaryConditions` | the thermal, mass and pressure condition types, `BoundaryConditionSet`, the face-local surface energy balance, the blowing-model evaluation (`BlowingFace`, `blowing_state`), the mass-condition fluxes |
| `Physics` | reaction kinetics, the diffusive gas flux at a face, volume change, the ideal-gas pressure, `background_gas_concentration` |
| `Meshes` | the face-based mesh (`Mesh`, `MeshTopology`, `MeshGeometry`, `geometry!`), the coordinate systems, the line constructors, the meshes of two and three dimensions (`box_mesh`, `cell_mesh`) and the polar meshes (`annulus_mesh`, `sector_mesh`), the columns a mesh declares (`node_lines`), and the axis of a meridian section (`axis_faces`) |
| `States` | the state layout and its index functions, the energy states, the caloric laws, the per-cell reference data and tolerances, the state mapping (`derive!`) |
| `Kernels` | the physics kernels: reactions, conduction, gas transport, radiative transfer, the thermal boundary, the relative fluxes of a correction |
| `Closures` | the mesh motion: the balance rows of a line, the multiplier closure of other meshes, the corrections, the cross-section rows |
| `Assembly` | the residual `residual!(du, u, def, t, ws)`, its definition and buffers, the external sources |
| `Deactivation` | cell deactivation: the threshold test, the merge, the events and their replay |
| `ColoredJacobian` | the sparsity pattern, the coloring, the colored Jacobian, the dense reference |
| `Problem` | `PyrolysisProblem`, the initial fields and profile helpers, `validate_problem` |
| `Outputs` | `PyrolysisSolution`, `SolutionExtras`, `SolverStatistics`, the accessors, the snapshot store, the probes, profiles, distributions and contours, the conservation ledger, recorder and audit |
| `Integration` | `setup`, `integrate`, `solve`, `PreparedProblem`, the integrator policies, `StructuredKLU`, `StructuredUMFPACK`, `SplitUMFPACK`, the domain test, `parameter_sweep` |

### 16.1.2 Extensions

Two package extensions ship. Loading `Plots` (or `RecipesBase`) attaches a plot
recipe for `PyrolysisSolution`:

```julia
using Pyrolysis, Plots
plot(sol)                    # surface temperature, the default kind = :surface_T
plot(sol; kind = :mlr)       # sol.mass_loss_rate against time
plot(sol; kind = :heatmap)   # sol.T over time and cell index
```

Any other `kind` raises an `ArgumentError` naming the three (Chapter 9, §9.6);
`:heatmap` is refused on a mesh of two or three dimensions. Loading `WriteVTK`
attaches the method of `write_vtk`:

```julia
using Pyrolysis, WriteVTK
write_vtk(sol::PyrolysisSolution, path; fields = (:T, :ξ, :m)) -> Vector{String}
```

which writes the snapshots of a solution on a mesh of two or three dimensions as
one `<path>_<k>.vtu` per snapshot `k` (quadrilaterals or hexahedra, cell data on
the snapshot's node positions: `T`, `xi_<component>`, `m_<component>` and
`active`, and with `fields` naming `:P`, `:φ` or `:p` the pore state `P`, `phi` and
`p_<gas>`; field data `coordinates`, the mesh's coordinate system, and
`cross_section`, its measure at the snapshot, which a lateral shrinkage law changes on a
planar mesh of quadrilaterals; a meridian section written flat, `(r, z, 0)`) and a time index
`<path>.pvd`, and returns the paths written. Without
WriteVTK the call raises an error naming the package to load; a line is refused
(§11.6). Linear solvers need no extension: `LinearSolve` is a dependency, and any of its
sparse factorizations is passed to a policy
constructor (§16.8). Sensitivities need none either: they are finite
differences of whole solves (§16.10).

---

## 16.2 Materials, components, and property functions

See Technical Reference §4 (materials and property functions) and §5
(effective properties). Every name in this section is a top-level export unless
stated otherwise.

### 16.2.1 Components

```julia
SolidComponent(name::Symbol; ρ, c, k, ε=.9, absorptivity=nothing,
    α=0., λ=nothing, κ=0., ρ_intrinsic=nothing, φ=nothing,
    validate_properties=true)
LiquidComponent(name::Symbol; ρ, c, k, ε=.95, absorptivity=nothing,
    α=0., λ=nothing, κ=0., ρ_intrinsic=nothing, φ=nothing,
    validate_properties=true)
GaseousComponent(name::Symbol; M, c, k, ε=0., α=0.,
    validate_properties=true)
```

Density is in kg/m³, heat capacity in J/(kg K), conductivity in W/(m K),
molar mass in kg/mol, condensed `λ` in m²/s and permeability in m².
The transport matrix is every solid plus each liquid that declares `λ` or a
nonzero `κ` (`Pyrolysis.Materials.participates_in_transport`); its components
require explicit `λ` for `LumpedTransfer`, and zero is a deliberate closed wall
channel.

Specify either intrinsic density or a pure-phase porosity, with
`ρ_intrinsic=ρ/(1-φ)` for constant bulk density. Every condensed component
holds its bulk volume `ξ/ρ` in the volume-change law and the property weights
and occupies skeletal volume. Gas-bearing initialized and accepted states need
resolved positive pore volume. A gas component has no matrix transport
coefficient and never enters the volume-change law.

Numeric properties become `ConstantProperty`; tuples, callables and explicit
property objects follow the conversion rules in §16.2.2. A solid's or a liquid's
`k`, `κ` and `λ` may also be `PerAxis(a₁, a₂, a₃)`, one value per material axis
(§16.2.2); every other property, and every property of a gas, takes one. The phase predicates
`is_solid`, `is_liquid`, `is_gas`, `phase` and `molar_mass` are exported.

---

### 16.2.2 Property-function types

Every property field takes a number or one of these callable objects. They
implement `p(T)`, and `p(T, ξ)` for the state-dependent one; the Jacobian
differentiates through them by forward-mode automatic differentiation
(Technical Reference §4.5). `PerAxis`, the last row, is not a law of its own but
one law per material axis, accepted by a solid's or a liquid's `k`, `κ` and `λ`
only.

| Type | Constructor | Value `p(T)` |
|---|---|---|
| `ConstantProperty` | `ConstantProperty(value)` | `value` |
| `LinearProperty` | `LinearProperty(a, b)` | `a + b·T` |
| `PolynomialProperty` | `PolynomialProperty((c0, c1, …))` | `evalpoly(T, coeffs)`, lowest order first |
| `ArrheniusProperty` | `ArrheniusProperty(A, E)` | `A·exp(−E/(R_g T))` |
| `TableProperty` | `TableProperty((T1, …), (v1, …))` | linear interpolation; the end values are held outside the table |
| `CallableProperty` | `CallableProperty(f)` | `f(T)` |
| `SutherlandProperty` | `SutherlandProperty(μ_ref, T_ref, S)`; `SutherlandProperty()` is air (`1.716e-5` Pa·s at `273.15` K, `S = 110.4` K) | `μ_ref (T/T_ref)^1.5 (T_ref + S)/(T + S)` |
| `StateDependentProperty` | `StateDependentProperty(f)` | `f(T, ξ)`, `ξ` the concentration tuple (calling it as `p(T)` is an error) |
| `PerAxis` | `PerAxis(a₁, a₂, a₃)`, each entry a number, `(a, b)`, a function or a property object (not a `PerAxis`) | none of its own (calling it is an error): a line along material axis `a` reads entry `a`; on a mesh of two or three dimensions the conduction reads the three entries of `k`, and the gas transport and the gas-bearing boundary those of `κ` and `λ`, each mixed along its axis and taken along each face's normal in the frame of the problem's orientation (`k`, `κ` and `λ` of a solid or liquid only; Chapter 3, §3.3.4, §6.8.5) |

Every type except `ConstantProperty` evaluates its law at `T` clamped to the
property bracket `[200, 3000]` K (`T_PROPERTY_MIN`, `T_PROPERTY_MAX` in
`Pyrolysis.Materials`): inside the bracket the law sees `T` unchanged, outside
it the nearest end, so a trial temperature far from the physical one never
reaches a fitted law's extrapolation. `TableProperty` requires strictly
increasing temperatures (checked at construction). `StateDependentProperty` is
the type for a composition-dependent quantity such as a conversion-dependent heat
of reaction.

```julia
# Conductivity rising with temperature:
char = SolidComponent(:char, ρ = 150, c = 1500, k = LinearProperty(0.10, 1.5e-4))

# Tabulated heat capacity:
cp_tab = TableProperty((300.0, 500.0, 800.0), (1500.0, 1800.0, 2100.0))
virgin = SolidComponent(:virgin, ρ = 530, c = cp_tab, k = 0.12)
```

### 16.2.3 Reactions

`Reaction` is an Arrhenius reaction of one reactant, by construction, into any
number of products. Having one reactant is a modelling limit: a multi-reactant
reaction cannot be written. Components are indices on both sides of the pair or
names on both sides; a reaction given by component names is resolved by
`Material`.

```julia
Reaction(name, reactant => products;
         A, E, h, yields = (1.0,), n = 1.0, T_min = 0.0, T_max = Inf,
         gate_width = 1.0, basis = nothing)
```

`products` is one component or a tuple of any length, with one yield each.

| Keyword | Meaning (symbol) | Units | Default |
|---|---|---|---|
| `A` | pre-exponential factor `A_i` | s⁻¹ | required |
| `E` | activation energy `E_i` | J·mol⁻¹ | required |
| `h` | heat of reaction, **`h > 0` endothermic**; number, `(a, b)` tuple (`a + b·T`) or property object | J per kg of reactant | required |
| `yields` | mass yield of each product, summing to one | – | `(1.0,)` |
| `n` | reaction order, `n ≥ 0`, on the conversion when not 1 | – | `1.0` |
| `basis` | the reference as a fraction of the initial condensed mass, in `(0, 1]`, refused at `n = 1`; `nothing` for the lineage rules | – | `nothing` |
| `T_min`, `T_max` | smooth lower and upper temperature gates | K | `0.0`, `Inf` |
| `gate_width` | width of the tanh gates, positive | K | `1.0` |

The reactant is consumed with mass stoichiometry one; the product yields must
sum to one. The constructor always checks `yields` against the product count, each
yield and the order for non-negativity, and the sum, and raises an `ArgumentError`
on a violation. Use a `StateDependentProperty` for `h` when it depends on
composition. Technical Reference §6 gives the rate law, the gates and the depletion
limiter.

The fields are `name`, `reactant` (an `Int`), `order` (a `Float64`), `products` (a
`(component, yield)` tuple per product), `A`, `E`, `heat`, `T_min`, `T_max`,
`gate_width` and `basis` (`NaN` when none was given).

```julia
# endothermic charring: virgin -> 0.2 char + 0.8 gas
rxn = Reaction(:charring, :virgin => (:char, :gas);
               A = 1e15, E = 200e3, h = 500e3, yields = (0.2, 0.8),
               T_min = 473.0, T_max = 1273.0)

# exothermic step (negative h releases heat)
rxn2 = Reaction(:char_oxidation, 1 => 2; A = 1e10, E = 160e3, h = -25e6)
```

Reactions are passed to `Material` as a tuple.

### 16.2.4 Mixing rules: `MixingRule`, `MixingSpec`, `MaterialMixing`

The effective conductivity `k`, gas-transfer coefficient `λ` and permeability
`κ` are each mixed by their own rule (Technical Reference §5):

```julia
@enum MixingRule PARALLEL SERIES WEIGHTED BRUGGEMAN CARMAN_KOZENY
```

| Value | Formula and use |
|---|---|
| `PARALLEL` | `k = Σ v_j k_j` (upper bound) |
| `SERIES` | `1/k = Σ v_j/k_j` (lower bound) |
| `WEIGHTED` | `k = β k_parallel + (1 − β) k_series` |
| `BRUGGEMAN` | effective-medium theory; the `k` channel only |
| `CARMAN_KOZENY` | porosity-based permeability `κ = min(ℓ² φ³/(180 (1 − φ)²), ℓ²)`; the `κ` channel only |

`MixingSpec` bundles a rule with its weight and, for Carman–Kozeny, the length:

```julia
MixingSpec(rule::MixingRule, β::Real = 0.5; length_scale::Real = NaN)
```

`β` lies in `[0, 1]`. `CARMAN_KOZENY` requires a positive `length_scale`, the
characteristic pore or particle size `ℓ` in metres, given as the keyword.
`MaterialMixing` holds the mixing rules of a `Material`, in the fields `k`, `λ` and
`κ`; each channel takes a `MixingSpec` or a bare `MixingRule` (then `β = 0.5`):

```julia
MaterialMixing(; k = MixingSpec(WEIGHTED, 0.5),
                 λ = MixingSpec(PARALLEL, 0.5),
                 κ = MixingSpec(WEIGHTED, 0.5))
```

```julia
mixing = MaterialMixing(
    k = MixingSpec(WEIGHTED, 0.6),
    λ = PARALLEL,                                  # bare rule: β = 0.5
    κ = MixingSpec(CARMAN_KOZENY; length_scale = 5e-5),
)
```

### 16.2.5 `Material` and `DepletionLimiter`

```julia
Material(; name::Symbol,
           components::Tuple,
           reactions::Tuple = (),
           phase_changes::Tuple = (),
           mixing = MaterialMixing(),
           lateral_shrinkage_law = nothing,
           depletion_limiter = DepletionLimiter(),
           gas_viscosity = SutherlandProperty(),
           gas_transport = LumpedTransfer())
```

| Keyword | Meaning | Default |
|---|---|---|
| `name` | material identifier | required |
| `components` | tuple of components; the order defines the index `j` | required |
| `reactions` | tuple of `Reaction`s (names resolved here) | `()` |
| `phase_changes` | tuple of `PhaseChange`s, at most one per liquid (names resolved here, §16.2.7) | `()` |
| `mixing` | the `MaterialMixing`, with fields `k`, `λ`, `κ` | `MaterialMixing()` |
| `lateral_shrinkage_law` | `χ̄ ↦ A/A₀`, a function of the mean conversion of the whole mesh, `Σ G_i/Σ M_i` (§16.3.3); `nothing` keeps the cross section fixed | `nothing` |
| `depletion_limiter` | the limiter applied to every reaction rate of the material | `DepletionLimiter()` |
| `gas_transport` | declared pore-gas model and endpoint domain | `LumpedTransfer()` for gas-bearing materials |
| `gas_viscosity` | pore-gas viscosity `μ(T)` [Pa·s] in the Darcy mobility `κ/μ` (both gas models); number or property, positive and finite at sample temperatures from 200 to 1800 K | `SutherlandProperty()` (air) |

A `lateral_shrinkage_law` adds the variable cross section: the
conversion-history pair and the area with its lateral rate join the state.
It needs `use_ale = true` and a planar line, or a mesh of quadrilaterals under the
column closure whose columns run along a coordinate axis, on a meridian section along
the axis of revolution; `setup` refuses it otherwise (§16.6; Technical Reference §10).
On a planar section the depth and the lateral extent each follow `√(A/A₀)`, and on a
meridian section the radii do. The law must be positive and
finite on `[−0.001, 1.001]` and equal one at zero conversion, for example
`χ̄ -> 1 - 0.3χ̄` for 30 % lateral shrinkage at full conversion.

```julia
along_axis(material, axis) -> Material
```

returns `material` along the material axis `axis` (`1`, `2` or `3`): every `PerAxis`
property replaced by its entry along it, every other part as it is; a material without
per-axis properties is returned itself (`Pyrolysis.Materials.per_axis(material)` says
whether it has one). `setup`, `validate_problem` and `solve` use the material along
the axis the problem's line declares (`material_axis`, §16.3.1), and on a mesh of two
or three dimensions the material along the first axis of the problem's `orientation`,
the conduction, gas transport and thermal boundary kernels reading the conductivity,
the permeability and the gas transfer coefficient along each axis (§6.8.5) and the
transport domain read as well along each axis in the mesh's directions whose
transport-matrix membership differs from the first's (§3.3.4). They refuse
a material with a per-axis property on a line that declares none and on a mesh of more
dimensions whose problem gives no orientation.
`Pyrolysis.Materials.conductivity_groups(axes)`, `axes` the material along each of its
three axes (`ntuple(a -> along_axis(material, a), 3)`), groups the axes by
conductivity law: two axes share a group where every component has the same law along
both, compared with `===` (§6.8.5). `Pyrolysis.Materials.transport_groups(axes)` groups
them by gas transport law in the same way: two axes share a group where every condensed
component has the same permeability law and the same gas transfer coefficient law along
both.

```julia
pmma = Material(
    name = :PMMA,
    components = (
        SolidComponent(:virgin, ρ = 1190, φ=.3, c = 1420, k = 0.21, ε = 0.86, λ = 1e-6),
        GaseousComponent(:MMA, M = 0.100, c = 1500, k = 0.02,),
    ),
    reactions = (
        Reaction(:decomposition, :virgin => :MMA; A = 8.5e12, E = 188e3, h = 870e3),
    ),
    mixing = MaterialMixing(k = MixingSpec(WEIGHTED, 0.5)),
)
```

```julia
DepletionLimiter(; threshold = 1.0, join = 1.0, base_scale = 1e-8, enabled = true,
                 conversion_threshold = 1e-3, conversion_base = 1e-8)
```

The depletion limiter multiplies each reactant's rate by a factor that is
exactly zero at and below zero mass and rises to one above its threshold,
`threshold` [kg·m⁻³] on the concentration at first order and the dimensionless
`conversion_threshold` on the conversion at any other order: a cubic onset from
zero up to `join` times the threshold, joined with value and slope to `tanh`
above. The rate is `C¹` through zero for every reaction order, so an absent or
negative trial mass is never consumed. The order's power is taken of a softplus
that equals its argument to within `base_scale` [kg·m⁻³] or `conversion_base`.
`threshold`, `join`, `base_scale`, `conversion_threshold` and `conversion_base` must
be positive. With `enabled = false` the factor is one and
only the finite power base remains, so a zero-order reaction then runs at its
full rate at any concentration (Chapter 4, §4.10; Technical Reference §6).

> Pyrolysis.jl has no copy-with-overrides constructor: to vary a parameter (in a
> sweep, for example), rebuild the `Material` and the `PyrolysisProblem` from
> their parts (§16.9).

### 16.2.6 The `RadiationModel` enum

```julia
@enum RadiationModel SURFACE_ABSORPTION RADIATIVE_TRANSFER

abstract type AngularDistribution end
Diffuse()                                  # the default distribution
Collimated()
Cone(θ₁, θ₂; directions = 3)               # radians, 0 ≤ θ₁ < θ₂ ≤ π/2, cos θ₂ < cos θ₁
```

| Value | Behaviour |
|---|---|
| `SURFACE_ABSORPTION` | the default: the absorbed incident flux `a·q` of a `RadiativeFluxBC` and the exchange of a `RadiativeBC` enter the surface energy balance (an opaque material); the component absorption coefficients are not read |
| `RADIATIVE_TRANSFER` | gray two-stream radiative transfer through the solid: every cell absorbs and emits at the components' `α`, the two hemispherical fluxes of every face (and one beam per direction of a collimated or cone heater) join the state as algebraic rows, and the radiative conditions contribute nothing to the surface balance; a planar line only |

| Distribution | How a `RadiativeFluxBC` arrives under `RADIATIVE_TRANSFER` |
|---|---|
| `Diffuse()` | equally from every direction of the hemisphere; crosses the exposed face at the cell's `ε_eff` and takes no `absorptivity` |
| `Collimated()` | one beam along the face normal, entering at the `absorptivity` (or the cell's `a_eff`) |
| `Cone(θ₁, θ₂; directions)` | uniform intensity between the polar angles `θ₁ < θ₂`, carried as `directions` beams at the Gauss–Legendre nodes of the direction cosine |

The model is chosen by `solve`'s `radiation_model` keyword (§16.7; Chapter 8,
§8.8); the distribution by `RadiativeFluxBC`'s `distribution` keyword, read under
`RADIATIVE_TRANSFER` only. The convection (`ConvectiveBC`) loss applies at the face
under every model.

### 16.2.7 Phase changes

```julia
PhaseChange(name, liquid => vapour; activity, sorbents,
            saturation = WATER_SATURATION, latent_heat = 2.4417e6,
            exchange_rate = 1e3)
```

A two-way phase change of a liquid component into its vapour toward sorption
equilibrium (§4.14; Technical Reference §6.7). Components are names or indices, resolved
by `Material`.

| Keyword | Meaning | Units | Default |
|---|---|---|---|
| `activity` | the activity law `a(X, T)`: `CASTIsotherm`, `CAST_SPRUCE`, `CAST_BEECH`, `FreeLiquid()` or `ActivityFunction(f)` | – | required |
| `sorbents` | the sorbing solids, names or indices (weight one) or `name => weight` pairs | – | required |
| `saturation` | the liquid's saturation pressure as a function of `T`, anything `to_property` takes | Pa | `WATER_SATURATION` |
| `latent_heat` | the latent heat at 298.15 K | J·kg⁻¹ | `2.4417e6` |
| `exchange_rate` | `K`, the inverse relaxation time of the pore vapour | s⁻¹ | `1e3` |

| Activity law | Form | Keywords (defaults) |
|---|---|---|
| `CASTIsotherm(β₁, …, β₆)` | the CAST isotherm of Dietenberger, Glass and Boardman (2024), times `X/(abs(X) + X0)`, capped at one | `δ = 0.01`, `X0 = 1e-4` |
| `CAST_SPRUCE`, `CAST_BEECH` | the fitted softwood and hardwood sets, `β = (304.2, 1661, 3.520, 0.3895, 2.886, 0.2006)` and `(46.33, 777.6, 2.028, 0.2210, 1.725, 0.3664)` | – |
| `FreeLiquid()` | `X/(abs(X) + X0)`: a liquid the solid does not hold; no cap, no heat of sorption | `X0 = 1e-4` |
| `ActivityFunction(f)` | a measured `f(X, T)`, times `X/(abs(X) + X0)`, capped at one; its heat of sorption by forward differentiation in `T` | `δ = 0.01`, `X0 = 1e-4` |

`WATER_SATURATION(T)` is the saturation pressure of water in Pa, the IAPWS-95
vapour-pressure equation held in `[255, 640]` K (101 418 Pa at 373.15 K).

```julia
equilibrium_vapour_pressure(material, ξ, T; phase_change = 1)        # p_eq [Pa]
equilibrium_vapour_concentration(material, ξ, T; phase_change = 1)   # ξ_v [kg/m³]
```

give the vapour in equilibrium with the liquid of a material's phase change (its index
or name) at the condensed composition `ξ` and temperature `T`; they read the condensed
entries of `ξ` only, for the equilibrium start (§4.14.3). Methods of the same functions
take the law objects and scalars, `equilibrium_vapour_pressure(activity, saturation, X, T)`.
The submodules export the rest: `activity(law, X, T)` and `sorption_heat(law, X, T, M)`
(`Pyrolysis.Materials`), `moisture_content`, `phase_change_rate` and `phase_change_heat`
(`Pyrolysis.Physics`), and `PhaseChangeKernel` and `phase_change_exchange`
(`Pyrolysis.Kernels`).

---

## 16.3 Meshes and geometry

See Chapter 6 and Technical Reference §13. The mesh constructors and the
coordinate systems are top-level exports; the mesh's own functions are in
`Pyrolysis.Meshes`.

### 16.3.1 Mesh constructors

```julia
uniform_mesh(L::Real, n_cells::Integer; options...)

stretched_mesh(L::Real, n_cells::Integer, stretch::Real;
               stretch_from = :top, options...)

line_mesh(x::AbstractVector{<:Real}; coordinates = Planar(), cross_section = <default>,
          bottom = :bottom, top = :top, fixed = false, lagrangian = Int[],
          material_axis = nothing)

box_mesh(node_coordinates...; transform = identity, coordinates = Planar(),
         cross_section = <default>, pinned = nothing, fixed = false, lagrangian = Int[],
         columns = nothing)

cell_mesh(positions, cells; tag, coordinates = Planar(), cross_section = <default>,
          pinned = nothing, fixed = false, lagrangian = Int[], columns = nothing)

annulus_mesh(r, n_θ; cross_section = <default>, pinned = nothing, fixed = false,
             lagrangian = Int[])

sector_mesh(r, θ; cross_section = <default>, pinned = nothing, fixed = false,
            lagrangian = Int[])
```

The `options` of `uniform_mesh` and `stretched_mesh` are `line_mesh`'s keywords.

| Argument or keyword | Meaning | Default |
|---|---|---|
| `L` | domain thickness, or outer radius in cylindrical and spherical coordinates [m] | required |
| `n_cells` | number of cells, at least one | required |
| `stretch` | ratio of successive cell sizes away from the `stretch_from` boundary, `≥ 1` (1 is uniform; a smaller value is refused) | required |
| `stretch_from` | `:top` (finest cell at the exposed surface) or `:bottom` (finest at the back) | `:top` |
| `x` | node positions, finite and strictly increasing [m], non-negative radii in cylindrical and spherical coordinates | required |
| `node_coordinates` (`box_mesh`) | two or three vectors of strictly increasing node coordinates [m]: `x`, `y` (and `z`); `r` and `z` on a meridian section, from `r = 0` for a solid cylinder | required |
| `transform` (`box_mesh`) | a map `x::SVector -> SVector` applied to every node | `identity` |
| `positions`, `cells`, `tag` (`cell_mesh`) | the node positions (`SVector{D}` each); per cell its `2^D` node ids in the tensor order of `[0, 1]^D`; `tag(i, k, s)`, the tag of side `s ∈ (0, 1)` of axis `k` of cell `i` | required |
| `r` (`annulus_mesh`, `sector_mesh`) | strictly increasing radii, the first positive [m] | required |
| `n_θ` (`annulus_mesh`) | the number of cells around, at least 3 | required |
| `θ` (`sector_mesh`) | strictly increasing node angles [rad], spanning less than a full turn | required |
| `coordinates` | on a line `Planar()`, `Cylindrical()` or `Spherical()`, positions radii in the last two; on a mesh of quadrilaterals `Planar()` or `Cylindrical()`, the meridian section of a body of revolution with positions `(r, z)`, `r ≥ 0`; on hexahedra `Planar()`; the polar meshes are planar and take no `coordinates` | `Planar()` |
| `cross_section` | the cross-section measure `A₀` (§6.4.1): on a line the face area of a planar column [m²], the axial length of a cylinder [m], the solid angle of a sphere; the depth of a planar mesh of quadrilaterals [m]; the wedge angle of a meridian section [rad], in `(0, 2π]`; `1` for hexahedra | `1.0`, `1.0`, `4π` on a line; `1.0` planar 2D; `2π` meridian; `1.0` hexahedra |
| `bottom`, `top` | the tags of the first and last faces, two different symbols other than `:interior` | `:bottom`, `:top` |
| `pinned` (`box_mesh`, `cell_mesh`, `annulus_mesh`, `sector_mesh`) | the tags whose faces' nodes are pinned; `nothing` pins on a box the side its columns start from, `:bottom` where they run along the last axis or the box has none, and no node where that side is the axis `r = 0`; on a `cell_mesh` the faces tagged `:bottom` where the mesh has that tag, and no node otherwise; on a polar mesh no node | `nothing` |
| `columns` (`box_mesh`, `cell_mesh`) | the lines of nodes the solid moves along (§6.8.1). `cell_mesh`: a coordinate axis `k`, one direction per node (a nonzero vector, normalised), or `nothing` for a mesh without columns; lines that are not straight columns are refused. `box_mesh`: the axis `k` of the box the columns run along, `nothing` its last; under a `transform` a node's direction is the chord between its neighbours on its line, and a `transform` that bends the lines leaves the box without columns, or is refused where `columns = k` asked for them. A `sector_mesh` declares its rays, unless a cell spans a half turn, and an `annulus_mesh` declares none | `nothing` |
| `fixed` | pin every node | `false` |
| `lagrangian` | the nodes that always move with the solid | `Int[]` |
| `material_axis` | the material axis the line runs along, `1`, `2` or `3`, read by per-axis properties (§16.2.2); the meshes of more dimensions declare none | `nothing` |

Each line constructor returns a `Mesh{1}` (type `Pyrolysis.Meshes.Mesh`) with two
fields: `topology`, a `MeshTopology`, and `positions`, the node positions (one
`SVector{1}` per node). Cell 1 lies at the back; the first face carries the
tag `bottom` and the last face the tag `top` (`:bottom` and `:top` by
default); the back node is pinned. No tag is required of a mesh: the boundary
conditions are keyed by the tags it has (§16.4.5).
A mesh holds no component count and no initial state: `setup` evaluates the
problem's `T_initial` and `ξ_initial` at the cell centres (§16.4.6). `solve`
never modifies the mesh, so one mesh can serve many problems.

```julia
mesh    = uniform_mesh(0.01, 100)                            # 1 cm, 100 cells
meshst  = stretched_mesh(0.02, 80, 1.03; stretch_from = :top)
rod     = uniform_mesh(0.005, 40; coordinates = Cylindrical())  # radius 5 mm
layered = line_mesh([0.0, 0.002, 0.004, 0.006, 0.007, 0.008])
sample  = uniform_mesh(0.01, 50; cross_section = 0.01)        # a 100 cm² face
slab    = box_mesh(range(0.0, 0.02; length = 21), range(0.0, 0.01; length = 11))  # 1 m deep
cyl     = box_mesh(range(0.0, 0.02; length = 11), range(0.0, 0.04; length = 21);
                   coordinates = Cylindrical())               # a solid cylinder, r–z
radial  = box_mesh(range(0.0, 0.02; length = 11), range(0.0, 0.04; length = 21);
                   coordinates = Cylindrical(), columns = 1)  # one that moves along its radius
ring    = annulus_mesh(range(0.005, 0.05; length = 9), 48)    # 8 rings of 48 cells
fan     = sector_mesh(range(0.01, 0.05; length = 9), range(0.0, π / 2; length = 13))
```

### 16.3.2 Mesh types and accessors

| Name | What it is |
|---|---|
| `Planar`, `Cylindrical`, `Spherical` | the coordinate systems, constructed without arguments |
| `MeshTopology` | the immutable connectivity: fields `coordinates`, `faces`, `cells`, `n_nodes`, `boundary_tags` (tag → face ids), `pinned` (nodes at rest), `lagrangian` (nodes that always move with the solid), `cross_section`, `reference_length` (the shortest edge at the positions the mesh was built with, on a line the smallest node distance, on hexahedra the square root of the smallest face area: it sizes the floors that keep the metric of a collapsed face or cell finite), `material_axis` and `columns` (the direction of the columns a mesh of two or three dimensions declares: the coordinate axis `k` where every one runs along it, one unit vector per node otherwise, `nothing` where it declares none and on a line) |
| `MeshGeometry` | the metrics at one set of node positions: `node_position`, `face_area`, `face_normal`, `face_center`, `face_sweep`, `cell_volume`, `cell_center`, `cell_node_volume`; built empty by `MeshGeometry{T}(topology)` and filled by `Pyrolysis.Meshes.geometry!(g, x, cross_section, topology)`, its only writer |

The accessors take the topology (`mesh.topology`) and live in
`Pyrolysis.Meshes`: `n_cells`, `n_nodes`, `n_faces`, `boundary_tags` (sorted),
`boundary_faces(topology, tag)` (an `ArgumentError` for an unknown tag),
`interior_tags` (the tags of interior faces other than `:interior`, sorted: the
interfaces of a problem with regions, §16.5.1), `interior_faces(topology, tag)`
(the interior faces carrying `tag`, in order) and `is_fixed` (every node pinned). The cell centres and volumes at the reference
positions are `cell_centers(mesh)` and `cell_volumes(mesh)` of
`Pyrolysis.Problem` (imported by name; they are not exported). On a mesh that declares
its columns, `node_lines(topology, positions; at_rest = nothing)` returns
`(; lines, tags, cells)`: the node ids of every line of nodes in order along its column,
the boundary tags at its two ends, and the cells of every column.

```julia
using Pyrolysis.Meshes: n_cells, n_nodes, boundary_faces, MeshGeometry, geometry!

topo = mesh.topology
n_cells(topo), n_nodes(topo)          # (100, 101)
boundary_faces(topo, :top)            # [101], the face at z = L
g = MeshGeometry{Float64}(topo)
geometry!(g, first.(mesh.positions), topo.cross_section, topo)
g.cell_volume                         # V_i [m³]
```

`box_mesh` and `cell_mesh` build meshes of quadrilaterals and hexahedra, and
`annulus_mesh` and `sector_mesh` polar meshes of quadrilaterals, every cell valid
(the Jacobian of its map positive at each corner). Their cross-section measure is
the depth of a planar mesh of quadrilaterals (1 m by default), the wedge angle of
a meridian section (`coordinates = Cylindrical()`, the full turn by default, its
faces on `r = 0` tagged `:axis` and listed by `Pyrolysis.Meshes.axis_faces`) and 1
for hexahedra, and their extensive outputs are those of the measure (§6.4.2).
A `box_mesh` and a `sector_mesh` declare columns, the straight lines of nodes the solid
moves along (`columns`, §16.3.1); a full ring is run as a sector between two symmetry
planes where it is to have them.

On a fixed mesh `solve` runs conduction, reactions, phase changes and gas transport, the
last where the mesh is aligned with the transport to 1° (§9.3), a material's properties
per axis read in the frame of the problem's `orientation`. A mesh moves with the solid
under the column closure (`closure = :column`, the default on a mesh of quadrilaterals
that declares its columns), every node keeping to its column, or under the potential
closure (`:potential`, the default on every other), between slip walls; or it moves with a
prescribed mesh velocity. Conduction, reactions and phase changes run on a mesh that moves
with the solid, and conduction alone under a prescribed velocity. Gas transport, an `orientation`
and a lateral shrinkage law run on a moving mesh of quadrilaterals under the column
closure alone, and are refused under the other two and on moving hexahedra; a material
whose gas cannot move runs on every moving mesh. In-depth radiation, the equidistribution
correction, deactivation and an interface with a finite contact conductance or a seal are a
line's, refused on these meshes, and a pooling film is refused on them where they move
(§16.6).

The verification cases of a moving mesh of quadrilaterals are V-CPL-07 and V-CPL-08 (a
section of columns against its moving line, under a lateral shrinkage law too, and with
gas), V-MMS-07 (manufactured solutions on a moving meridian section) and V-GT-14 (Darcy
flow through a shrunk slab); those of gas on a fixed one are V-GT-10 to V-GT-13.
Hexahedral meshes run with one verification case, the steady conduction of V-HC-13
(Chapter 6, §6.8). The component count of a material is `n_components(material)`
(`Pyrolysis.Materials`).

### 16.3.3 The state vector

Most users never index the raw state: `solve` returns named fields (§16.5). For
a custom loop or a callback that reads the integrator's state, the state is a
sequence of node and cell blocks, on a line node 1, cell 1, node 2, …, cell `n`,
node `n + 1`, so the Jacobian is banded:

| Block | Holds | Present when |
|---|---|---|
| node `k` | position `x_k` [m], `D` components | moving mesh (`use_ale = true`) |
| node `k` | velocity `w_k` [m/s], `D` components | moving line, and a mesh of two or three dimensions under a prescribed mesh velocity |
| node `k` | the radiative fluxes of the face at the node: `I⁻_k`, `I⁺_k`, then one beam per heater direction [W/m²] | `radiation_model = RADIATIVE_TRANSFER` |
| cell `i` | masses `m_i1 … m_i,NC` [kg] and the energy state (`T_i` [K], or `H_i` [J] under `energy_state = :enthalpy`) | always |
| cell `i` | conversion-history pair `G_i`, `M_i` [kg] | variable cross section, or `setup`'s `history = true` on two or three dimensions |
| cell `i` | the deformation gradient `F_i`, `D × D` entries column by column | `setup`'s `deformation = true`, a moving mesh of two or three dimensions |
| cell `i` | the closure's multiplier `φ_i` [m²/s] | moving mesh of two or three dimensions under the column or the potential closure |
| global | the cross-section area `A`, in the units of the mesh's measure (m² on a line, m on a planar section, rad on a meridian one), and the lateral strain rate `θ_A` [1/s] | variable cross section |

On a section `A/A₀` is the law's ratio, and the depth of a planar section is
`A₀ √(A/A₀)`; a meridian section keeps its wedge angle and its radii follow the law.
The node velocities, the multipliers, the radiative face fluxes, `A` and `θ_A`
are algebraic rows; the others are differential. Read a raw state only through the index functions
of `Pyrolysis.States` on the layout of a set-up problem, `cp.def.layout`
(`state_length`, `mass_index(layout, i, j)`, `energy_index(layout, i)`,
`position_index(layout, k[, axis])`, `velocity_index(layout, k[, axis])`,
`multiplier_index(layout, i)`,
`radiation_index(layout, f, k)`, `history_index(layout, i, a)`,
`deformation_index(layout, i, a, b)`,
`area_index(layout)`, `lateral_rate_index(layout)`, `is_differential(layout)`,
`mass_matrix(layout)`). Chapter 6 (§6.6), Chapter 11 (§11.9.2) and Technical
Reference §15.1 describe the layout.

---

## 16.4 Boundary and initial conditions

See Chapter 5 and Technical Reference §12. Every condition type in this section
and `BoundaryConditionSet` are top-level exports.

### 16.4.1 Thermal conditions

| Type | Constructor | Flux `q_BC` (positive into the domain) |
|---|---|---|
| `AdiabaticBC` | `AdiabaticBC()` | `0` |
| `HeatFluxBC` | `HeatFluxBC(flux)`, a number or `t -> q` | `flux` |
| `ConvectiveBC` | `ConvectiveBC(; h, T_inf, blowing = NoBlowing())` | `R_b h (T_∞ − T_s)`, `R_b` the blowing model's ratio (one without outflow) |
| `RadiativeBC` | `RadiativeBC(; ε = nothing, T_inf, F = 1.0)` | `ε σ (F T_∞⁴ − T_s⁴)`, `F` the view factor to the surroundings (irradiation only); `ε = nothing` is the exposed cell's effective emissivity |
| `RadiativeFluxBC` | `RadiativeFluxBC(flux; absorptivity = nothing, distribution = Diffuse())` | `a q(t)`, incident external radiation; `absorptivity = nothing` is the exposed cell's effective absorptivity; `distribution` (`Diffuse()`, `Collimated()`, `Cone(θ₁, θ₂)`) is read under `RADIATIVE_TRANSFER` |
| `DirichletThermalBC` | `DirichletThermalBC(T)`, a number or `t -> T` | holds `T_s = T` |
| `CombinedThermalBC` | `bc1 + bc2 + …` | the sum of its members |

Notes:

- `h`, `T_inf`, `F`, `flux`, `absorptivity` and `DirichletThermalBC`'s `T` take
  a number, a function of `t`, or `AtFace(f)` with `f(x, t)` a function of the
  face centre `x` (a number on a line, an `SVector` on a mesh of more
  dimensions) and the time (Chapter 5, §5.9); `RadiativeBC`'s `ε` takes a number,
  a function of the surface temperature, or an `AtFace`. A constant value is
  always checked: `h ≥ 0`, `T_inf > 0`, and `ε`, `F` and `absorptivity` in
  `[0, 1]`.
- `blowing` is a blowing model (§16.4.7) that reduces `h` with the outward gas
  flux at the face.
- The effective absorptivity is the composition-weighted mean of the
  components' `absorptivity` where set and their emissivity otherwise
  (Kirchhoff), so with no component absorptivity it equals the effective
  emissivity.
- How a `RadiativeFluxBC` and a `RadiativeBC` act depends on `radiation_model`: under
  `SURFACE_ABSORPTION` the absorbed flux `a q` and the exchange `ε σ (F T_∞⁴ − T_s⁴)`
  enter the surface balance; under `RADIATIVE_TRANSFER` both contribute zero to the
  surface balance and feed the radiation rows instead: a diffuse flux and the
  surroundings' `F σ T_∞⁴` cross the face at the cell's `ε_eff`, a collimated or cone
  flux enters as beams at `a`. The radiation enters the line at one end: the one whose
  condition carries beams, otherwise the one end whose condition radiates, and with both
  ends radiating diffusely the line's last face. Radiative
  transfer refuses a `RadiativeBC` with its own `ε`, a diffuse `RadiativeFluxBC` with
  its own `absorptivity` or on a material where a component sets one, beams on both
  ends, a line neither of whose ends radiates, and with deactivation an entry at the
  line's first face (Chapter 5, §5.6).
- An adiabatic face, a `HeatFluxBC` alone, or a `DirichletThermalBC` alone, is
  applied in closed form. Any other condition sets the surface temperature `T_s` by a Newton
  solve of the surface energy balance `q_BC(T_s) = k_eff (T_s − T_cell)/d`
  (tolerance `1e-10`, at most 50 iterations, the condition evaluated at the
  iterate smoothly clamped into `[200, 3000]` K); inside a combination a
  `DirichletThermalBC` enters as a conductance of `1e8` W·m⁻²·K⁻¹ to `T`
  (Chapter 5, §5.4; Technical Reference §12.2). The flux of a time-dependent
  condition is evaluated at every right-hand-side evaluation.
- Combine conditions with `+`:
  `RadiativeFluxBC(50e3) + RadiativeBC(T_inf = 300.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)`,
  which runs under either radiation model.

### 16.4.2 Mass and reservoir conditions

| Type | Construction | Meaning |
|---|---|---|
| `ImpermeableBC` | `ImpermeableBC()` | zero species flow |
| `GasReservoir` | `GasReservoir(P=...,T=...,mole_fractions=(air=1.,))` | complete external ideal-gas state |
| `AmbientGasBC` | `AmbientGasBC(reservoir;film=AnalogyFilm())` | pore/reservoir exchange in either direction through a mass film |
| `AnalogyFilm` | `AnalogyFilm(;Le=1.)` | the default film: conductance from the face's `ConvectiveBC` by the heat–mass analogy, or on a `PoolingFilm` face that model's molar film |
| `MassTransferFilm` | `MassTransferFilm(g)` | explicit isobaric common-diffusivity conductance [kg/(m² s)] |
| `MassFluxBC` | `MassFluxBC(fluxes=(air=-1e-4,),inflow_temperature=(air=300.,))` | prescribed outward species flux and incoming energy |

Mass conditions are complete closures and do not add with `+`; each boundary tag takes
one, on a mesh of two or three dimensions any tag as on a line (a meridian section's
`:axis` none). Reservoir fractions are normalized named gas fractions; explicit vacuum
may omit them.
`GasReservoir`'s `P`, `T` and `mole_fractions`, a `MassTransferFilm`'s
conductance and the entries of `MassFluxBC`'s `fluxes` and `inflow_temperature`
take a number (a named tuple for `mole_fractions`), a function of `t`, or an
`AtFace` (one `AtFace` returning the whole named tuple of mole fractions);
`validate_problem` and `setup` check a condition with `AtFace` parameters at
each face of its tag, at the start of the time span. A film conductance given as
`AtFace` depends on the face and the time in place of the surface temperature.

---

### 16.4.3 Pressure conditions

| Type | Construction | Meaning |
|---|---|---|
| `ConvectivePressureBC` | `ConvectivePressureBC(reservoir;resistance=...,flow=:mass,film=AnalogyFilm())` | pressure drop proportional to selected flow |

The hydraulic flow selector is `:darcy_velocity` or `:mass`. Resistance units
match that selector; the resistance is finite, nonnegative, and a constant, a
law of the surface temperature, or an `AtFace` of the face position and time.
`NeumannPressureBC`'s `gradient`, `T` and `mole_fractions` take a number, a
function of `t` or an `AtFace`. These conditions work with either material
gas model, on any boundary tag. On a face whose permeability along its normal is very
large (`1e-10` m²) the surface solve under a `ConvectivePressureBC` stalls above its
tolerance (§15.10).

---

### 16.4.4 Mesh motion

There are no mesh-motion conditions. With `use_ale = true` the pinned back node
of a line stays at rest and every other node moves with the solid velocity plus a
correction, `w = v_s + c`, the velocities being algebraic rows of the state
(§16.7; Chapter 8, §8.7; Technical Reference §11). On a mesh of two or three
dimensions `closure` chooses how the nodes follow the cells' volume changes (§16.6),
and these hold them:

| Hold | What it holds at zero | Under |
|---|---|---|
| the mesh's `pinned` tags | their nodes' velocity | `:column`, `:potential` |
| `slip`, `tag => k` | velocity component `k` of the tag's nodes | `:column`, `:potential` |
| `slip`, `tag => :normal` | the component along the normal every face of the tag shares, a plane wall at any angle | `:column`, `:potential` |
| a symmetry tag of the condition set | its nodes' component along its normal, without a `slip` entry: a plane at any angle under a closure, one normal to a coordinate axis under a prescribed mesh velocity | `:column`, `:potential`, a prescribed mesh velocity |
| the axis of a meridian section | its nodes' radial component | `:column`, `:potential`, a prescribed mesh velocity |

Under the column closure every node moves along its column alone, and every line of nodes
along the columns has one node at rest, at one of its ends, by a pinned tag, a symmetry
plane or a slip wall normal to the columns, or the axis; a wall or a symmetry plane holds the columns it contains in its plane,
or the end of the columns normal to it, and one that a column crosses obliquely is
refused. Under a lateral shrinkage law a pinned node is held along its column alone, and
moves along the lateral axis as every other node does. A slip wall says how the mesh moves
and nothing about heat: where it is a plane of symmetry of the problem, the condition set
names it in `symmetry` too (§5.1.1).

### 16.4.5 `BoundaryConditionSet`

```julia
BoundaryConditionSet(; thermal::NamedTuple = (;), mass::NamedTuple = (;), symmetry = ())
thermal_condition(bc_set, tag) -> AbstractThermalBC
mass_condition(bc_set, tag) -> AbstractMassBC
```

The conditions are keyed by the mesh's boundary tags, and the set holds
exactly the tags it names: `thermal = (top = HeatFluxBC(50e3),)` names `:top`
alone. A boundary tag of the mesh that the set does not name is adiabatic and
impermeable. `thermal_condition(bc_set, tag)` returns the thermal condition of
any tag, the one the set names or `AdiabaticBC()`, and `mass_condition(bc_set,
tag)` the mass condition, or `ImpermeableBC()`; a field read such as
`bc_set.thermal.bottom` works for a named tag only. `validate_problem` and
`setup` refuse a set that names a tag the mesh does not have; no tag is
required.

`symmetry` is a tag or a tuple of tags, the boundary tags of planes the solution
is even across (§5.1.1): each is adiabatic and impermeable (`thermal_condition`
and `mass_condition` return `AdiabaticBC()` and `ImpermeableBC()` for it), the
constructor refuses one also named under `thermal` or `mass`, and on a mesh of two
or three dimensions its cells' gradient fits take the mirror datum across it. On a
line a symmetry tag is a tag the set does not name. The `:axis` of a meridian
section takes no condition and no symmetry declaration: `setup` refuses a set that
names it.

```julia
bcs = BoundaryConditionSet(
    thermal = (
        top    = RadiativeFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0) +
                 ConvectiveBC(h = 10.0, T_inf = 300.0),
        bottom = AdiabaticBC(),
    ),
    mass = (
        top    = AmbientGasBC(GasReservoir(P=0., T=300.)),     # gas escapes at the surface
        bottom = ImpermeableBC(),
    ),
)
```

### 16.4.6 Initial conditions

The initial conditions belong to `PyrolysisProblem` (§16.5.1): `T_initial`, a
function `z -> T` (default `z -> 300.0`), and `ξ_initial`, a vector of
functions `z -> ξ_j`, one per component, or a single function used for every
component. Without `ξ_initial` the first component, if it is a solid, starts at
its density at 300 K and every other component at zero. `setup` evaluates the
functions at the cell centres of the reference mesh, `Tᵢ = T_initial(zᵢ)` and
`m_ij = ξ_j(zᵢ) Vᵢ` (`initial_fields(problem)` returns
both fields). A problem with `regions` (§16.5.1) takes no `ξ_initial`: each
region gives its cells' concentrations by component name. The profile helpers
of `Pyrolysis.Problem` build such functions:

| Helper | Signature |
|---|---|
| `step_profile` | `step_profile(z; z_interface, value_left, value_right)` |
| `linear_profile` | `linear_profile(z; z_min, z_max, value_min, value_max)` |
| `tanh_profile` | `tanh_profile(z; z_center, width, value_left, value_right)` |
| `gaussian_profile` | `gaussian_profile(z; z_center, width, amplitude, baseline = 0.0)` |

`background_gas_concentration(material, species, ξ, T; P = 101325.0)` returns
the concentration [kg·m⁻³] of the gas component `species` (an index or a name)
whose partial pressure is `P` in the pore space of the condensed composition
`ξ` (an `NTuple` with one entry per component) at temperature `T`. Use the
intended initial pore gas for either transport model (§7.5.1).

Incoming gas carries its specified reservoir enthalpy. Outgoing gas carries
surface enthalpy. The heat closure determines whether a coupled LTE-film
adjustment is required (§5.4; Technical Reference §12).

### 16.4.7 Blowing models and gas data

A `ConvectiveBC`'s `blowing` keyword takes one of these models
(`AbstractBlowingModel` is their supertype); each evaluates its declared flux domain and returns
the blowing ratio `R_b = h_eff/h` (Chapter 5, §5.2.3):

| Model | Constructor | Ratio |
|---|---|---|
| `NoBlowing` | `NoBlowing()` (the default) | `R_b = 1` |
| `CouetteFilm` | `CouetteFilm(λ = 0.5)` or `CouetteFilm(; λ)` | `B_λ/(e^{B_λ} − 1)`, `B_λ = 2λ Σ_j N_j c_p,j(T_s)/h`, including signed counterflow |
| `PropertyRatioFilm` | `PropertyRatioFilm(free_stream; n_Γ = 0.6, volatiles = nothing)` | `B_Γ/(e^{B_Γ} − 1)` with `B_Γ = (ṁ″ c_p,∞/h)(Γ_∞/Γ_g)^n_Γ`, `Γ = k/c_p` |
| `PoolingFilm` | `PoolingFilm(free_stream; n_Γ = 0.6, n_D = 0.6, g = 10.9e-3, ψ0 = 0.577, Λc = 0.383, Λw = 0.102, volatiles = nothing, diffusion_volume = (;))` | `B_Γ/(e^{B_Γ/ψ} − 1)` with a pooling factor `ψ` falling from about 1 to `ψ_0` (keyword `ψ0`) when the gas at the face is denser than the free stream; on a face with a solved mass film it also sets that film (§5.3.3). The model of an apparatus's upward sample face: on a fixed mesh of two or three dimensions only on a tag whose every face looks along the mesh's last coordinate direction, and refused on a moving one (§15.2.3) |
| `FunctionBlowing` | `FunctionBlowing(f)` | `R_b = f(face, h, T_inf)`; `f` returns 1 at zero species fluxes, is smooth and accepts dual numbers |

`CouetteFilm` supports signed fluxes. Without a solved mass film
`PropertyRatioFilm` and `PoolingFilm` require their declared outward-flow
domain and reject unsupported counterflow; on a solved film they require a
reservoir of their free-stream gas alone instead.
The gas data the models read:

| Name | Signature and meaning |
|---|---|
| `GasSpecies` | `GasSpecies(name; M, c, k, μ = nothing, V_D = NaN, D = nothing, T_range = (200.0, 3000.0))`: molar mass [kg/mol], heat capacity and conductivity (numbers or property functions), viscosity (`nothing` is the Eucken estimate), Fuller diffusion volume, binary diffusivity into the free stream (overrides Fuller), and the temperature range the laws are evaluated on |
| `NITROGEN` | nitrogen as a free stream: NASA-7 heat capacity, polynomial conductivity and viscosity, `V_D = 18.5`, range 200–1250 K |
| `AIR` | dry air as one gas (name `:AIR`): NASA-7 heat capacity, conductivity and viscosity at 1 atm fitted to CoolProp's reference air, `V_D = 19.7`, range 200–1250 K |
| `OXYGEN` | oxygen (`:O2`): the chamber CFD's oxygen block, within 0.8 % of CoolProp, `V_D = 16.3`, range 200–1250 K |
| `ARGON` | argon (`:Ar`): `c_p = 5R/(2M)`, conductivity and viscosity fitted to CoolProp, `V_D = 16.2`, range 200–1250 K |
| `CARBON_DIOXIDE` | carbon dioxide (`:CO2`): NASA-7 heat capacity, conductivity and viscosity fitted to CoolProp, `V_D = 26.9`, range 220–1250 K |
| `WATER_VAPOUR` | water vapour (`:H2O`): the chamber CFD's water block, within 0.5 % of CoolProp at 1 atm from 400 K, `V_D = 13.1`, range 200–1250 K |
| `nasa7_heat_capacity` | `nasa7_heat_capacity(a, M)` or `nasa7_heat_capacity(a_low, a_high, M; T_common = 1000.0)`: `c_p` [J/(kg·K)] from five NASA-7 coefficients per range |
| `eucken_viscosity` | `eucken_viscosity(k, cp, M)`: `μ = k/(c_p + 5R/(4M))` [Pa·s] |
| `fuller_diffusivity` | `fuller_diffusivity(T, M_a, V_a, M_b, V_b; P = P_REF)`: the Fuller binary diffusivity [m²/s] in the correlation's original form, `10⁻³ T^1.75 √(1/M_a + 1/M_b)/(P (V_a^⅓ + V_b^⅓)²)` cm²/s with `P` in atm and `M` in g/mol (0.2 % above Poling's Eq. 11-4.4); arguments in kg/mol and Pa |
| `BlowingFace` | `BlowingFace(ṁ, T_s, material; surface_mass_fractions = nothing)`: what a model sees, the outward flux of every component `ṁ` (an `NTuple`, positive leaving), the surface temperature, the material and, on a face with a solved mass film, the surface mass fraction of every component |
| `blowing_state` | `blowing_state(model, face, h, T_inf) -> (; χ, φ, ψ, Y, Λ, states)`: the field `χ` is the ratio `R_b`, `φ` the film parameter `B_λ` or `B_Γ`, `ψ` the pooling factor, `Y` the face mass fraction of the volatiles, `Λ` the face buoyancy, `states` the number of self-consistent states (1 or 2) |
| `blowing_ratio` | `blowing_ratio(model, face, h, T_inf) -> R_b` |
| `blowing_factor` | `blowing_factor(x) = x/(e^x − 1)`, the film factor `F_b`, smooth for every real `x`, one at `x = 0` |

The solution records the applied ratio per boundary tag
(`boundary_blowing_ratio`) and, for the surface faces, the ratio, the pooling
factor, the face fraction and the face buoyancy in `extras` (§16.5.4).

---

## 16.5 The problem and solution objects

See Chapters 7 and 9 and Technical Reference §3 and §15. `PyrolysisProblem`,
`PyrolysisSolution`, `SolverStatistics` and the accessors are top-level
exports.

### 16.5.1 `PyrolysisProblem`

```julia
PyrolysisProblem(; mesh, material, bc_set::BoundaryConditionSet,
                   T_initial = z -> 300.0,
                   ξ_initial = nothing,
                   regions = nothing,
                   interfaces = nothing,
                   orientation = nothing,
                   tspan::Tuple{Real,Real},
                   dt_initial::Real = 1e-4,
                   output_times::Vector{<:Real} = Float64[])
```

| Keyword | Meaning | Default |
|---|---|---|
| `mesh` | a `Mesh{1}` from a line constructor of §16.3.1, or a `Mesh{2}` or `Mesh{3}` from `box_mesh`, `cell_mesh`, `annulus_mesh` or `sector_mesh` (§6.8) | required |
| `material` | a `Material` | required |
| `bc_set` | a `BoundaryConditionSet` | required |
| `T_initial` | initial temperature `z -> T` [K] | `z -> 300.0` |
| `ξ_initial` | initial concentrations: a vector of functions `z -> ξ_j` [kg·m⁻³], one per component, or one function for every component | `nothing`: the first component, if a solid, at its density at 300 K, the others zero |
| `regions` | a named tuple of `Region`s, which give the initial concentrations in place of `ξ_initial` | `nothing` |
| `interfaces` | a named tuple of `Contact`s between regions, by interface name | `nothing` |
| `orientation` | on a mesh of two or three dimensions, the frame of the material's axes at each reference position: a 3 × 3 matrix whose columns are the axes in priority order (wood: grain, radial, tangential) in the mesh's directions followed by the one it does not resolve, the same everywhere; a function of the position (an `SVector`) returning one; `grain_along(d; radial)` or `rings_about(pith; grain)`. `setup` evaluates and checks it at every face centre of the reference mesh; on a moving mesh of two dimensions under the column closure the frame at each face is convected with the solid, and on every other moving mesh it is refused, as on a line (§6.8.5) | `nothing` |
| `tspan` | `(t_start, t_end)` [s] | required |
| `dt_initial` | the first step `solve` takes by default (its `dt`), and the step behind the automatic output count | `1e-4` s |
| `output_times` | the saved times `solve` uses by default | `Float64[]`: `min(101, max(11, round((t_end − t_start)/dt_initial/100)))` evenly spaced times over `tspan`, both ends included |

The fields are `mesh`, `material`, `bc_set`, `T_initial`, `ξ_initial` (always a
vector of functions, composed from the regions when there are regions), `tspan`
(a `Float64` tuple), `dt_initial`, `output_times`, `regions`, `interfaces` and
`orientation`. With interfaces, `mesh` is the given mesh with each interface's interior
faces tagged with its name. A problem rebuilt from the fields of another passes
`regions = p.regions` and `interfaces = p.interfaces` in place of `ξ_initial`, and
`orientation = p.orientation`;
`setup` refuses a mesh whose interior faces name an interface the problem does
not hold.

```julia
Region(; cells, ξ_initial = (;), components = :all)
Contact(a, b; conductance = Inf, gas = :open)
```

| Name | Argument | Meaning |
|---|---|---|
| `Region` | `cells` | `x -> Bool` of the cell centre at the reference positions (a number on a line, an `SVector` on more dimensions); every cell lies in exactly one region |
| | `ξ_initial` | initial concentrations [kg·m⁻³] by component name, each a number or a function of the position; unnamed components start at zero |
| | `components` | `:all`, or the tuple of component names the region's cells hold, closed under the reactions and phase changes and holding every gas or none; a component a cell does not hold has no mass there |
| `Contact` | `a`, `b` | the names of the two regions; the interface is the interior faces between them, tagged with the interface's name |
| | `conductance` | contact conductance `h` [W·m⁻²·K⁻¹] in series with the two half cells, `q = (T_o − T_n)/(d_o/k_o + d_n/k_n + 1/h)`; `Inf` is perfect contact |
| | `gas` | `:open`, or `:sealed` for an interface that carries no gas |

Faces between regions that no interface names are in perfect contact and open.
A finite conductance and a seal are supported on a line only, and refused with
deactivation and under a `PrescribedCorrection`; so are regions that hold
different components, which are also refused with external mass sources. A
region holding gas meets one holding none only across a sealed interface
(Chapter 7, §7.1.4).

```julia
problem = PyrolysisProblem(
    mesh = mesh,
    material = pmma,
    bc_set = bcs,
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1190.0, z -> 0.0],   # virgin at its density, no gas
    tspan = (0.0, 100.0),
)
```

`validate_problem(problem)` checks the mesh positions, the material's components
and reaction indices, the boundary tags and conditions, the time span, the number
of initial-concentration functions and, under gas transport, the initial porosity
of every cell that holds gas;
it returns `true`, or collects every error and throws them in one message (an
`ErrorException`); a material with a per-axis property that cannot be set up along an
axis (§16.2.5) is refused before, with an `ArgumentError`. `solve` always runs it
(Chapter 7, §7.9).

```julia
grain_along(d; radial)          # -> GrainAlong, a uniform orientation
rings_about(pith; grain = 3)    # -> RingsAbout, growth rings about a pith
```

| Name | Argument | Meaning |
|---|---|---|
| `grain_along` | `d`, `radial` | the coordinate directions (1 to 3, different) of the grain and of the radial axis; the tangential axis is the remaining one. Directions 1 and 2 are the mesh's first two, direction 3 its third, or on a mesh of two dimensions the one it does not resolve: a planar section's depth, a meridian section's azimuth, a polar cross-section's depth |
| `rings_about` | `pith` | a point of the pith's line, a tuple of two or three finite coordinates in the mesh's directions (on a mesh of two dimensions a third is the coordinate along the unresolved direction) |
| | `grain` | the coordinate direction of the grain and of the pith's line, 1 to 3; the radial axis points away from the line, the tangential axis is tangent to the rings. On the line the frame is defined where the grain lies in the plane of a mesh of two dimensions (the radial axis then the section's other direction), and refused elsewhere |

Each returns an object that, called at a position, gives the frame there as a 3 × 3
matrix, its columns the grain, the radial and the tangential axis; a problem displays it
as written (`Orientation: rings_about((0.0, 0.0); grain = 3)`). Both are top-level
exports (Chapter 6, §6.8.5).

### 16.5.2 `PyrolysisSolution`

`solve` and `integrate` return a `PyrolysisSolution`. `n_t` is the number of
saved times, `NC` the number of components; every time-indexed array is
filled at every saved time. On a mesh of two or three dimensions the arrays
shaped by cells and nodes (`T`, `ξ`, `m`, `z`, `correction_velocity`,
`cell_centers`) are empty and the fields are the snapshots' (`snapshots`,
§16.5.3).

| Field | Type | Meaning |
|---|---|---|
| `problem` | `PyrolysisProblem` | the problem solved; its mesh is unchanged |
| `t` | `Vector{Float64}` | saved times [s] |
| `T` | `Matrix{Float64}` | cell temperatures, `n_cells × n_t` [K]; `NaN` in a deactivated cell |
| `ξ` | `Array{Float64,3}` | concentrations, `NC × n_cells × n_t` [kg·m⁻³]; `NaN` in a deactivated cell |
| `m` | `Array{Float64,3}` | component masses per cell, `NC × n_cells × n_t` [kg]; zero in a deactivated cell |
| `z` | `Matrix{Float64}` | node positions, `n_nodes × n_t` [m] on a moving mesh, `0 × 0` on a fixed one; on a line, `NaN` beyond the outermost live node (that of the line's last face) |
| `correction_velocity` | `Matrix{Float64}` | node corrections `c = w − v_s` [m/s], `n_nodes × n_t` on a moving mesh (zero without a correction), `0 × 0` on a fixed one; on a line, `NaN` beyond the outermost live node |
| `cell_centers` | `Matrix{Float64}` | cell-centre positions, `n_cells × n_t` [m]; `NaN` in a deactivated cell |
| `columns` | `NamedTuple` of two matrices | on a moving mesh of two or three dimensions that declares its columns, its lines of nodes along them, one row per line: `base`, the reference coordinates of the line's node at rest (`n_lines × D`) [m], and `thickness`, the chord from that node to the line's far one along the column's direction at the start, the length the thickness stop reads (`n_lines × n_t`) [m]; both empty on every other mesh |
| `boundary_T` | `Dict{Symbol,Vector{Float64}}` | per boundary tag, the area-weighted face temperature [K]; after deactivation, of the face bounding the live cells on that side; at an adiabatic or symmetry face the temperature through which its cell conducts nothing, the cell's own on a line and on the two-point path (§16.8.3); on the axis of a meridian section, whose faces have no area, the plain mean of the axis cells' temperatures |
| `surface_T` | `Vector{Float64}` | temperature of the surface faces [K]; `NaN` without a surface |
| `mass_loss_rate` | `Vector{Float64}` | mass leaving through the boundary tags `solve`'s `outflow` names (every boundary tag by default), per unit current area of the surface faces [kg·m⁻²·s⁻¹]; `NaN` without a surface |
| `boundary_mass_flux` | `Dict{Symbol,Vector{Float64}}` | per tag, the outward mass flux of every component summed, area-weighted [kg·m⁻²·s⁻¹] |
| `boundary_blowing_ratio` | `Dict{Symbol,Vector{Float64}}` | per tag, the area-weighted ratio `h/h₀` its convective condition applied (1 without outflow, without a blowing model, or on a face fixed in closed form) |
| `boundary_area` | `Dict{Symbol,Vector{Float64}}` | per tag, the current area of its live faces [m²; for the mesh's cross-section measure on a mesh of two dimensions: on a meridian section the area of the tag's surface of revolution within the wedge, zero on `:axis`], zero once no live cell borders it; the per-tag means are means over it |
| `boundary_heat_flux` | `Dict{Symbol,NamedTuple}` | per tag, `(; net, absorbed, reradiation, convection, conduction)`, its condition's heat fluxes area-weighted over its faces [W·m⁻²], as the surface's `extras` define them |
| `boundary_outflow` | `Dict{Symbol,Vector{Float64}}` | per tag, the mass leaving through its live faces [kg·s⁻¹; for the mesh's cross-section measure on a mesh of two dimensions, the wedge's on a meridian section], the integral of `boundary_mass_flux` |
| `boundary_position` | `Dict{Symbol,NamedTuple}` | per tag, `(; mean, min, max)` over its live faces of the face centre's signed coordinate `x_f·n̄` along `n̄`, the tag's area-weighted mean outward unit normal at the reference positions [m]; on a meridian section the radius of a side, the height of an end, `-0.0` on `:axis`; `NaN` for a tag whose faces close on themselves (the circles of a full annulus) |
| `surface`, `back` | `Union{Nothing,Symbol}` | the boundary tags whose faces the surface and back series read: `solve`'s `surface` and `back` keywords, by default `:top` and `:bottom` where the mesh has them, `nothing` where it does not; `surface = :axis` refused on a meridian section, `back = :axis` accepted |
| `extras` | `SolutionExtras` | the secondary series (§16.5.4) |
| `gas` | `GasDiagnostics` | the saved pore states and the assembled boundary exchange per tag (`get_gas_composition`, `get_boundary_exchange`), and on every mesh `pressure_min`, `pressure_max` (the extremes of the live cells' pore pressure [Pa]), `orthogonality` (the K-orthogonality defect of the gas transport [rad]) and `dropped_conductance` (the largest share of a face's conductance along the grain that the two-point flux leaves out), both 0 on a line with gas transport and `NaN` where no gas moves, per saved time (§16.5.4); on more dimensions the cell and face arrays are empty |
| `snapshots` | `SnapshotStore` or `nothing` | on a mesh of two or three dimensions the states kept at the `snapshots` schedule (§16.5.3); `nothing` on a line |
| `probes` | `Dict{Symbol,NamedTuple}` | per name of `solve`'s `probes`, `(; point, cell, coordinates, T, ξ)`: the point [m], the cell of the reference mesh holding it and the point's local coordinates there, and the cell's temperature [K] and concentrations (`NC × n_t`) [kg·m⁻³] at every saved time; empty on a line |
| `events` | `Vector{DeactivationEvent}` | the deactivation events, in order (§16.5.4) |
| `outcome` | `Symbol` | `:none` unless an event ended the solve (`:burned_out`, `:interior`, `:min_thickness`, `:invalid_cell`, `:matrix_exhausted`, `:unsupported_endpoint_occupancy`, `:misaligned`) or the domain test was rejecting a cell when the integrator stopped (`:pore_closure`, `:negative_gas_pressure`, `:negative_surface_pressure`, `:invalid_cell`) (§16.7.1) |
| `retcode` | `Symbol` | the integrator's return code (§16.7.1) |
| `solve_time` | `Float64` | wall time of the solve [s] |
| `statistics` | `SolverStatistics` | the solver's counters (§16.5.4) |
| `raw_solution` | ODE solution | the integrator's solution: the raw states and the interpolant; on more dimensions the state the solve ended on |
| `definition` | `ResidualDefinition` | the definition of the solve, through which `sol(t)` reconstructs the fields and `snapshot` maps the kept states |
| `deactivation` | `CellDeactivation` or `nothing` | the deactivation state of the solve, whose tables `sol(t)` replays |

`T`, `ξ` and `m` are cell-centred, cell 1 at the back (`z = 0`); `ξ[k, i, n]`
is component `k` in cell `i` at saved time `n`. An event that leaves the state
inadmissible or the node velocities inconsistent ends the solve with a warning,
`retcode` `:Failure` and outcome `:none`.

```julia
sol = solve(problem)
times    = sol.t
Tsurf    = sol.surface_T                       # K, per saved time
mlr      = sol.mass_loss_rate                  # kg/(m² s), per current surface area
mlrgauge = sol.extras.MLR_gauge                # kg/(m² s), per initial surface area
Tprofile = sol.T[:, end]                       # final temperature profile
ξvirgin  = sol.ξ[1, :, end]                    # final virgin concentration profile
```

### 16.5.3 Accessors and reconstruction

All top-level exports:

| Function | Returns |
|---|---|
| `get_profile(sol, field, i)` | one field at saved time `sol.t[i]`: `:T`; `:ξ` (`NC × n_cells`) or `:ξj` / `:xij` for component `j`; `:m` (`NC × n_cells`) or `:mj`; `:z`, the node positions (on a fixed mesh the mesh's). Deactivated cells, and nodes beyond the outermost live one, are `NaN`; another symbol is an `ArgumentError` |
| `sol(t)` | the NamedTuple `(; t, T, ξ, m, z, cell_centers)` at any `t` in the span, reconstructed from the integrator's interpolant through the state mapping, with the mask of the last event at or before `t` (`z` empty on a fixed mesh) |
| `snapshot(sol, k)` | the fields of snapshot `k`, `(; t, T, ξ, m, x, cell_centers, active, P, φ, p, cross_section)`: temperatures [K], concentrations [kg·m⁻³] and masses [kg; for the mesh's cross-section measure in two dimensions] (`NC × n_cells`), node positions and cell centres as `SVector`s [m], the live cells, the pore pressure [Pa], the porosity, the partial pressures [Pa] (`NC × n_cells`, zero for a condensed component) and the mesh's cross-section measure at the kept state (`extras.cross_section_area_history` at that time); `T`, `ξ`, `P`, `φ` and `p` `NaN` in a dead cell, and `P`, `φ` and `p` in every cell of a material without gas (compare snapshots field by field with `isequal`). On a line, saved time `k`'s columns, the pore state from `sol.gas` |
| `snapshot_times(sol)` | the snapshots' times [s]; `sol.t` on a line |
| `open_snapshots(path, prepared)`, `snapshot(store, prepared, k)` | the `SnapshotStore` a snapshot file holds, for the problem `prepared = setup(problem; …)` set up as the solve set it up (a file of another problem, format or version refused; a truncated last record dropped with a warning), and the fields of its snapshot `k` without a solution |
| `probe(sol, field, point; snapshot, interpolate = false)` | `field` (`:T`, `:ξ` or `:ξj`, `:m` or `:mj`, `:P`, `:φ`, `:p` or `:pj`; the pore state `NaN` without gas) at `point`, `D` coordinates of the reference mesh (`(r, z)` on a meridian section), in snapshot `snapshot`: the value of the cell holding it, plus with `interpolate = true` the cell's least-squares gradient over its neighbours' centres (no mirror datum) times the offset to the point's position in the snapshot; a point in no cell is refused |
| `line_profile(sol, field, a, b; n = 50, snapshot, interpolate = false)` | `(; distance, points, values)`: `n` probes evenly spaced from `a` to `b`, ends included, their distance from `a` [m], and the values (a vector, or a matrix with one column per point for `:ξ`, `:m` and `:p`) |
| `boundary_distribution(sol, tag; snapshot)` | `(; t, faces, center, area, T, heat_flux, mass_flux)` per live face of `tag` at snapshot `snapshot`, from one residual evaluation: the time [s], the faces, their centres [m], areas [m²; for the mesh's cross-section measure in two dimensions, zero on the axis of a meridian section], surface temperatures [K], applied heat fluxes, positive into the domain [W·m⁻²], and outward mass fluxes [kg·m⁻²·s⁻¹]; their area-weighted means are the tag's series |
| `contour(sol, field, level; snapshot)` | the level set `field = level` of a scalar cell field (`:T`, `:ξj`, `:mj`, `:P`, `:φ`, `:pj`) at snapshot `snapshot` of a mesh of two dimensions, a `Vector` of polylines (`Vector{SVector{2,Float64}}`) of the snapshot's positions [m], in `(r, z)` on a meridian section; a polyline is closed when its ends coincide |
| `write_vtk(sol, path; fields = (:T, :ξ, :m))` | with `WriteVTK` loaded, one `<path>_<k>.vtu` per snapshot and the time index `<path>.pvd`, the paths returned; `fields` also takes `:P`, `:φ` and `:p` (arrays `P`, `phi`, `p_<gas>`) (§16.1.2) |
| `interior_events(sol)` | the events of `sol` whose cell left from under live cells; a cavity is never among them, since it ends the solve |
| `displaced_residue(sol)` | per invocation, the condensed mass the events moved into their receivers and that mass as a fraction of the column's initial condensed mass (§10.7) |
| `succeeded(sol)` | `true` for `retcode` `:Success`, and for `:Terminated` with outcome `:burned_out` or `:min_thickness`; `false` for every other outcome (`:interior`, `:invalid_cell`, `:misaligned`, the end of the transport domain), for `:Failure`, and for a termination by a callback of yours |
| `completed(sol)` | `true` for `:Success` only, the end of the time span reached |
| `conservation_audit(sol[, recorder])` | the mass and energy closures (§16.12) |
| `get_gas_composition(sol; basis = :mole)` | the gas fractions in `sol.gas.species` order, by `:mole` or `:mass`, zero at vacuum |
| `get_boundary_exchange(sol, tag)` | the assembled outward species and energy flux of a boundary, its inward heat flux, carried enthalpy, surface partial pressure, Darcy velocity and surface residuals, at each saved time |
| `gas_species_audit(sol[, recorder])` | the species-resolved mass ledger [kg] |

`sol(t)` refuses a `t` strictly between two saved states that a deactivation
event separates (the interpolant there is not the trajectory), with an
`ArgumentError` naming the event, and a `t` outside the span. At a saved time it
returns the saved fields exactly. `get_profile` and `sol(t)` read a line's
fields and are refused on a mesh of more dimensions; `probe`, `line_profile`,
`boundary_distribution` and `contour` read snapshots and are refused on a line.
`show(sol)` prints the return code, the
outcome, the number of saved times and the solve time; the `text/plain` form
adds the time range, the live cells, the invocations, the interior events and the
accepted steps.

### 16.5.4 The `extras` series, the events and the statistics

`sol.extras` is a `SolutionExtras` (`Pyrolysis.Outputs`), a typed NamedTuple
whose keys are always present, one value per saved time unless noted. The
surface and back faces are those of the tags `sol.surface` and `sol.back`
(§16.5.2); their quantities are `NaN` without such a tag or once no live cell
borders it; per-area quantities divide by the current area of the faces they
name unless noted; means over faces are area-weighted (plain means where the faces'
area is zero); on a mesh of two dimensions areas, masses and energies are those of the
mesh's cross-section measure (§6.4.2), and per-area quantities do not depend on it.

| Key | Units | Meaning |
|---|---|---|
| `gas_generation_rate` | kg·m⁻²·s⁻¹ | gas the reactions and phase changes of the live cells produce, net, per unit initial surface area |
| `evaporation_rate`, `condensation_rate` | kg·m⁻²·s⁻¹ | gross exchange of the phase changes of the live cells, the liquid that becomes vapour and the vapour that condenses, each non-negative, per unit initial surface area; zero without phase changes |
| `back_temperature` | K | temperature of the back faces |
| `total_mass` | kg·m⁻² | summed component masses, per unit initial surface area |
| `thickness_history` | m | on a line, distance from the first node to the outermost live node; on a moving mesh of more dimensions that declares its columns, the mean of the columns' thicknesses (`sol.columns`), each weighted by the part of the base its line of nodes stands on (plain shares where the base is the axis, which has no area): the body's volume over its base under the column closure on a slab and on a meridian section with axial columns, the mean of the columns' lengths under the potential closure and a prescribed mesh velocity; `NaN` on every other mesh |
| `min_cell_thickness` | m | smallest extent of a live cell (its mean chord along an axis, in the section on a meridian section); on a line the thickness of the thinnest live cell |
| `surface_mass_flux` | kg·m⁻²·s⁻¹ | outward mass flux of the surface faces |
| `surface_heat_flux_net` | W·m⁻² | heat flux the surface condition applies, positive into the domain (under a prescribed temperature, the conducted flux); holds no radiation under `RADIATIVE_TRANSFER` |
| `surface_heat_flux_absorbed` | W·m⁻² | incident radiation absorbed at the face |
| `surface_heat_flux_reradiation`, `surface_heat_flux_convection` | W·m⁻² | re-radiative and convective losses, positive leaving |
| `surface_heat_flux_conduction` | W·m⁻² | flux conducted from the surface faces into their cells, `k (T_s − T_cell)/d` |
| `surface_blowing_ratio`, `surface_pooling_factor`, `surface_face_fraction`, `surface_face_buoyancy` | – | blowing diagnostics of the surface balance, area-weighted over the surface faces (1, 1, 0 and 1 without outflow or without a blowing model) |
| `radiation_absorbed`, `radiation_emitted`, `radiation_back` | W·m⁻² | radiation crossing the exposed face inward and outward, and the net radiation leaving through the back face (zero at a mirror), per unit face area; their balance is what the cells take in (zero without `RADIATIVE_TRANSFER`) |
| `surface_emissivity`, `surface_conductivity` | –, W·m⁻¹·K⁻¹ | emissivity of the cell under each surface face and its conductivity normal to the face (on a mesh of more dimensions `n·K·n` of the cell's tensor at the face), area-weighted over the surface faces |
| `back_heat_flux` | W·m⁻² | heat flux the back condition applies, positive into the domain |
| `MLR_gauge` | kg·m⁻²·s⁻¹ | mass-loss rate per unit initial surface area: `mass_loss_rate` times the surface faces' current area over their initial one |
| `cross_section_area_history` | m², m, sr or rad | the cross-section measure in force: a line's face area [m²], axial length [m] or solid angle [sr]; a planar mesh's depth [m] (1 for hexahedra); a meridian section's wedge angle [rad]. Under a lateral shrinkage law a line's area follows the law and a planar mesh's depth its square root; the wedge angle stays, the radii carrying the law |
| `live_cells` | – | number of live cells |
| `deactivation_times` | s | time of every deactivation, one entry per deactivated cell, in order (not indexed by saved time) |
| `live_mass`, `live_energy` | kg, J | mass and energy of the live cells |
| `mass_outflow`, `energy_rate` | kg·s⁻¹, W | mass outflow and enthalpy rate of the live region, through every boundary tag |
| `regularized_gradients` | – | number of live cells whose conduction gradient is a regularized fit (meshes of more dimensions, the mirror datum of a symmetry or axis face counting in a fit; 0 on a line and on the two-point path, §16.8.3) |
| `gradient_support` | – | smallest normalized determinant of the live cells' gradient fits (meshes of more dimensions; NaN on a line and on the two-point path) |
| `row_tilt` | rad | on a moving mesh of two or three dimensions that declares its columns, the largest angle between a face across the columns and its direction at the start, every such face read; `NaN` on every other mesh |
| `row_alternation` | – | on a moving mesh of two dimensions that declares its columns, with gas transport or without, how far its rows alternate from one column to the next (`Pyrolysis.Meshes.row_alternation`): the slope of rows that zigzag from each column to the next, zero but for round-off on rows that tilt evenly, hump, bend once, or rise over two columns and fall over the next two; `NaN` on every other mesh. Under gas transport the solve ends where it passes 0.2 (§16.7.1) |
| `corner_fraction` | – | on a moving mesh of two or three dimensions, the smallest over the live cells of the Jacobian determinant of a cell's map at a corner over its mean over the corners: one on a parallelogram, zero where a cell folds. The solve ends where it falls to 0.05 (§16.7.1); `NaN` on a line and on a fixed mesh |

`sol.gas` (a `GasDiagnostics`) holds four series of the same kind on every mesh:

| Key | Units | Meaning |
|---|---|---|
| `pressure_min`, `pressure_max` | Pa | smallest and largest pore pressure of the live cells; `NaN` for a material without gas |
| `orthogonality` | rad | the K-orthogonality defect of the gas transport (`Pyrolysis.Kernels.gas_orthogonality`): over the interior faces between live cells, a sealed one excepted, and the boundary faces under an `AmbientGasBC`, a `ConvectivePressureBC` or a `NeumannPressureBC` (`Pyrolysis.Kernels.exchanging_faces`), the largest angle between `C n`, `C` the tensor of the Darcy mobility or of the wall transfer in the frame of the face, and the line the two-point flux is taken along; a side whose `C n` is at most `1e-10` of its largest coefficient along the axes counts none; 0 on a line with gas transport, `NaN` where no gas moves |
| `dropped_conductance` | – | over the same faces, the largest share of a face's gas conductance along the grain that its two-point flux leaves out (`Pyrolysis.Kernels.dropped_conductance`): on rows tilted by `θ` whose grain runs along the rows or the columns `c₂ tan θ/c₁`, `c₁` and `c₂` the conductances along the grain and across it. On a moving mesh the solve ends where it passes 0.3 (§16.7.1), and on a fixed mesh no stop reads it; 0 on a line with gas transport, `NaN` where no gas moves |

The series of the tilt, the alternation and the dropped conductance hold the output times
alone, and a tilt that comes and goes between two of them is not in them; none of them
bounds the error of the gas flux (§6.8.4).

`sol.events` lists one `DeactivationEvent` (`Pyrolysis.Deactivation`) per
deactivated cell, with the fields `t` [s], `invocation` (numbered from one,
shared by the cells one invocation deactivates), `cell` and `receiver` as cells
of the initial mesh (the receiver zero when no live cell was left), `fraction`
(the cell's condensed mass as a fraction of its initial one when it went), `rows`
(the state rows masked, the outermost slots once the live cells have moved down),
`created_volume` [m³], `lost_mass` (per component, kg), `lost_enthalpy` [J],
`regularization` [J], `origin` (the initial cell in each slot after the event),
`reference_updates` (each a reaction, an initial cell and the reference it took) and
`interior` (whether live cells lay outward of it). A
merge of several cells records one event per dead cell, the outermost first, and
writes the merge's created volume, losses, regularization and reference updates to
that first event (Chapter 9, §9.3; Technical Reference §14).

`sol.statistics` is a `SolverStatistics` with the fields `accepted`,
`rejected`, `rhs_evaluations`, `jacobians`, `linear_solves`,
`nonlinear_failures`, `domain_rejections` (proposals the domain test
rejected), `transport_rejections` (evaluations of the residual and of its Jacobian in
which a face's transport solve failed, §15.10), `pressure_error_evaluations` (evaluations
of the pressure norm of §16.7.1), `largest_constraint_residual` (the largest scaled
algebraic-row residual of the accepted states, one or below passing; zero for a fixed-step
solve), `invocations` (deactivation invocations that deactivated cells), and two counts of
the split linear solve (§16.8.2), zero under any other: `linear_products`, the products
with `W` its solves took, each iteration's and the one more that checks a converged
solution, and `whole_factorizations`, the matrices `W` it factored whole.

---

## 16.6 What `setup` decides

See Chapter 7 and Technical Reference §15. A problem has no mode argument:
`setup` (which `solve` calls) reads every modelling choice once, from the
keywords and from the problem, and builds the state layout and the kernels to
match.

| Choice | Selected by | Values | Default |
|---|---|---|---|
| Mesh motion | `use_ale` | fixed, moving (`w = v_s + c` on a line; on two or three dimensions by the mesh closure) | fixed |
| Radiation | `radiation_model` | `SURFACE_ABSORPTION`, `RADIATIVE_TRANSFER` | `SURFACE_ABSORPTION` |
| Gas transport | material model and complete mass conditions | `LumpedTransfer` or `DustyGas`, where gas can move (a mass condition that passes gas, or a transport coefficient that is not zero): on a line, on a fixed mesh of two or three dimensions, and on a moving mesh of two dimensions under the column closure, where a mesh of more than one dimension starts aligned with the transport to 1° (`gas_orthogonality`, reported per saved time as `sol.gas.orthogonality`), each side's coefficients taken along the face normal; EOS for every gas-bearing material, including sealed gas | from the problem |
| Cross section | the material's `lateral_shrinkage_law` | fixed; variable, which needs `use_ale = true` and a planar line, or a mesh of quadrilaterals under the column closure with its columns along a coordinate axis (on a meridian section along the axis of revolution): the depth of a planar section, or the radii of a meridian one, follow the law's square root, and every node moves along the lateral axis by the uniform stretch, towards the symmetry plane or slip wall across that axis or else the middle of the section at the start, on a meridian section towards the axis of revolution whether or not the mesh reaches it | fixed |
| Energy state | `energy_state` | `:temperature`, `:enthalpy` | `:temperature` |
| Deactivation | `deactivation` | off, on | off |
| Correction | `correction`, or by rule | `NoCorrection()`; `EquidistributionCorrection()` where the mesh moves, deactivation is on and some cell can vanish (its components, converted completely, leave less condensed mass than `threshold` of its initial condensed mass); `PrescribedCorrection(w)` | by rule |
| Layer interfaces | `lagrangian`, or by rule | node ids moving with the solid; under the equidistribution correction the interior nodes between cells that start with different condensed components, and under any correction the nodes of an interface with a finite contact conductance or a seal and between regions that hold different components | by rule |
| Held components | the problem's `regions` | every cell holds every component; or, where the regions name their `components`, a mask whose rows of the components a cell does not hold are identity rows | every component |
| Contact and seals | the problem's `interfaces` | perfect, open contact; a finite contact conductance in series with the half cells; a seal against gas | perfect, open |
| Material axis | the line's `material_axis`; on a mesh of more dimensions the first axis of the problem's `orientation` | `along_axis(material, axis)` where a component has a `PerAxis` property; refused on a line without a declared axis and on a mesh of more dimensions without an orientation | none declared |
| Mesh closure (a moving mesh of two or three dimensions) | `closure`, `slip` | `:column` and `:potential`, each one multiplier per cell and the node velocities of least lumped-volume norm that satisfy every live cell's volume balance, the pinned nodes at rest and the `slip` components zero: under `:column` every node keeps to the direction of its column, which the mesh declares, and every line of nodes along the columns has one node at rest, at one of its ends; under `:potential` a node moves in every direction no wall holds. A `PrescribedCorrection` gives every node's velocity in their place. Under each of the three the symmetry tags' normal components and, on a meridian section, the axis nodes' radial components are held at zero | `:column` on a mesh of quadrilaterals that declares its columns, `:potential` on every other |
| Orientation (two or three dimensions; on a moving mesh, two under the column closure) | the problem's `orientation` | a 3 × 3 frame, a function of the position returning one, `grain_along(d; radial)` or `rings_about(pith; grain)`, evaluated and checked at every face centre at the start, and on a moving mesh convected there with the solid, the first axis exactly along the material line it starts on and the second kept normal to it; where the material's conductivity laws differ between its axes, each cell's conductivity along each axis and each face's tensor formed in the frame there, isotropic conduction otherwise; where gas moves and its permeability or gas transfer coefficient laws differ between axes (`transport_groups`), each cell's transport coefficients and conductivity along each axis, each side's coefficient along a face's normal `Σₐ cₐ (pₐ·n)²` in the frame of that face | `nothing`: isotropic conduction and gas transport |
| Conduction form (two or three dimensions) | the mesh, the orientation and the material's laws | two-point on a fixed mesh where, at every face that carries heat or gas, the conductivity and, where gas moves, the gas transport coefficients carry the flux along the line the two-point flux is taken along whatever the state (`TwoPoint`; the Jacobian's cell rows reach one face); otherwise, and on every moving mesh, with the part along the faces read with the cells' gradients (two faces) | by rule |

The coordinate system and the cross-section measure at the start are the mesh's.

Choosing for common scenarios:

- TGA-like or fixed slab: the defaults (a fixed mesh, `SURFACE_ABSORPTION`).
- Cone calorimeter with recession: `use_ale = true` with
  `radiation_model = SURFACE_ABSORPTION` (opaque) or `RADIATIVE_TRANSFER`
  (semi-transparent).
- Burnout of a layer: add `deactivation = true`; on a moving mesh `setup`
  installs the equidistribution correction (Chapter 10).
- Pressure-driven gas flow: give a condensed component `κ > 0` and add pressure
  conditions (§16.4.3).
- Through-thickness swelling or intumescence: give the condensed product a
  bulk density below its yield times the reactant's (a light char or foam) and
  solve with `use_ale = true`.
- Lateral shrinkage or intumescence: give the material a
  `lateral_shrinkage_law` and solve with `use_ale = true`, on a planar line or on a mesh
  of quadrilaterals with its columns along a coordinate axis.
- A shrinking or swelling section: build it with `box_mesh`, whose columns run along its
  last axis, and solve with `use_ale = true`; the column closure is the default, and gas
  transport and an `orientation` run with it.

A combination that is not implemented is refused by `setup` with an
`ArgumentError` before anything is integrated: `use_ale` on a mesh whose every node is
pinned; a lateral shrinkage law without `use_ale`, and on a line that is not planar; on a
moving mesh a solid or a liquid whose bulk density is a law of temperature;
`RADIATIVE_TRANSFER` on a non-planar mesh,
without a radiative condition on either end of the line, with beams on both ends,
with a `RadiativeBC` that gives its own `ε`,
with a diffuse `RadiativeFluxBC` that gives its own `absorptivity` (or on a material
where a component sets one), or with deactivation and an entry at the line's first
face; a correction without
`use_ale`, and one with a reaction of an order other than one; a `PrescribedCorrection`
with a material that reacts or changes phase, or with deactivation;
an explicit `lagrangian` list that omits a
layer interface under the equidistribution correction, or under any correction a
node of an interface with a finite contact conductance or a seal or between regions
that hold different components; such interfaces and regions with deactivation or a
`PrescribedCorrection`, and such interfaces on a mesh of more dimensions; regions
that hold different components with external mass sources; a mesh whose interior
faces name an interface the problem does not hold; with deactivation, a
`band` outside `[threshold, 1)`; an `energy_state` other than `:temperature` or `:enthalpy`;
`closure` or `slip` where no closure moves the nodes, on a fixed mesh and under a
`PrescribedCorrection`;
on a mesh of two or three dimensions in-depth radiation, deactivation and the
equidistribution correction, a `closure` other than `:column` or `:potential`,
`setup`'s `deformation` on a fixed mesh, a
`PerAxis` property without an orientation, a frame
that is not a 3 × 3 matrix of finite real numbers with columns orthonormal to `1e-8` at
some face centre (a ring orientation at a face centred on its pith's line among them),
under an orientation a face of a symmetry tag or of the axis whose normal is not a
principal direction of the material's frame there (of the conductivity laws and, where
gas moves, of the transport laws), in either form of the conduction, or
across which the conductivities at the start turn the flux off the normal by more than
`1e-8` of it, a pooling film on a tag whose faces do not all look along the mesh's last
coordinate direction, under an orientation a series mixture whose support can change
along a material axis in the mesh's directions (the message naming the axis) and a cell
that holds gas starting outside its transport domain along a material axis in the
mesh's directions whose transport-matrix membership differs from the first axis's, and where
gas moves a K-orthogonality defect of the gas transport above 1° at the start
(`the mesh is not aligned with the gas transport: …`) and an orientation that turns by
more than 50° between the two cells of an interior face; on a meridian section a
condition or a symmetry declaration on `:axis`, and a frame that does not keep the azimuth
a principal direction (of the conductivity laws and, where gas moves, of the transport
laws); on a line `slip`, `setup`'s `history` and
`deformation`, and a `closure` other than `:balance`, and `PyrolysisProblem` refuses an
orientation there (Chapter 15, §15.2).

On a moving mesh of two or three dimensions `setup` refuses besides:

- how the nodes are held: a symmetry tag whose faces share no normal, and under a
  `PrescribedCorrection` one not normal to a coordinate axis; a `slip` wall that holds
  anything but a component `k` or `:normal`, a vector written out among them, and `:normal`
  on a tag whose faces share no normal; `:column` on a mesh that declares no columns, or
  where a line of nodes along them has no node at rest, more than one, or one that is not at
  its end, or a column crosses a wall or a symmetry plane obliquely; and a closure whose
  balances do not determine the motion
  (`the closure's rows do not determine the mesh's motion`);
- gas transport (a gas that can move) and an orientation under `:potential`, under a
  `PrescribedCorrection` and on hexahedra, and a pooling film. Where gas moves the start is
  held to the 1° of a fixed mesh, so that a moving mesh carries gas from a start with its rows
  normal to its columns and the grain along either;
- a lateral shrinkage law on hexahedra, under a `PrescribedCorrection`, under `:potential`,
  on columns that do not run along a coordinate axis or are given node by node, and on
  radial columns of a meridian section; with a wall or a symmetry plane that is not normal
  to a coordinate axis; with one across the lateral axis whose nodes do not lie in one plane
  of it; with two of them at different places on a planar section, and with one off the axis
  of revolution on a meridian section.

`integrate`, and so `solve`, refuses on such a mesh a start with a line of nodes along the
columns at most `min_thickness` long (a live cell at most as thick, where the mesh declares no
columns), or with a live cell whose corner fraction (§16.5.4) is at or below 0.05, whatever
moves the mesh.

---

## 16.7 The solve keywords

| Keyword | Type | Default | What it does |
|---|---|---|---|
| `energy_state` | `Symbol` | `:temperature` | The energy unknown of each cell: `:temperature` (the cell temperature) or `:enthalpy` (the sensible-enthalpy inventory) |
| `abstol` | `Real` | `1e-8` | Absolute tolerance of the temperature rows [K]; the enthalpy rows take `threshold · m_s,i(0) · c_p,ref · abstol`, the other rows derive theirs from `reltol` and `threshold` |
| `reltol` | `Real` | `1e-6` | Relative tolerance of every row but the node positions; also scales the mass, position, velocity, multiplier, deformation, radiation and cross-section tolerances, the domain test's constraint allowance, and the widening of a located event's threshold |
| `threshold` | `Real` or `nothing` | `nothing`, which is `1e-2`, or with `deactivation` at an order other than one `conversion_threshold/10` | `ε_m`, the deactivation threshold as a fraction of a cell's reference; also scales, with or without `deactivation`, the mass tolerances and, on a line and under a prescribed mesh velocity, the position and velocity tolerances (not the positions' and the multipliers' where a closure moves a mesh of two or three dimensions, §16.7.1) |
| `pressure_tolerance` | `Real` | `1.0` | Absolute local pressure-error budget [Pa], with proposed-state pore/thermal/geometry sensitivities |
| `maxiters` | `Int` | `1_000_000` | Maximum number of integrator steps |
| `dt` | `Real` | `problem.dt_initial` | First step [s]; the fixed step when `adaptive = false`; the time scale of the node-velocity and multiplier tolerances |
| `adaptive` | `Bool` | `true` | Adaptive step control; `false` takes fixed steps of `dt` without the domain test and ends with `:Failure` at the first inadmissible accepted state |
| `dtmin` | `Real` | `1e-12` | Minimum step [s] |
| `dtmax` | `Real` | `Inf` | Maximum step [s] |
| `saveat` | number or vector | `problem.output_times` | Saved times, a vector or a spacing [s]; the final state is always saved; `Float64[]` saves every accepted step; on a mesh of two or three dimensions the times of the series, read by the same rules (`Float64[]`: the start and every accepted step), the integrator keeping its end state only |
| `callback` | callback, recorder, tuple or `nothing` | `nothing` | An OrdinaryDiffEq callback or `CallbackSet` (each discrete callback a read-only observer), a `ConservationRecorder`, or a tuple of recorders and callbacks |
| `progress` | `Bool` | `false` | Draw a progress bar, a read-only observer |
| `use_ale` | `Bool` | `false` | Move the mesh: the node positions join the state, with the node velocities, `w = v_s + c`, on a line and under a prescribed mesh velocity, and with one multiplier per cell where the column or the potential closure moves a mesh of two or three dimensions |
| `min_thickness` | `Real` | `1e-6` | On a moving mesh, end with `:Terminated` and outcome `:min_thickness` when the live thickness falls below it [m]: on a line the distance from the back node to the outermost live one, on a mesh of two or three dimensions that declares its columns the length along them of the shortest line of nodes, on one that declares none the smallest extent of a live cell, every one of which must start above it; must be positive |
| `radiation_model` | `RadiationModel` | `SURFACE_ABSORPTION` | `SURFACE_ABSORPTION` or `RADIATIVE_TRANSFER` (§16.2.6) |
| `integrator_policy` | `IntegratorPolicy` | `default_policy()` | The integrator with its restart and observer-flag rules and its linear solver (§16.8) |
| `sources` | sources object | `NoSources()` | External volumetric sources for verification: `Pyrolysis.Assembly.VolumetricSources(mass, energy)` |
| `deactivation` | `Bool` | `false` | Deactivate the cells whose reactive inventory, the mass of every reaction's condensed reactant, falls below `threshold` of its reference (§16.11) |
| `band` | `Real` or `nothing` | `nothing`, which is `max(threshold, 0.1)` when the equidistribution correction moves a layer and on a fixed mesh, and `threshold` otherwise | `ε_band` in `[threshold, 1)`: on a moving mesh, the contiguous cells below this fraction around a cell that crosses `ε_m` go with it; on a fixed mesh, the spent cells above it, each below this fraction, when they reach the exposed face |
| `correction` | `Correction` or `nothing` | `nothing`, which is the rule of §16.6 | `NoCorrection()`, `EquidistributionCorrection(...)` or `PrescribedCorrection(w)` (§16.11) |
| `lagrangian` | vector of node ids or `nothing` | `nothing`, which is the layer interfaces (and, under a correction, the nodes of §16.6's interfaces and held components) | Nodes that always move with the solid, beside the mesh's own |
| `closure` | `Symbol` or `nothing` | `nothing`, which is `:balance` on a line, `:column` on a mesh of quadrilaterals that declares its columns and `:potential` on every other mesh of two or three dimensions | The closure of a moving mesh. On two or three dimensions, one multiplier per cell with the node velocities of minimum lumped-volume norm that satisfy every cell's volume balance: `:column`, every node keeping to the direction of its column, on a mesh that declares its columns, each line of nodes along them held at one end; `:potential`, a node moving in every direction no wall holds, meant for a slab between slip walls and no model of a body shrinking freely on several sides. A line moves by its balance rows (`:balance`) and refuses any other. Refused where no closure moves the nodes: on a fixed mesh and under a `PrescribedCorrection` (§16.6) |
| `slip` | tuple of `tag => k` or `tag => :normal` pairs | `()` | On a mesh of two or three dimensions a closure moves, the walls the mesh slides along: on the nodes of `tag`, velocity component `k` held at zero, or the component along the normal every face of the tag shares, a plane wall at any angle (refused where the faces share none); refused on a line, on a fixed mesh and under a `PrescribedCorrection` |
| `surface` | `Symbol` or `nothing` | `nothing`, which is `:top` where the mesh has it | The boundary tag whose faces the solution's surface series read; a tag the mesh lacks is refused; it changes nothing in the solve |
| `back` | `Symbol` or `nothing` | `nothing`, which is `:bottom` where the mesh has it | The boundary tag whose faces the back series read (`back_temperature`, `back_heat_flux`) |
| `outflow` | `Symbol`, a collection of them, or `nothing` | `nothing`, every boundary tag | The boundary tags whose outflow is the numerator of `mass_loss_rate` and `extras.MLR_gauge`, whose denominators stay the surface's current and initial areas; a tag the mesh lacks is refused; it changes nothing in the solve |
| `snapshots` | a spacing, a vector of times, `Float64[]`, or `nothing` | `nothing`, the output times | On a mesh of two or three dimensions, the times at which the state is kept, read as `saveat` is (`Float64[]`: every accepted step), the state the solve ends on always; the fields of each through `snapshot(sol, k)`; refused on a line |
| `snapshot_file` | a path or `nothing` | `nothing`, in memory | On a mesh of two or three dimensions, a file the snapshots are written to as they are taken, read back with `open_snapshots`; a path that exists is refused, and so is the keyword on a line and in `parameter_sweep` |
| `probes` | `(name = point, …)` | `(;)`, none | On a mesh of two or three dimensions, named points of the reference mesh, each located once in the cell that holds it (a point in no cell is refused), whose cell temperature and concentrations `sol.probes[name]` records at every output time; the cell moves with the solid; refused on a line and under a prescribed mesh velocity |

An unknown keyword is an ordinary Julia `MethodError`. Chapter 8 explains each
keyword in context.

### 16.7.1 Behaviour, tolerances and outcomes

```julia
solve(problem::PyrolysisProblem; kwargs...) -> PyrolysisSolution
```

`solve` runs `validate_problem`, then
`setup(problem; ...)` with the keywords of §16.7.2 (its `time_scale` set to
`dt`), then `integrate(cp; ...)` with those of §16.7.3, and reconstructs the
solution at the saved times; on a mesh of two or three dimensions an observer of
the accepted steps records the series at the output times, each from a residual
evaluation of its own, and keeps the snapshots, leaving the steps as they are
without it. It never modifies `problem` or its mesh, so a
problem can be solved again or shared by the points of a sweep.

The absolute tolerances are set per row by `setup`, from `abstol`, `reltol`,
`threshold` and each cell's initial condensed mass `m_s,i(0)` (its total
initial mass when it holds no condensed mass, or 1 kg/m³ times its volume when
it starts empty):

| Row | Absolute tolerance |
|---|---|
| temperature | `abstol` [K] |
| enthalpy inventory (`energy_state = :enthalpy`) | `threshold · m_s,i(0) · c_p,ref · abstol` [J] |
| condensed component mass of cell `i` | `reltol · threshold · m_s,i(0)` [kg] |
| gas component mass | initial `pressure_tolerance · M_j · φ_i · V_i/(N_g R T_i)` [kg], supplemented by the proposed-state pressure norm |
| node position (a moving line, a prescribed mesh velocity) | `reltol · threshold · h_n,k` for coordinate `k`, `h_n,k` the smallest initial extent along axis `k` of the cells around node `n` (on a line the node distance); no relative share |
| node velocity (a moving line, a prescribed mesh velocity) | the position tolerance over `dt` |
| node position (two or three dimensions, the column and the potential closure) | `reltol · h_n,k`; no relative share |
| multiplier of cell `i` (the column and the potential closure) | `reltol · h_i² / dt`, `h_i` the cell's smallest initial extent |
| deformation gradient (`deformation = true`) | `reltol` |
| radiation row (`RADIATIVE_TRANSFER`) | `reltol` times the largest radiation arriving from outside over the time span or `σT⁴` of the hottest initial cell, whichever is larger (at least 1 W/m²) |
| conversion-history pair (lateral shrinkage, `history = true`) | the cell's condensed-mass tolerance |
| cross-section area and lateral rate (lateral shrinkage) | `reltol · A₀`; the smallest `reltol · threshold · h_n,k / dt` over the initial length the rate stretches, a line's thickness, a planar section's lateral extent or a meridian section's largest radius |

The pressure norm evaluates the proposed temperature, masses, pore volume
and geometry, including caloric inversion in the enthalpy formulation, and on a
moving mesh of any dimension asks no pressure error below the share of the pressure
the round-off of the cell's pore volume leaves unresolved, `16 eps(r) A_max/W`
(`r` the largest coordinate of the cell's nodes, `A_max` its largest face area, `W`
its pore volume; zero on a fixed mesh; §15.4.3). Gas
trial-guard scales follow those same evolving quantities. Tighten
`pressure_tolerance` and compare complete trajectories when qualifying a
solution; it is a local-error budget, not a global pressure bound.

The domain test rejects invalid masses, temperatures or geometry and checks
algebraic constraints. Every gas-bearing state, including sealed gas, must
have physical pore volume above twice the divisor floor plus its mass,
thermal and geometric uncertainty margin, in every cell that holds gas. The solve ends where a cell
reaches the end of the declared transport domain, and a post-event state
outside it fails. Repeated constraint rejections or an invalid fixed step
terminate with a diagnosed failure.

How a solve ends:

| `retcode` | `outcome` | Meaning |
|---|---|---|
| `:Success` | `:none` | reached `tspan[2]` (cells may have been deactivated on the way) |
| `:Terminated` | `:burned_out` | the last live cell was deactivated |
| `:Terminated` | `:min_thickness` | a moving mesh thinned below `min_thickness`; on a mesh of two or three dimensions `solve` warns, naming the line of nodes by its two ends and their tags, or the cell where the mesh declares no columns |
| `:Terminated` | `:invalid_cell` | on a moving mesh of two or three dimensions, a live cell is about to fold: the Jacobian determinant of its map at a corner fell to 0.05 of its mean over the corners (`extras.corner_fraction`); the solve ends at the crossing, located inside the step, and warns, naming the cell |
| `:Terminated` | `:interior` | a cell below the threshold lies beneath live cells it cannot leave through, a cavity; `solve` warns, naming the cell and the time |
| `:Terminated` | `:matrix_exhausted`, `:unsupported_endpoint_occupancy` | a cell reached the end of its transport domain (§7.5.2); the solve ends at the crossing and warns, naming the cell |
| `:Terminated` | `:misaligned` | on a fixed mesh of two or three dimensions, the gas transport's K-orthogonality defect passed 1° at an accepted state, where it depends on the state; on a moving mesh of two dimensions with gas transport, the share of a face's gas conductance along the grain that the two-point flux leaves out passed 0.3 (`gas.dropped_conductance`), or the alternation of the mesh's rows from one column to the next passed 0.2 (`extras.row_alternation`). The solve ends there and warns, naming the face and the angle, the share and the tilt of its row, or the alternation (§15.1.1). The two limits end a solve whose gas flux may be far off, and bound no error of one that runs on |
| `:Terminated` | `:none` | a callback of yours called `terminate!` |
| `:Failure` | `:none` | the domain test gave up, a fixed step left the physical domain, or a deactivation event left the state inadmissible or the node velocities inconsistent; `solve` warns with the reason |
| `:MaxIters` | `:none` | `maxiters` steps before the end |
| `:DtLessThanMin` | `:none` | the step fell below `dtmin`: every proposal was rejected, as where a boundary's surface solve fails in every proposal, and `solve` then warns with the failure's reason (§15.10) |
| `:DtLessThanMin` | `:pore_closure`, `:negative_gas_pressure`, `:negative_surface_pressure` | the step fell below `dtmin` while the domain test rejected a cell under gas transport; `solve` warns naming the cell (§8.3, §10.7) |
| `:DtLessThanMin` | `:invalid_cell` | the step fell below `dtmin` while on a moving mesh of two or three dimensions the domain test rejected a cell whose map has a non-positive Jacobian determinant at a corner, or on a meridian section a node whose radius lies below minus its position tolerance; `solve` warns naming the cell and the corner node, or the node and its radius |

A solve that stops early ends on the last state it accepted, which is saved.
`succeeded` and `completed` combine the two fields (§16.5.3). Chapter 15
covers the failures.

```julia
# Opaque cone sample, receding surface, surface cells deactivated as they burn out:
recorder = ConservationRecorder()
sol = solve(problem;
            use_ale = true,
            radiation_model = SURFACE_ABSORPTION,
            deactivation = true,
            min_thickness = 0.5e-3,
            abstol = 1e-9, reltol = 1e-7,
            callback = recorder)
audit = conservation_audit(sol, recorder)
```

### 16.7.2 `setup` keywords

```julia
setup(problem; kwargs...) -> PreparedProblem
```

| `setup` keyword | Default | Meaning |
|---|---|---|
| `energy_state`, `reltol`, `abstol`, `threshold`, `pressure_tolerance`, `use_ale`, `radiation_model`, `correction`, `lagrangian`, `deactivation`, `band`, `closure`, `slip`, `sources` | as in §16.7 | as in §16.7 |
| `time_scale` | `problem.dt_initial` | time scale of the node-velocity and multiplier tolerances [s]; `solve` passes its `dt` |
| `history` | `false` | carry the conversion-history pair (two or three dimensions; a lateral shrinkage law adds it on every mesh); the reactions feed it under a lateral shrinkage law alone, and without one `G_i` keeps its start value |
| `deformation` | `false` | carry the deformation gradient, the identity at the start (a moving mesh of two or three dimensions); on a meridian section the gradient in the section, the circumferential stretch following from the positions (`Pyrolysis.Meshes.hoop_stretch`) |

`history` and `deformation` apply to the meshes of two and three dimensions
only and are `setup`'s alone, which `solve` does not take; on a line
they are refused, as is `slip`, and `deformation` is refused on a fixed mesh. `setup`
returns a `PreparedProblem` with the fields `problem`, `def`
(the definition the residual reads: `layout`, `setup`, `kernels`, `closure`,
`sources`), `ws` (its buffers), `u0` (the consistent initial state), `reltol`,
`abstol` (the per-row vector), `jacobian` (the colored Jacobian cache), `T0`
and `m0` (the initial temperatures and masses) and `deactivation` (the
deactivation state, `nothing` without deactivation). Building the colored
Jacobian is the expensive part of `setup`.

### 16.7.3 `integrate` keywords

```julia
integrate(cp::PreparedProblem; kwargs...) -> PyrolysisSolution
```

| `integrate` keyword | Default | Meaning |
|---|---|---|
| `u0` | `cp.u0` | initial state; its algebraic rows must be consistent (`Pyrolysis.Integration.consistent_state!(u, cp.def, cp.ws, t)`), and an inadmissible one is refused, as is one with mass of a component in a cell whose region does not hold it |
| `maxiters`, `dt`, `adaptive`, `dtmin`, `dtmax`, `saveat`, `callback`, `min_thickness`, `integrator_policy`, `progress`, `surface`, `back`, `outflow`, `snapshots`, `snapshot_file`, `probes` | as in §16.7, with `dt = cp.problem.dt_initial` and `saveat = cp.problem.output_times` | as in §16.7 |
| `started` | `time()` | the wall-clock time the reported `solve_time` counts from |

Every call of `integrate` starts with every cell live, the layer times not yet
estimated and the caloric inversion from the set-up temperatures, so repeated integrations
of one `PreparedProblem` are bit-identical (Chapter 11, §11.8).

```julia
cp   = setup(problem; use_ale = true, radiation_model = SURFACE_ABSORPTION)
sol1 = integrate(cp)
sol2 = integrate(cp; integrator_policy = fbdf_policy())
```

---

## 16.8 Integrator, linear solver and Jacobian

See Chapters 8 and 11 and Technical Reference §15. The policy constructors,
`StructuredKLU`, `StructuredUMFPACK` and `SplitUMFPACK` are top-level exports.

### 16.8.1 Integrator policies

An integrator policy is an OrdinaryDiffEq method together with two rules of
its contract: the **restart** rule, the step proposed after an event that
modifies the state (`:solver_chosen` keeps the integrator's proposal,
`:forced_dt` proposes `DT_AFTER_EVENT = 1e-6` s, `:heuristic` proposes the
integrator's initial-step estimate at the state the event left), and the
**observer-flag** rule, what a read-only observer does with the integrator's
derivative-discontinuity flag (`:keep` leaves it raised, `:clear` clears it).
Each constructor takes the linear solver `ls` as its argument. Without it the
policy takes that of the mesh and its state when the integrator is built,
`default_linear_solver(topology, layout)` (§16.8.2); with it the policy keeps `ls` on
every mesh:

| Constructor | Method | Restart | Observer flag |
|---|---|---|---|
| `default_policy(ls)` | `rodas5p_policy(ls)` | `:heuristic` | `:clear` |
| `rodas5p_policy(ls; restart = :heuristic)` | `Rodas5P`, a Rosenbrock method: the colored Jacobian at every step, a linear solve per stage, no Newton iteration | any of the three | `:clear` |
| `fbdf_policy(ls)` | `FBDF`, variable-order backward differentiation with Newton iteration | `:forced_dt` | `:clear` |
| `kencarp4_policy(ls)` | `KenCarp4`, an ESDIRK method with Newton iteration, the raw error estimate | `:solver_chosen` | `:keep` |

Every policy differentiates the right-hand side in time by finite differences
(`AutoFiniteDiff()`) where its method needs that derivative; the Jacobian with
respect to the state is the colored one (§16.8.3). For the Newton-based
policies, after an accepted step whose nonlinear solves needed retries, the
next `FAILURE_MEMORY_STEPS = 20` accepted steps are held at or below
`FAILURE_MEMORY_GROWTH = 1.25` times that step; `Rodas5P` has no Newton
failures. A policy of your own is
`Pyrolysis.Integration.IntegratorPolicy(alg, restart, observer_flag, restart_dt)`
with an OrdinaryDiffEq method that accepts a mass matrix and a user Jacobian;
`restart` must be one of the three symbols and `observer_flag` `:keep` or
`:clear`. Only the three constructors are tested.

```julia
solve(problem)                                                     # default_policy(): Rodas5P, the mesh's solver
solve(problem; integrator_policy = fbdf_policy())
solve(problem; integrator_policy = kencarp4_policy())
solve(problem; integrator_policy = rodas5p_policy(; restart = :forced_dt))
solve(problem; integrator_policy = fbdf_policy(StructuredKLU()))   # KLU on every mesh
```

### 16.8.2 The linear solver

The default linear solver follows the mesh and its state,
`Pyrolysis.Integration.default_linear_solver(topology, layout)`:

| Linear solver | Default on | The solve of the integrator's matrix `W = J − M/(γΔt)` |
|---|---|---|
| `StructuredKLU(inner = KLUFactorization(check_pattern = false))` | a line | KLU on the entries of `W` that have counted at some step of the solve, above the round-off of their row in the unknowns' tolerances, the structure factored afresh only when that union of entries grows |
| `StructuredUMFPACK()` | a fixed mesh of two or three dimensions, and one under a prescribed mesh velocity | UMFPACK behind the same union, each grown union ordered by AMD under the symmetric strategy and each fresh `W` factored in full; no option |
| `SplitUMFPACK()` | a mesh of two or three dimensions the column or the potential closure moves | behind the same union, the block of the mesh's unknowns (the node positions, the multipliers or node velocities, and the deformation gradients) and the block of the physics' unknowns factored apart by UMFPACK, and GMRES on the union preconditioned by the two; no option |

`default_linear_solver(topology)`, without the state's layout (`cp.def.layout`), gives the
first two alone. A `SplitUMFPACK` solve takes at most `SPLIT_PRODUCTS = 10` products with
the union in its iteration, stopping where the iteration's estimate of the residual is
`SPLIT_TOLERANCE = 1e-9` of the right-hand side in the rows' units; it then forms the
solution's own residual with one product more and keeps the solution where that is within
`SPLIT_ACCEPT = 1e-8`. Otherwise it factors the whole union and takes that solution.
`statistics.linear_products` counts the products and `statistics.whole_factorizations` the
matrices factored whole (§16.5.4; §8.4, §11.4).

Each of the three is named as a policy's argument on any mesh. Any LinearSolve factorization
of a `SparseMatrixCSC` is accepted as well, and factors `W` with no union;
`UMFPACKFactorization()` and plain `KLUFactorization()` are the ones the test
suite runs. Repeated solves under each of the five are bit-identical;
`StructuredUMFPACK` and `SplitUMFPACK` hold the process's BLAS at one thread while they
factor, so their results do not depend on the thread count, which
`UMFPACKFactorization()`'s last bits follow (§8.4). The three of the table return a solution
that is not finite, with the code `Infeasible`, for a singular `W` and for a right-hand side
that is not finite.

```julia
using LinearSolve: UMFPACKFactorization

solve(problem; integrator_policy = default_policy(UMFPACKFactorization()))
solve(problem; integrator_policy = fbdf_policy(UMFPACKFactorization()))
```

The policy's argument is the linear solver (Chapter 11, §11.4).

### 16.8.3 The Jacobian

The Jacobian is colored sparse forward-mode automatic differentiation on a
sparsity pattern built from the mesh connectivity: a column coloring groups
columns with no row in common (a periodic tiling of the cells on a lattice of two or
three dimensions, and of its nodes beside them on a lattice of quadrilaterals the column
or the potential closure moves, where the tiling is valid and as small as the largest row;
the greedy coloring elsewhere, as on moving hexahedra, under a prescribed mesh velocity and
with `deformation = true`, §11.2.2), and one dual-number evaluation of the
residual per batch of up to 24 colors fills the matrix. It is exact to
round-off in every configuration, and there is no keyword or strategy to
choose. A dense forward-mode Jacobian is the reference the test suite holds it
against. A node coordinate the column or the potential closure never moves
(`Pyrolysis.Closures.held_positions(cp.def.closure)`) takes no color: its row is zero, so
its column multiplies nothing in a step, and the matrix keeps the column's diagonal alone, a
stored zero, where the dense reference holds the residual's partials. The building blocks
are in `Pyrolysis.ColoredJacobian` (and `Internal`):

| Function | Meaning |
|---|---|
| `jac_prototype(cj)` | the pattern's sparse matrix with zero values, `cj = cp.jacobian` |
| `jacobian!(J, cj, u, t)` | the colored Jacobian at `(u, t)`, written into `J` |
| `jacobian_pattern(def)` | the Boolean sparsity pattern of a definition, `def = cp.def` |
| `color_count(def)` | the number of colors of the coloring the cache uses |
| `dense_jacobian(def, ws, u, t)` | the dense forward-mode reference |
| `missing_entries(J_ref, pattern)` | the structurally nonzero entries of `J_ref` the pattern lacks |
| `compare_entries(J, J_ref; rtol = 1e-12, atol = 0.0)` | `(; passed, max_abs_dev, worst_ratio, worst_index)`, each entry tested against a floor of its row's largest magnitude |

```julia
using Pyrolysis.Internal: jac_prototype, jacobian!, dense_jacobian, compare_entries

cp = setup(problem)
t0 = cp.problem.tspan[1]
J = jac_prototype(cp.jacobian)
jacobian!(J, cp.jacobian, cp.u0, t0)
compare_entries(J, dense_jacobian(cp.def, cp.ws, cp.u0, t0)).passed   # true
```

Chapter 11 (§11.2, §11.7) describes the pattern and the check on a state after
deactivation. A cell row reaches the cells within one face of it, or two where a kernel
reads a neighbour's neighbour: the relative fluxes of a correction, and on a mesh of two
or three dimensions the conduction's part along the faces, which reads the neighbours'
gradients. On a fixed mesh of two or three dimensions aligned with the transport (at
every face that carries heat or gas, the conductivity and, where gas moves, the gas
transport coefficients carry the flux along the line its two-point flux is taken along,
whatever the state) the conduction and the thermal boundary take their two-point form
(`Pyrolysis.Kernels.TwoPoint`): no cell fits a gradient, no face carries a part along
it, and the cell rows reach one face, with gas transport or without (§11.2.1).

---

## 16.9 Parameter sweeps

See Chapter 12. `parameter_sweep` is a top-level export.

```julia
parameter_sweep(problem, grid; modify, extract = identity,
                parallel = nworkers() > 1, solve_kwargs...) -> Vector
```

| Argument | Meaning |
|---|---|
| `problem` | the base problem, never modified |
| `grid` | any iterable of parameter points (a vector of NamedTuples, `Iterators.product(...)`, …), collected before the sweep |
| `modify` | `(problem, point) -> problem`, returning a fresh problem (it may share the base problem's mesh, which a solve never changes); required, an `ArgumentError` without it |
| `extract` | `solution -> result`; with workers, prefer a small NamedTuple to a whole solution |
| `parallel` | `Distributed.pmap` over the workers, by default whenever there is more than one; otherwise a serial `map` |
| `solve_kwargs...` | passed to every `solve` |

The results come back in the grid's order. The workers need the package and
the definitions `modify` and `extract` use (`@everywhere`). Since there is no
copy-with-overrides constructor, `modify` rebuilds what it changes:

```julia
using Distributed
addprocs(4)
@everywhere using Pyrolysis

grid = [(A = a, E = e) for a in (1e12, 1e13, 1e14), e in (1.5e5, 2.0e5)]

@everywhere function modify(problem, p)
    m = problem.material
    reaction = Reaction(:decomp, 1 => 2; A = p.A, E = p.E, h = 2e5)
    material = Material(; name = m.name, components = m.components,
                        reactions = (reaction,), mixing = m.mixing,
                        lateral_shrinkage_law = m.lateral_shrinkage_law,
                        depletion_limiter = m.depletion_limiter,
                        gas_viscosity = m.gas_viscosity, gas_transport = m.gas_transport)
    return PyrolysisProblem(; mesh = problem.mesh, material, bc_set = problem.bc_set,
                            T_initial = problem.T_initial, ξ_initial = problem.ξ_initial,
                            tspan = problem.tspan, dt_initial = problem.dt_initial,
                            output_times = problem.output_times)
end
@everywhere extract(sol) = (peak_T = maximum(sol.surface_T),
                            final_mass = sol.extras.total_mass[end])

results = parameter_sweep(problem, grid; modify, extract)
```

A problem with regions is rebuilt with `regions = problem.regions` and
`interfaces = problem.interfaces` in place of `ξ_initial` (§16.5.1): its mesh
carries the interfaces' tags, and `setup` refuses it without them. A problem with
an orientation is rebuilt with `orientation = problem.orientation`.

---

## 16.10 Sensitivity analysis

See Chapter 13 and Technical Reference §17. There is no sensitivity function:
sensitivities are finite differences of whole solves, on problems that a
closure `p_inject(base, θ)` rebuilds from a parameter vector, the same pattern
as `modify` in §16.9. No derivative is taken through `solve`.

```julia
θ0 = [log(8.5e12), 188e3]                  # ln A, E
function p_inject(prob, θ)
    m = prob.material
    rxn = Reaction(:decomp, 1 => 2; A = exp(θ[1]), E = θ[2], h = 870e3)
    mat = Material(name = m.name, components = m.components,
                   reactions = (rxn,), mixing = m.mixing,
                   gas_viscosity = m.gas_viscosity, gas_transport = m.gas_transport)
    return PyrolysisProblem(mesh = prob.mesh, material = mat, bc_set = prob.bc_set,
                            ξ_initial = prob.ξ_initial, tspan = prob.tspan,
                            output_times = prob.output_times)
end
y(θ) = solve(p_inject(problem, θ); reltol = 1e-7, abstol = 1e-9).extras.total_mass[end]

h = 2e-3                                   # relative step
dy = [(y(θ0 .* (1 .+ h .* (1:2 .== k))) - y(θ0 .* (1 .- h .* (1:2 .== k)))) /
      (2h * θ0[k]) for k in 1:2]           # central differences ∂y/∂θ_k
```

| Choice | Guidance |
|---|---|
| step and tolerance | choose them per case by a convergence check: central differences at relative steps of 1, 2, 4 and 8e-3 at two tolerances (reltol 1e-7 and 1e-8, `abstol` scaled with it), and take a value where the Richardson extrapolants of successive steps agree within 5 % and the two tolerances agree (Chapter 13, §13.4) |
| parallel | `parameter_sweep` over the perturbed parameter vectors (Chapter 13, §13.5) |
| events | a deactivation's time is a smooth function of the parameters, but an objective that samples the solution at fixed times across it is rough on the scale of one sample interval; the convergence check excludes such steps (Technical Reference §17) |
| qualify | transport support changes, endpoint blends and local interface roots before differentiating outputs |

---

## 16.11 Deactivation and the correction

See Chapter 10 and Technical Reference §11 and §14. The correction types are
top-level exports; deactivation is switched by `solve` keywords.

### 16.11.1 Keywords

| Keyword | Default | Effect |
|---|---|---|
| `deactivation` | `false` | deactivate the cells of a line whose reactive inventory, the mass of every reaction's condensed reactant, falls below `threshold` of its reference |
| `threshold` | `1e-2`; `conversion_threshold/10` at an order other than one | `ε_m`; a cell that starts without condensed mass or without reactive lineage, or that keeps a hundredth or more of its volume once converted, never deactivates |
| `band` | `max(threshold, 0.1)` when the equidistribution correction moves a layer and on a fixed mesh, else `threshold` | `ε_band` in `[threshold, 1)` |
| `correction` | the rule of §16.6 | `NoCorrection()`, `EquidistributionCorrection(...)` or `PrescribedCorrection(w)` |
| `lagrangian` | the layer interfaces | node ids that always move with the solid |
| `use_ale` | `false` | a moving mesh, which the correction requires |
| `min_thickness` | `1e-6` m | the thickness stop of a moving mesh |

How a deactivation proceeds (`deactivate!`, `Pyrolysis.Deactivation`): on a moving
mesh the outermost cell below `ε_m` goes, with the contiguous live cells around it
below `ε_band`, in one merge into the live cell beneath the run, or, for a run from
the innermost cell under spent cells, into the live cell above it; the receiver
takes their inventories and volume, nothing is lost, and the live cells above the
run move down into its slots. On a fixed mesh cells leave from the exposed side only:
the outermost live cell while it is below `ε_m`, or a cell below `ε_m` with the spent
cells above it, each below `ε_band`: the receiver keeps its volume and takes the condensed
inventories, and the dead cells' gas is vented and recorded on the events. A dead
cell's rows become identity rows, the boundary conditions move to the face of the
outermost live cell, and the state length and the Jacobian's pattern never change.
Each event is located at the first time a live cell's reactive inventory reaches its
threshold and applied there, the threshold and the band widened by `reltol`; at
the end of every step the cells below the threshold go in one event, the safety
net for a crossing the location does not see. The outcomes are those of
§16.7.1. The supported envelope of these parameters is Chapter 10, §10.9; for a
layer of mixed composition use `threshold = 3e-3`.

### 16.11.2 The correction types

```julia
NoCorrection()

EquidistributionCorrection(; τ = ActivationTime(), activation = (0.3, 0.1),
                             layers = :vanishing)

ActivationTime(; λ = 1.8)

PrescribedCorrection(w)
```

| Name and keyword | Meaning | Default |
|---|---|---|
| `NoCorrection()` | the mesh moves with the solid, `c = 0` | — |
| `EquidistributionCorrection` `τ` | the layer's equidistribution time `τ_eq` [s]: an `ActivationTime` rule, or one positive number for every layer | `ActivationTime()` |
| `activation` | `(r_hi, r_lo)`, `0 < r_lo < r_hi`, `r_hi < 1` under `ActivationTime()`: a cell's switch is zero while it keeps at least `r_hi` of its initial thickness and one at and below `r_lo` | `(0.3, 0.1)` |
| `layers` | `:vanishing` moves only the layers deactivation can remove; `:all` every layer | `:vanishing` |
| `ActivationTime` `λ` | `λ_τ`: each estimate of the layer's `τ_eq` is `λ_τ` times its thickness `L_layer` over its thinning rate, both taken when a cell first falls below `r_hi` and again below `r_lo` (§10.5.3) | `1.8` |
| `PrescribedCorrection` `w` | the mesh velocity `w(x, t)` [m/s] over a solid at rest (verification); needs a non-reacting material and no deactivation | required |

The correction requires `use_ale = true`. Under an equidistribution correction
every layer interface (an interior node between cells that start with different
condensed components) must be a Lagrangian node; the default `lagrangian` lists
exactly those nodes. A layer deactivation cannot remove keeps its mesh with the
solid unless `layers = :all`.

```julia
# The installed correction, written out:
sol = solve(problem; use_ale = true, deactivation = true,
            correction = EquidistributionCorrection(τ = ActivationTime(λ = 1.8)))

# The mesh with the solid (no correction) and a band of the threshold's width:
sol = solve(problem; use_ale = true, deactivation = true,
            correction = NoCorrection(), band = 1e-2)
```

### 16.11.3 Constants and building blocks

| Name | Value | Submodule |
|---|---|---|
| `CORRECTION_BAND` | `0.1`, the default band under a moving correction and on a fixed mesh | `Pyrolysis.Integration` |
| `ACTIVATION_TIME_FACTOR` | `1.8`, the default `λ_τ` | `Pyrolysis.Closures` |
| `EQUIDISTRIBUTION_TIME` | `720.0` s, a fixed time for `EquidistributionCorrection(τ = …)` | `Pyrolysis.Closures` |
| `DT_AFTER_EVENT` | `1e-6` s, the `:forced_dt` restart step | `Pyrolysis.Integration` |
| `residues(material)` | per component, the condensed mass fraction left after complete conversion | `Pyrolysis.Closures` |
| `retained_volumes(material, T)` | per component, the volume left per unit of its mass after complete conversion, which decides whether a cell is tested at an order other than one (§10.4) | `Pyrolysis.Closures` |
| `top_live_cell(layout)` | the outermost live cell (zero when none) | `Pyrolysis.Deactivation` |
| `replay_events!(cells, layout, t)` | set the layout's mask to the one a state saved at `t` had, `cells = cp.deactivation` | `Pyrolysis.Deactivation` |
| `DeactivationEvent` | one deactivated cell (§16.5.4) | `Pyrolysis.Deactivation` |

---

## 16.12 Conservation

See Chapter 9 (§9.8) and Technical Reference §16. `ConservationRecorder` and
`conservation_audit` are top-level exports.

```julia
ConservationRecorder()                       # pass as solve's `callback`
conservation_audit(sol[, recorder]) -> (; method, mass, energy)
```

`ConservationRecorder()` is a read-only observer: over each accepted step it
integrates the live region's mass outflow and enthalpy rate (in the inventory
form under KenCarp4 and Rodas5P by the integrator's own quadrature over the
step's stages, otherwise by three-point Gauss–Legendre quadrature on the step's
interpolant, up to the time where an event ends the step early), and it records
the live inventories at the start and after every step. Its fields are
`mass_outflow` [kg], `energy_inflow` [J], `initial` and `final` (each `(energy,
mass)`) and `steps`. A step a callback of yours ends early cannot be accounted
for; its integrals become `NaN`.

`conservation_audit` returns `method` (`:recorder`, or `:trapezoid` without a
recorder, the trapezoid rule over the saved series from the first to the last
saved state) and, for `mass` and `energy` each, the NamedTuple:

| Field | Meaning (mass in kg, energy in J) |
|---|---|
| `initial`, `final` | the live inventories at the start and the end |
| `change` | `final − initial` |
| `inflow` | the time integral of the rate entering the live region: the negated mass outflow; the enthalpy rate |
| `lost` | what the deactivation events took out: their lost masses; their lost enthalpy and caloric regularization |
| `defect` | `change − inflow + lost`, zero for an exact ledger |
| `relative` | `defect` over the largest magnitude among `change`, `inflow` and `lost` |

```julia
recorder = ConservationRecorder()
sol = solve(problem; use_ale = true, deactivation = true, callback = recorder)
audit = conservation_audit(sol, recorder)
audit.mass.relative, audit.energy.relative
```

The series behind the trapezoid are `sol.extras.live_mass`, `live_energy`,
`mass_outflow` and `energy_rate` (§16.5.4). The masses are the states, so
mass is conserved exactly whatever the tolerance; the energy ledger closes in
both energy forms (Technical Reference §16). Under the split linear solve (§16.8.2) a
ledger that otherwise closes to round-off closes to the residual that solve accepts.

The residual itself is reachable for custom loops:
`Pyrolysis.Assembly.residual!(du, u, cp.def, t, cp.ws)` writes the row
derivatives of the state `u` at time `t` into `du`, and fills the derived state
`cp.ws.derived` (`T`, `ξ`, `m`, `V`, `x`, …); `Pyrolysis.Outputs.ledger_rates`
and `live_inventories` evaluate the ledger's rates and inventories from it
(Chapter 11, §11.8).

---

## 16.13 Default-value reference

The defaults built into the package, in one place. The physics is in the noted
Technical Reference chapter.

### 16.13.1 `solve`, `setup` and `integrate`

| Keyword | Default |
|---|---|
| `energy_state` | `:temperature` |
| `abstol` / `reltol` | `1e-8` (K) / `1e-6` |
| `pressure_tolerance` | `1.0` Pa |
| `threshold` | `1e-2`; `conversion_threshold/10` at an order other than one |
| `maxiters` | `1_000_000` |
| `dt` | `problem.dt_initial` |
| `adaptive` | `true` |
| `dtmin` / `dtmax` | `1e-12` / `Inf` |
| `saveat` | `problem.output_times` |
| `callback` | `nothing` |
| `progress` | `false` |
| `use_ale` | `false` |
| `min_thickness` | `1e-6` m |
| `radiation_model` | `SURFACE_ABSORPTION` |
| `integrator_policy` | `default_policy()`: `Rodas5P` with the heuristic restart and the mesh's linear solver (`StructuredKLU()` on a line; on two or three dimensions `SplitUMFPACK()` where the column or the potential closure moves the mesh, `StructuredUMFPACK()` on a fixed mesh and under a prescribed mesh velocity) |
| `sources` | `NoSources()` |
| `deactivation` | `false` |
| `band` | `max(threshold, 0.1)` under a correction that moves a layer and on a fixed mesh, else `threshold` |
| `correction` | `EquidistributionCorrection()` where the mesh moves, deactivation is on and a cell can vanish; else `NoCorrection()` |
| `lagrangian` | the layer interfaces under the equidistribution correction, and under a correction the nodes of interfaces with a finite contact conductance or a seal and between regions holding different components; else none |
| `surface`, `back` | `:top`, `:bottom` where the mesh has them; else `nothing` |
| `outflow` | `nothing`: every boundary tag |
| `closure` | `:balance` on a line; `:column` on a mesh of quadrilaterals that declares its columns; `:potential` on every other mesh of two or three dimensions |
| `slip` | `()` |
| `snapshots` | `nothing`: the output times |
| `snapshot_file` | `nothing`: in memory |
| `probes` | `(;)`: none |
| `setup`'s `time_scale` | `problem.dt_initial` |
| `setup`'s `history`, `deformation` | `false` |

### 16.13.2 Components, materials and reactions

| Quantity | Default |
|---|---|
| `SolidComponent` `ε`, `α`, `λ`, `κ` | `0.9`, `0.0`, `nothing`, `0.0` |
| `LiquidComponent` `ε`, `α`, `λ`, `κ` | `0.95`, `0.0`, `nothing`, `0.0` |
| `GaseousComponent` `ε`, `α` | `0.0`, `0.0` |
| `absorptivity` (solid, liquid) | `nothing` (Kirchhoff, `a_j = ε_j(T)`) |
| `ρ_intrinsic` | `= ρ` (no pure-phase pores) |
| `validate_properties` | `true` |
| `Reaction` `yields`, `n`, `T_min`, `T_max`, `gate_width`, `basis` | `(1.0,)`, `1.0`, `0.0` K, `Inf`, `1.0` K, `nothing` |
| `MixingSpec` `β`, `length_scale` | `0.5`, `NaN` |
| `MaterialMixing` `k`, `λ`, `κ` | `WEIGHTED`, `PARALLEL`, `WEIGHTED`, each `β = 0.5` |
| `Material` `reactions`, `phase_changes`, `lateral_shrinkage_law` | `()`, `()`, `nothing` |
| `PhaseChange` `saturation`, `latent_heat`, `exchange_rate` | `WATER_SATURATION`, `2.4417e6` J·kg⁻¹, `1e3` s⁻¹ |
| `CASTIsotherm`, `ActivityFunction` `δ`, `X0`; `FreeLiquid` `X0` | `0.01`, `1e-4`; `1e-4` |
| `Material` `depletion_limiter` | `DepletionLimiter()`: `threshold = 1.0` kg·m⁻³, `join = 1.0`, `base_scale = 1e-8` kg·m⁻³, `enabled = true` |
| `Material` `gas_viscosity` | `SutherlandProperty()`: `μ_ref = 1.716e-5` Pa·s, `T_ref = 273.15` K, `S = 110.4` K |

### 16.13.3 Boundary conditions

| Quantity | Default |
|---|---|
| `ConvectiveBC` `blowing` | `NoBlowing()` |
| `RadiativeBC` `ε`, `F` | `nothing` (the effective emissivity), `1.0` |
| `RadiativeFluxBC` `absorptivity` | `nothing` (the effective absorptivity, the effective emissivity unless a component sets `absorptivity`) |
| `RadiativeFluxBC` `distribution` | `Diffuse()` |
| `Cone` `directions` | `3` |
| `BoundaryConditionSet` `thermal` / `mass` / `symmetry` | `(;)` / `(;)` / `()`: a tag the set does not name is `AdiabaticBC()` and `ImpermeableBC()`, and no tag is a symmetry plane |
| `background_gas_concentration` `P` | `101325.0` Pa |
| `AmbientGasBC` `film` | `AnalogyFilm()` |
| `LumpedTransfer` `endpoint`, `blend` | `nothing`, `(1e-4,1e-3)` |
| `CouetteFilm` `λ` | `0.5` |
| `PropertyRatioFilm` `n_Γ` | `0.6` |
| `PoolingFilm` `n_Γ`, `n_D`, `g`, `ψ0`, `Λc`, `Λw` | `0.6`, `0.6`, `10.9e-3` kg/(m² s), `0.577`, `0.383`, `0.102` |
| `GasSpecies` `μ`, `V_D`, `D`, `T_range` | `nothing` (Eucken), `NaN`, `nothing` (Fuller), `(200.0, 3000.0)` K |

### 16.13.4 Problem and mesh

| Quantity | Default |
|---|---|
| `PyrolysisProblem` `T_initial` | `z -> 300.0` |
| `PyrolysisProblem` `ξ_initial` | the first component, if a solid, at its density at 300 K; the others zero |
| `PyrolysisProblem` `regions`, `interfaces` | `nothing`, `nothing` |
| `PyrolysisProblem` `orientation` | `nothing`: isotropic conduction and gas transport on a mesh of two or three dimensions |
| `rings_about` `grain` | `3`: the third direction, on a mesh of two dimensions the one it does not resolve |
| `Region` `ξ_initial`, `components` | `(;)` (every component zero), `:all` |
| `Contact` `conductance`, `gas` | `Inf` (perfect contact), `:open` |
| `PyrolysisProblem` `dt_initial` | `1e-4` s |
| `PyrolysisProblem` `output_times` | `min(101, max(11, round((t_end − t_start)/dt_initial/100)))` evenly spaced times over `tspan` |
| mesh `coordinates` | `Planar()` |
| mesh `cross_section` | on a line `1.0` (planar, m²), `1.0` (cylindrical, m), `4π` (spherical, sr); on a mesh of quadrilaterals `1.0` (planar depth, m) and `2π` (cylindrical, the wedge angle of a meridian section, rad); `1.0` on hexahedra |
| mesh `bottom`, `top`, `fixed`, `lagrangian`, `material_axis` | `:bottom`, `:top`, `false`, `Int[]`, `nothing` |
| `box_mesh`, `cell_mesh`, `annulus_mesh`, `sector_mesh` `pinned` | `nothing`: on a box the side its columns start from, none where that is the axis `r = 0`; on a `cell_mesh` the faces tagged `:bottom` where the mesh has that tag, else none; none on a polar mesh |
| `box_mesh`, `cell_mesh` `columns` | `nothing`: a box's last axis, or none where its `transform` bends the lines; none on a `cell_mesh` (a `sector_mesh` declares its rays, an `annulus_mesh` none) |
| `stretched_mesh` `stretch_from` | `:top` |

### 16.13.5 Correction, integrator and linear solver

| Quantity | Default |
|---|---|
| `EquidistributionCorrection` `τ`, `activation`, `layers` | `ActivationTime()`, `(0.3, 0.1)`, `:vanishing` |
| `ActivationTime` `λ` | `1.8` |
| `CORRECTION_BAND` | `0.1` |
| `rodas5p_policy` `restart` | `:heuristic` |
| `DT_AFTER_EVENT` (`:forced_dt` restart) | `1e-6` s |
| `FAILURE_MEMORY_GROWTH`, `FAILURE_MEMORY_STEPS` | `1.25`, `20` |
| `MAX_CONSTRAINT_REJECTIONS` | `50` |
| `StructuredKLU` `inner` | `KLUFactorization(check_pattern = false)` |
| the most products with `W` of a `SplitUMFPACK` solve's iteration, the check of its solution taking one more | `SPLIT_PRODUCTS = 10` (`Pyrolysis.Integration`) |
| the iteration's estimate of the residual at which it stops, over the right-hand side's, rows in units of the diagonal times the row's tolerance | `SPLIT_TOLERANCE = 1e-9` (`Pyrolysis.Integration`) |
| the solution's own residual, in the same units, above which `W` is factored whole | `SPLIT_ACCEPT = 1e-8` (`Pyrolysis.Integration`) |
| colors per dual-number batch of the Jacobian | up to `24` |

### 16.13.6 Kernel constants and limits

| Quantity | Value | Name (submodule) | TR |
|---|---|---|---|
| property bracket: law argument clamp, constructor validation range, the trial temperature of the kernels | `[200, 3000]` K | `T_PROPERTY_MIN`, `T_PROPERTY_MAX` (`Materials`) | §4 |
| width of the smooth trial-temperature clamp at the bracket ends | `1.0` K | `TRIAL_TEMPERATURE_WIDTH` (`Materials`) | §12 |
| surface-temperature Newton tolerance / iterations | `1e-10` / `50` | keywords of `solve_boundary_temperature!` (`BoundaryConditions`) | §12 |
| `DirichletThermalBC` conductance inside a combination | `1e8` W·m⁻²·K⁻¹ | — | §12 |
| pore-fraction divisor floor (both gas models) | `1e-12` | `POROSITY_FLOOR` (`Physics`) | §9 |
| admissible pore margin | raw porosity greater than twice the divisor floor plus mass/thermal/geometry uncertainty | initial, proposed and post-event checks | §9 |
| smooth floor on a cell's heat capacity `Σ_j m_ij c_p,j` | `RHO_CP_FLOOR · Vᵢ(0)`, `RHO_CP_FLOOR = 1e3` J·m⁻³·K⁻¹ | `RHO_CP_FLOOR` (`Materials`) | §5 |
| cell-conductivity floor of the gas transport and the gas-bearing boundary, on a mesh of more dimensions applied to the conductivity along the face normal `n·K·n` after the sum over the material axes (conduction reads the unfloored conductivity) | `1e-6` W·m⁻¹·K⁻¹ | `CONDUCTIVITY_FLOOR` (`States`) | §5 |
| cell-volume floor | `1e-8 · Vᵢ(0)` | `VOLUME_FLOOR_FRACTION` (`States`) | §13 |
| floors of a collapsed face or cell on a mesh of two or three dimensions, `ℓ = 1e-8 · h` with `h` the mesh's `reference_length` | an area vector per unit measure shorter than `√2 ℓ^(D−1)` (on a meridian section the edge, shorter than `√2 ℓ`) floored smoothly at `ℓ^(D−1)`; a cell's centre guarded within `2 · 1e-8 · h^D` of a zero volume per unit measure (the section's area on a meridian section) | `LENGTH_FLOOR_FRACTION` (`Meshes`) | §13 |
| face-area floor of the relative fluxes on a meridian section | `1e-8` of each face's reference area; a face of zero reference area (on the axis) carries none | `AREA_FLOOR_FRACTION` (`Kernels`) | §11 |
| a material's frame at a face centre | every entry of `QᵀQ − I` at most `1e-8`; the frame used as given | `FRAME_TOLERANCE` (`Problem`) | §7 |
| principal-direction tests under an orientation, at a face that takes the mirror datum (in either form of the conduction) and, on a meridian section, at every face | the face's normal, and on a meridian section the azimuth, a principal direction of each group of axes that share a conductivity law (both also of each that shares a gas transport law, where gas moves), in the frame at the face, within an absolute `1e-8`; at a mirror face at the start `\|K n − (n·K n) n\| ≤ 1e-8 \|K n\|`, with the conductivities of the face's cell at the initial temperature and composition; a pooling film's face, on a fixed mesh of more dimensions, has `n_D ≥ 1 − 1e-8` along the last coordinate direction | `MIRROR_PRINCIPAL_TOLERANCE` (`Integration`) | §12 |
| K-orthogonality of the gas transport on a mesh of more dimensions | the largest angle at the faces that carry gas between `C n` and the line of the two-point flux (§9.3): at most 1° at the start (`setup`) on a fixed and on a moving mesh, reported above `1e-8` rad; past 1° at an accepted state of a fixed mesh where it depends on the state, the solve ends `:misaligned` | `GAS_ORTHOGONALITY_TOLERANCE` (`Integration`) | §13 |
| dropped conductance of the gas transport on a moving mesh of two dimensions | past `0.3` of a face's conductance along the grain at an accepted state the solve ends `:misaligned`: rows tilted by 17° for a material that conducts alike in every direction, by 72° for a grain along the rows, or along the columns, that conducts ten times better along than across | `DROPPED_CONDUCTANCE_LIMIT` (`Integration`) | §13 |
| alternation of the rows of a moving mesh of two dimensions that moves gas | past a slope of `0.2` (11.3°) from one column to the next at an accepted state the solve ends `:misaligned` | `ROW_ALTERNATION_LIMIT` (`Integration`) | §13 |
| corner fraction of a live cell of a moving mesh of more dimensions | a start at or below `0.05` is refused, and a solve ends `:invalid_cell` where it falls to `0.05` | `CORNER_FRACTION_LIMIT` (`Integration`) | §11 |
| straight columns of a mesh that declares them | at every node, the sweep vector of a side between two columns has at most `1e-10` of its length along the column | — | §13 |
| aligned faces, the two-point form | at every face that carries heat or gas, for each group of axes that share their laws, `Σ_{a∈g} p_a (p_a·n)` of norm at most `1e-10`, or within a sine of `1e-10` of the line of the two-point flux; a side whose `\|C n\|` is at most `1e-10` of its largest coefficient along the axes counts no K-orthogonality defect | `ALIGNED_TOLERANCE` (`Kernels`) | §13 |
| frame turn across a face where gas moves | the projector of each group of axes at the two cell centres of an interior face differs by at most `√2 sin 50°` in the Frobenius norm, the frame turning by at most 50° | `FRAME_TURN` (`Integration`), `sind(50)` | §7 |
| pore round-off of the pressure-error norm | on a moving mesh the share `16 eps(r) A_max/W` of a cell's pressure, `r` the largest coordinate of its nodes, `A_max` its largest face area, `W` its pore volume; zero on a fixed mesh | `PORE_VOLUME_ROUNDOFF = 16` (`Integration`) | §13 |
| a convected axis of the material's frame on a moving mesh | its squared length floored smoothly at `1e-16`, so that the frame stays finite where a trial state collapses the mesh | `AXIS_FLOOR` (`States`) | §7 |
| a plane's shared normal: a symmetry tag of a moving mesh, a `slip` wall held by `:normal` | `\|n_f·n\| ≥ 1 − 1e-12` on every face `f` of the tag at the reference positions, `n` the normal of its first face, or a coordinate axis `k` where `\|n_k\| ≥ 1 − 1e-12` on every one; a coordinate axis alone under a prescribed mesh velocity and under a lateral shrinkage law | — | §11 |
| a wall against a column, under the column closure on columns given node by node or a wall at an angle | the squared part of the wall's normal along the column at most `1e-12` (the wall holds the column in its plane) or at least `1 − 1e-12` (it holds the column's node at rest), refused between | — | §11 |
| radius test of a moving meridian section | a node's radius below minus its radial position tolerance is rejected | — | §15 |
| gas-viscosity floor | `1e-12` Pa·s | `MU_FLOOR` (`Properties`) | §5 |
| temperature floor of the Chapman–Enskog diffusivity (the blowing models) | `100` K | `T_GAS_PROPERTY_FLOOR` (`Properties`) | §12 |
| thermal-property mixing-weight blend window (matrix volume fraction) | `1e-4 … 1e-3` | `MIXING_BLEND_LO`, `MIXING_BLEND_HI` (`Properties`) | §5 |
| gas-transport endpoint blend window (condensed matrix occupancy) | `(1e-4,1e-3)` by default | `LumpedTransfer` / `DustyGas` keyword `blend` (`Materials`) | §9 |
| Kozeny constant | `180` | — | §5 |
| clamp band of the column conversion before the lateral law | `1e-3` outside `[0, 1]` | `LATERAL_CLAMP_WIDTH` (`Closures`) | §10 |
| reference temperature `T_ref` | `298.15` K | `T_REF` (`Materials`) | §2 |
| reference pressure `P_ref` | `101325` Pa | `P_REF` (`Materials`) | §2 |
| gas constant `R_g` | `8.31446261815324` J·mol⁻¹·K⁻¹ | `R_GAS` (`Materials`) | §2 |
| Stefan–Boltzmann constant `σ` | `5.670374419e-8` W·m⁻²·K⁻⁴ | `STEFAN_BOLTZMANN` (`Materials`) | §2 |

---

## 16.14 Quick import cheat-sheet

| You want | Reach it through |
|---|---|
| components, `Material`, `Reaction`, `DepletionLimiter`, property types, `PerAxis`, `along_axis`, mixing rules, `RadiationModel` | top level (`using Pyrolysis`) |
| `PhaseChange`, the activity laws, `WATER_SATURATION`, `equilibrium_vapour_pressure`, `equilibrium_vapour_concentration` | top level |
| condition types, `BoundaryConditionSet`, `thermal_condition`, `mass_condition`, `AtFace`, blowing models, `GasSpecies`, `background_gas_concentration` | top level |
| `uniform_mesh`, `stretched_mesh`, `line_mesh`, `box_mesh`, `cell_mesh`, `annulus_mesh`, `sector_mesh`, `Planar`, `Cylindrical`, `Spherical` | top level |
| `PyrolysisProblem`, `Region`, `Contact`, `grain_along`, `rings_about`, `validate_problem`, `solve`, `setup`, `integrate`, `PreparedProblem`, `parameter_sweep` | top level |
| `PyrolysisSolution`, `SolverStatistics`, `GasDiagnostics`, the accessors, `ConservationRecorder`, `conservation_audit`, `gas_species_audit` | top level |
| `gas_orthogonality`, `dropped_conductance`, `exchanging_faces`, `steady_direction`, `TwoPoint`, `face_peclet` | `Pyrolysis.Kernels` |
| `SnapshotStore`, `snapshot`, `snapshot_times`, `open_snapshots`, `probe`, `line_profile`, `boundary_distribution`, `contour`, `write_vtk` (its method with `using WriteVTK`) | top level |
| `NoCorrection`, `EquidistributionCorrection`, `ActivationTime`, `PrescribedCorrection`, the policies, `StructuredKLU`, `StructuredUMFPACK`, `SplitUMFPACK` | top level |
| `UMFPACKFactorization`, `KLUFactorization` | `LinearSolve` (`using LinearSolve: …`) |
| `initial_fields`, the profile helpers, `held_components` | `Pyrolysis.Problem` |
| `n_cells`, `n_nodes`, `n_faces`, `boundary_tags`, `boundary_faces`, `interior_tags`, `interior_faces`, `axis_faces`, `geometry!`, `node_lines`, `corner_fraction`, `row_alternation`, `hoop_stretch` | `Pyrolysis.Meshes` |
| `n_components`, `n_phase_changes`, `per_axis`, `conductivity_groups`, `transport_groups`, `activity`, `sorption_heat`, the physical constants, `T_PROPERTY_MIN`, `T_PROPERTY_MAX` | `Pyrolysis.Materials` |
| `moisture_content`, `phase_change_rate`, `phase_change_heat` | `Pyrolysis.Physics` |
| `SolutionExtras`, `ledger_rates`, `live_inventories` | `Pyrolysis.Outputs` |
| `DeactivationEvent`, `replay_events!`, `top_live_cell` | `Pyrolysis.Deactivation` |
| `residual!`, `VolumetricSources`, `NoSources` | `Pyrolysis.Assembly` |
| `jac_prototype`, `jacobian!`, `dense_jacobian`, `compare_entries`, `missing_entries` | `Pyrolysis.ColoredJacobian` |
| the state layout and its index functions | `Pyrolysis.States` |
| `IntegratorPolicy`, `consistent_state!`, `default_linear_solver`, `DomainCheck`, `CORRECTION_BAND` | `Pyrolysis.Integration` |
| everything every submodule exports, at once | `using Pyrolysis.Internal` |
