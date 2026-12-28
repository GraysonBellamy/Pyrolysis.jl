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
`nonlinear_failures` and `rejected` (steps, each step attempted counted in one of the three:
refused because its Newton iteration failed, a failed linear solve within it included, it is
one of `nonlinear_failures`; refused by the error test, by the domain test, or under a method
without a Newton iteration because a linear solve failed, one of `rejected`),
`rhs_evaluations`, `jacobians`, `linear_solves`, `domain_rejections` (proposals the domain
test rejected), `transport_rejections` (evaluations of the residual and of its Jacobian in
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
| `adaptive` | `Bool` | `true` | Adaptive step control; `false` takes fixed steps of `dt` without the domain test and ends with `:Failure` at the first inadmissible accepted state, or with `:ConvergenceFailure` at the state before the first step whose linear solve or Newton iteration fails |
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
| `:ConvergenceFailure` | `:none` | under `adaptive = false`, the linear solve or the Newton iteration of a step failed, as where a boundary's surface solve fails in one of its stages; the solve ends at the state before the step, and `solve` warns with the reason of a transport failure (§15.10) |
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
integrator's initial step at the state the event left, 1e-6 s where the state has
algebraic rows and an estimate elsewhere, §11.3.1), and the **observer-flag**
rule, what a read-only observer does with the integrator's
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
that is not finite, and the integrator refuses the step (§11.4.2). `UMFPACKFactorization()`
reports a singular `W` alone, and a solve that stops on one ends `:Singular`; a stage whose
right-hand side is not finite it solves into a state that is not, which the error test
rejects and a fixed step accepts, ending the solve `:Failure`.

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
