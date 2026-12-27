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

![Two matching slabs: surface absorption deposits the absorbed flux at the face; radiative transfer carries downward and upward fluxes at every face, a dashed beam into the depth, and a mirror at the back; a chart of the two fluxes against depth.](../../assets/figures/07_radiation.svg)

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

![Initial, axially shrunken, laterally shrunken and swollen one-dimensional samples, showing volume as area times thickness and two MLR normalizations.](../../assets/figures/11_shrinkage.svg)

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
