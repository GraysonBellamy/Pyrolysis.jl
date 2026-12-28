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

`solution.statistics` is a `SolverStatistics` with the fields `accepted`, `rejected` and
`nonlinear_failures` (steps, each step attempted counted in one of the three: a step of
`nonlinear_failures` was refused because its Newton iteration failed, one of `rejected`
by the error test, by the domain test, or under `Rodas5P` because a linear solve
failed), `rhs_evaluations` (the residuals that ran for the integrator, its time
derivative and the domain test), `jacobians`, `linear_solves`, `domain_rejections`
(proposals the domain test rejected), `transport_rejections`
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
on 40 × 20 cells that largest is 31.2°, at 423 s, on 100 × 50 cells 30.6°, at 428 s, and on
200 × 100 cells 30.8°, at 430 s. The largest dropped conductance over the accepted steps is
0.037, 0.060, 0.059 and 0.060 on the four meshes, and the largest alternation of the rows
0.040, 0.040, 0.030 and 0.014. Ask for output times close together, or for
`saveat = Float64[]`, which records the series at every accepted step, with `snapshots`
naming the few times whose states are to be kept (§8.12).

---

## 9.8 The conservation recorder and audit

![Mass and sensible-enthalpy inventories with internal transfers, boundary outflow, event losses and energy sources including sensible-enthalpy formation.](../../assets/figures/14_conservation.svg)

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
