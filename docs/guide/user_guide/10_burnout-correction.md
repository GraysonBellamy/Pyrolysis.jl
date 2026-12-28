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

![Surface-connected burnout transfers inventory to an inward receiver while retaining inactive state slots; insets show fixed-mesh gas venting and interior-void termination.](../../assets/figures/05_deactivation.svg)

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

![Uneven cells relax within a reacting layer above an inert substrate; the implementation activation curve rises as remaining thickness falls from 0.3 to 0.1.](../../assets/figures/04_equidistribution.svg)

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
the default Rodas5P policy proposes the integrator's initial step at the state
the event left (1e-6 s on a moving mesh or under `RADIATIVE_TRANSFER`, an
estimate elsewhere; §11.3.1), the FBDF policy a forced step of 1e-6 s, the
KenCarp4 policy the integrator's own proposal (Chapter 11).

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
| `:DtLessThanMin` | `:negative_gas_pressure`, `:negative_surface_pressure` | `false` | The domain test kept rejecting steps that take a pore gas further below zero than its pressure tolerance (§8.3), or a negative reconstructed boundary pressure. |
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
