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
`:Failure` at the first accepted state that leaves the physical domain. A fixed
step whose linear solve fails, as where a boundary's surface solve fails in one of
its stages (§15.10), is neither accepted nor retried: the solve ends with return
code `:ConvergenceFailure` at the state before it.

### The domain test

Besides its error test, the integrator applies a **domain test**
(`DomainCheck`) to every proposal its error test accepts. A proposal is
rejected, and the step cut by the controller's smallest factor, when

- it is inadmissible: a live component mass more negative than its absolute
  tolerance (a gas in the pores has a rule of its own below), a live cell at or
  below absolute zero, or on a moving mesh a live
  cell that is not valid (the Jacobian determinant of its map not positive at a
  corner; on a line, crossed nodes), on a moving meridian section a node whose
  radius lies below minus its position tolerance, or a non-positive
  cross-section area;
- under gas transport a live cell's porosity leaves `[0, 1]` by more
  than the skeletal volume of its mass tolerances (outcome `:pore_closure`), a
  pore gas is more negative than its pressure tolerance and its deficit over the
  mesh has grown (`:negative_gas_pressure`, below), or a reconstructed boundary
  pressure is negative (`:negative_surface_pressure`);
- an algebraic row (a node velocity, a cell's multiplier, a radiative face flux,
  the cross-section area or its lateral rate) misses its own equation by more than
  `reltol` times the equation's scale plus the unknown's absolute tolerance.

A gas mass slightly below zero is a step's error within its tolerance, and beside a
vacuum nothing refills the cell. Its pressure falls further below zero as the cell
heats or its pores close, and gas crosses to the cells where the pressure is lowest.
None of that adds to the gas's **deficit**, its negative masses summed over the mesh,
nor does an open face, a mesh that moves relative to the solid, a reaction or a
merge. So a cell past its tolerance is refused only where the step has also raised
the deficit by more than a hundredth of itself (or `reltol`, where that is larger), or
past the sum of the gas's absolute tolerances. A phase change whose liquid lies below
zero, a prescribed outflow
(`MassFluxBC`) and a mass sink can raise it with no error of the step: where they take
gas a cell does not hold, the steps shrink and the solve ends with
`:negative_gas_pressure`, or at `maxiters`. A gas below zero is reported at zero
pressure.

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
| `:ConvergenceFailure` | The linear solve or the Newton iteration of a fixed step (`adaptive = false`) failed; the step is not retried, and the solve ends at the state before it | Read the warning that names the transport failure, if there is one (§15.10); take adaptive steps, or a shorter `dt` |
| `:MaxIters` | Hit `maxiters` before the end | Raise `maxiters` or loosen the tolerances |
| `:DtLessThanMin` | The step fell below `dtmin` (with outcome `:invalid_cell` on a moving mesh of two or three dimensions whose last proposals folded a cell or, on a meridian section, took a node to negative radius, §8.3); a boundary's surface solve that fails in every proposal ends a solve so too (§5.5) | Read the warning that names the cell, the node or the transport failure; check the problem before lowering `dtmin` |

`succeeded(solution)` is `true` for `:Success` and for `:Terminated` with the
outcome `:burned_out` or `:min_thickness`; it is `false` for `:interior`, for the
other outcomes of `:Terminated`, for `:Failure`, and for a termination by your own
callback. `completed(solution)` is the strict test, `:Success` only. A failed solve ends on the last state it
accepted, which is saved.

`solution.statistics` holds the solve's counters. Every step attempted is counted once:
as `accepted`, as one of the `nonlinear_failures` (refused because its Newton iteration
failed, under `kencarp4_policy` or `fbdf_policy`), or as `rejected` (refused by the error
test, by the domain test, or under `Rodas5P` because a linear solve failed). Beside them
stand `rhs_evaluations`, `jacobians`, `linear_solves`, `domain_rejections`,
`transport_rejections` (the evaluations of the residual and of its Jacobian in which a
face's transport solve failed, each of which refused its step unless a Newton
iteration started again past it, §5.5), `largest_constraint_residual`,
`invocations` (the deactivation callback's invocations that deactivated cells),
and two counts of the split linear solve (`SplitUMFPACK`, §11.4), zero under any
other: `linear_products`, its products with the integrator's matrix `W`, and
`whole_factorizations`, the matrices it factored whole.
`solution.solve_time` is the wall time in seconds. For `:Failure`,
`:ConvergenceFailure`, `:MaxIters` or `:DtLessThanMin`, see the troubleshooting
guidance in Chapter 15.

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
