# 11. Solver and Jacobian Configuration; Extensions

This chapter is the reference for *how* Pyrolysis.jl solves a problem, as
opposed to *what* problem it solves (Chapters 3–7) or *how to read the
result* (Chapter 9). It covers the Jacobian (colored sparse forward-mode
automatic differentiation, with nothing to configure), the integrator
policies and their restart and flag rules, the linear solve of the
integrator's Newton matrix (`StructuredKLU`), the plotting extension,
checking the Jacobian against its dense reference, driving the integration
yourself through `setup` and `integrate`, and what `Pyrolysis.Internal`
exposes (the residual, the Jacobian cache, the state layout). The
mathematics behind the system the integrator solves, its Jacobian and the
Newton matrix is derived in Technical Reference §15; this chapter is about
the knobs.

Three pieces of the solve are separate, and keeping them apart is the key to
this chapter:

1. **The Jacobian** `J = ∂f/∂u` of the residual. `setup` builds it once per
   problem from the mesh connectivity; there is one Jacobian, no keyword and
   no strategy to choose.
2. **The integrator policy** (`integrator_policy = ...`): the time-stepping
   method together with its rule for the step after an event and its rule
   for the derivative-discontinuity flag after a read-only observer.
3. **The linear solver**, the policy's argument: how the integrator's
   Newton matrix `W = J − M/(γΔt)` is factored, `StructuredKLU()` by default.

The defaults work for every configuration the package supports, and you can
ignore this chapter until a solve is too slow, fails, or needs to be driven
from your own loop.

---

## 11.1 What the defaults do

`solve(problem)` hands the integrator a mass-matrix system

```
M du/dt = f(u, t)
```

with `M` diagonal: one on the differential rows (the component masses, the
energy state, the node positions, the conversion-history pair), zero on the
algebraic rows (the node velocities of a moving mesh, the radiative face fluxes
under `RADIATIVE_TRANSFER`, the cross-section area and its lateral rate). On a
fixed mesh without radiative transfer every row is differential and `M = I`.
With it go (see `src/Integration/solve.jl`):

- the **colored Jacobian** and its sparsity prototype (§11.2);
- the **policy** `default_policy(StructuredKLU())`, which is
  `rodas5p_policy(StructuredKLU())`: `Rodas5P`, a Rosenbrock method that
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
sol = solve(problem; integrator_policy = default_policy(StructuredKLU()))  # the same, written out
```

> Defaults at a glance: `integrator_policy = default_policy()`, which is
> `rodas5p_policy(StructuredKLU())`, `abstol = 1e-8`, `reltol = 1e-6`,
> `dtmin = 1e-12`, `dtmax = Inf`, `maxiters = 1_000_000`. The Jacobian is always
> the colored one.

The integrator never sees the problem's own types: the residual and the
Jacobian reach it behind problem-independent function wrappers (`ErasedRHS`,
`ErasedJacobian`), and so do the callbacks. The integrator therefore compiles
once per solver configuration (fixed or moving mesh, a mass matrix or not,
deactivation or not), and a second problem of the same configuration reuses
it; the package's precompile workloads cover the common configurations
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
or none. Elsewhere on such meshes they reach two. A node's velocity row reaches
its cell's other node, the cell's masses and energy (through the strain
rate) and, under the correction, what the corrections of the cell's nodes
read; a radiation row reaches its own family at its face and at the next face
upstream along its direction, a hemispherical row also the other hemispherical
flux at its face, the upward row at the back face every beam arriving there, and
every radiation row the cells on either side of its face. Every row holds its
diagonal. The mass row and column of a component a cell does not hold (regions
that hold different components, §7.1.4) keep their diagonal only, which also
lowers the color count. The pattern
is fixed for the solve: deactivation masks rows without changing it
(Chapter 10).

### 11.2.2 The coloring and the evaluation

The columns are colored greedily, keeping the best of four vertex orders,
and the colors are evaluated in batches of at most 24 per dual-number
residual (`MAX_CHUNK`), so a Jacobian costs a few residual evaluations
whatever the mesh size. The preparation runs once, in `setup`; each
evaluation then reuses it at any state and time. For scale: the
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
the colored pass gets exactly.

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

`ls` is the linear solver (§11.4), `default_linear_solver()` when omitted. All three
run with the colored Jacobian and `AutoFiniteDiff()` for the time derivative; the test
suite runs each on a
moving mesh in both energy forms and through deactivation events.

```julia
sol = solve(problem; integrator_policy = fbdf_policy(StructuredKLU()))
sol = solve(problem; integrator_policy = kencarp4_policy(StructuredKLU()))
sol = solve(problem; integrator_policy = rodas5p_policy(StructuredKLU(); restart = :forced_dt))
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
the step's ends. The algebraic rows (the node velocities, the radiative face fluxes,
the cross section under lateral shrinkage) are interpolated linearly between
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

---

## 11.4 The linear solver

The integrator solves its Newton (Rosenbrock stage) systems with
`W = J − M/(γΔt)`; the policy's linear solver names the factorization.

### 11.4.1 `StructuredKLU`, the default

`StructuredKLU(inner = KLUFactorization())` is KLU on the entries of `W` that
have been nonzero at some step of the solve. The Jacobian's prototype holds
every entry the connectivity allows, most of which are zero at any one step,
and KLU factors a stored zero like any other entry. With a mass matrix that
is not a multiple of the identity, OrdinaryDiffEq forms `W` by a sparse
broadcast that stores only the entries that compute to nonzero, so `W`'s own
structure changes whenever an entry passes through zero, and a plain KLU on
that structure would analyse afresh at every such step. `StructuredKLU` keeps
the union of the prototype's entries that have been nonzero in the solve,
with the diagonal, copies each fresh `W` into a matrix of that structure and
refactors it numerically; a nonzero outside the union grows it and triggers
one fresh analysis. The union only grows, so the analyses stop once every
entry the solve reaches has appeared.

### 11.4.2 Other factorizations

Any LinearSolve factorization of a `SparseMatrixCSC` is passed as the policy's
argument; no extension is involved. `UMFPACKFactorization()` and plain
`KLUFactorization()` are the ones the test suite runs (repeated solves under
each are bit-identical, and a deactivating solve under UMFPACK deactivates
the same cells at the same times to `1e-6`):

```julia
using LinearSolve: UMFPACKFactorization, KLUFactorization

sol = solve(problem; integrator_policy = default_policy(UMFPACKFactorization()))
```

### 11.4.3 Linear solve and deactivation

Deactivation keeps the state size and the pattern, and a dead row is an
identity row (Chapter 10), so nothing about the linear solve changes through
burnout: the `StructuredKLU` union keeps its entries, and the factorization
its structure.

---

## 11.5 Tolerances, step limits and the domain test

The tolerances and step limits are independent of the policy and the linear
solver:

| Keyword | Default | Meaning |
|---|---|---|
| `abstol` | `1e-8` | The temperature rows' absolute tolerance [K]; the other rows take theirs from it, `reltol` and `threshold`. |
| `reltol` | `1e-6` | Relative tolerance, every row. |
| `threshold` | `1e-2`; with `deactivation` at an order other than one `conversion_threshold/10` | The deactivation threshold, which also scales the mass tolerances. |
| `maxiters` | `1_000_000` | Maximum integration steps. |
| `dt` | `problem.dt_initial` | The first step [s]; the fixed step with `adaptive = false`. Also scales the velocity and multiplier tolerances. |
| `adaptive` | `true` | Adaptive stepping. |
| `dtmin` | `1e-12` | Minimum step [s]. |
| `dtmax` | `Inf` | Maximum step [s]. |

The absolute tolerances are per row: a mass row `reltol · threshold` times
the cell's initial condensed mass; a temperature row `abstol`; an enthalpy
row (`energy_state = :enthalpy`) `threshold` times the cell's initial
condensed mass, a reference heat capacity and `abstol`, so a cell at the
threshold resolves its temperature as the temperature form does; a
radiation row `reltol` times the largest radiation arriving from outside or
`σT⁴` of the hottest initial cell, whichever is larger; a node
position coordinate `reltol · threshold` times the smallest initial extent
along its axis of the cells around it, and its velocity that over `dt`; the
multiplier of a cell under the potential closure `reltol · threshold` times the
square of the cell's smallest initial extent, over `dt`. `setup` builds the
vector (`cp.abstol`); Chapter 8 discusses the choice (§8.3).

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
form and to round-off in the enthalpy form (Technical Reference §16).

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
meridian section), and `cross_section`, its measure (the depth [m] of a planar mesh
of quadrilaterals, the wedge angle [rad] of a meridian section, 1 for hexahedra).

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
residual you have extended or a state you suspect.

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
                      integrator_policy = fbdf_policy(StructuredKLU()))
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
a fixed mesh without events, or experiments on the residual. The energy row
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
| The layout (States) | `StateLayout`, `state_length`, `mass_index`, `energy_index`, `history_index`, `position_index`, `velocity_index`, `radiation_index`, `radiation_rows`, `has_radiation`, `area_index`, `lateral_rate_index`, `cell_rows`, `node_rows`, `is_differential`, `mass_matrix`, `DerivedState`, `derive!` |
| The integration (Integration) | `consistent_state!`, `inadmissible`, `DomainCheck`, `IntegratorPolicy`, `DT_AFTER_EVENT`, `FAILURE_MEMORY_GROWTH`, `FAILURE_MEMORY_STEPS`, `default_linear_solver`, `CORRECTION_BAND` |
| Deactivation | `CellDeactivation`, `DeactivationEvent`, `deactivate!`, `threshold_margin`, `top_live_cell`, `replay_events!` |
| The mesh motion (Closures) | `BalanceRowClosure`, `LayerCorrection`, `residues`, `vanishes`, `EQUIDISTRIBUTION_TIME`, `ACTIVATION_TIME_FACTOR` |
| Meshes | `live_face`, `n_cells`, `n_nodes`, `n_faces`, `boundary_tags`, `boundary_faces`, `geometry!` |

Symbols reached through `Internal` are not part of the stable public API and
may move or change between minor releases; prefer the top-level exports in
production code. The meshes of two and three dimensions (`box_mesh`,
`cell_mesh`, and the polar `annulus_mesh` and `sector_mesh`) and their closure
(`PotentialClosure`) run through `solve` (§6.8): conduction, reactions and phase
changes on a fixed or a moving mesh, and gas transport on a fixed one;
`Pyrolysis.Meshes.axis_faces(topology)` lists the axis faces of a meridian
section; gas transport on a moving mesh, radiative transfer, the variable cross
section, the equidistribution correction and deactivation are refused there,
and element death (`Pyrolysis.Deactivation.element_death!`) is a building block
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

# (a) The default: Rodas5P, the colored Jacobian, StructuredKLU.
sol = solve(problem)

# (b) Another integrator policy.
sol = solve(problem; integrator_policy = fbdf_policy(StructuredKLU()))
sol = solve(problem; integrator_policy = kencarp4_policy(StructuredKLU()))

# (c) Rodas5P with a forced restart step after each event.
sol = solve(problem; integrator_policy = rodas5p_policy(StructuredKLU(); restart = :forced_dt))

# (d) Another LinearSolve factorization: the argument of a policy.
sol = solve(problem; integrator_policy = default_policy(UMFPACKFactorization()))
sol = solve(problem; integrator_policy = fbdf_policy(UMFPACKFactorization()))

# (e) Burnout on a moving mesh (Chapter 10); nothing about the solver changes.
sol = solve(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER)

# (f) Set up once, integrate twice.
cp = setup(problem; use_ale = true, deactivation = true, radiation_model = RADIATIVE_TRANSFER)
sol1 = integrate(cp)
sol2 = integrate(cp; integrator_policy = fbdf_policy(StructuredKLU()))
```

---

## 11.11 Cross-references

- The mass-matrix system, the policies and their rules, the domain test,
  `StructuredKLU`, the colored Jacobian and its pattern, and the dense
  reference: **Technical Reference §15**.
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
