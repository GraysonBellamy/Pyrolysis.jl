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

- `:heuristic`, the default policy's, proposes the integrator's own initial step
  at the state the event left. Where the state has algebraic rows (on a moving
  mesh, under `RADIATIVE_TRANSFER`) that is the step `:forced_dt` proposes,
  1e-6 s (`dtmin` where that is larger), and no right-hand side is evaluated for
  it. On a fixed mesh without radiative transfer it is an estimate from two
  right-hand sides: the one at that state, which the event has evaluated, and
  one more. The estimate is longer than the step the error test accepts after an
  event: 4 to 6 rejected steps followed each event of two burnout decks of 30
  cells (measured).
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
finite with the code `Infeasible`. On that code the integrator refuses the step and
takes it again, shorter; a fixed step is not taken again, and the solve ends (§8.3).
Under `Rodas5P` the refused step is one of `sol.statistics.rejected`, under `KenCarp4` and
`FBDF`, whose Newton iteration fails with the solve, one of `nonlinear_failures`.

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
right-hand side at 20 × 10 and 1.0e-9 at 40 × 20. At 100 × 50 and at 200 × 100 cells a
solve takes 5.04 and 4.97 products on average and 6 at most, none of the 1,734 and 2,007
matrices is factored whole, and the largest residual is 1.0e-9 at both, the tolerance the
iteration stops at; as a plain ratio of Euclidean norms it is 3.5e-9 and 4.4e-9. On nine
small decks that move over
20 s (slabs of 4 × 8 to 40 × 20 cells, meridian sections, a sector, a box of hexahedra)
a solve takes 3.00 to 3.17 products on average and 4 at most, and no matrix is factored
whole. With `StructuredUMFPACK()` named, the section at 20 × 10 takes 1,240 accepted and
66 rejected steps over the 600 s against the split's 1,237 and 71, and every field of its
end state is within 5.8e-7 of the split's, over the field's largest value. The entries
of the factors on the same section:

| The factors at | 20 × 10, `StructuredUMFPACK` | 20 × 10, `SplitUMFPACK`: physics and mesh | 100 × 50, `SplitUMFPACK`: physics and mesh | 200 × 100, `SplitUMFPACK`: physics and mesh |
|---|---|---|---|---|
| 1 s | 386,000 | 155,000 and 24,500 | 11.4 million and 2.0 million | 62.0 million and 10.4 million |
| 60 s | 559,000 | 284,000 and 24,600 | 20.9 million and 2.1 million | 107.8 million and 12.5 million |
| 600 s | 576,000 | 321,000 and 25,200 | 27.0 million and 1.7 million | 140.0 million and 9.4 million |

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
than its mass tolerances allow or the step takes a pore gas further below zero
than its pressure tolerance (§8.3), or when an algebraic row's residual exceeds
`reltol` times its own equation's scale plus its unknown's absolute
tolerance. After more than 50 consecutive constraint rejections
(`MAX_CONSTRAINT_REJECTIONS`) the solve ends with `:Failure` and a warning. The largest
scaled constraint residual of the accepted states is reported as
`sol.statistics.largest_constraint_residual` (one or below passes). A
fixed-step solve (`adaptive = false`) runs no domain test; its first accepted
state that is inadmissible ends it with `:Failure`, and a step whose linear solve
fails ends it with `:ConvergenceFailure` at the state before that step.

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
