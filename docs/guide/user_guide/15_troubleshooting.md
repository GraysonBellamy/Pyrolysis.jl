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
| `:ConvergenceFailure` | a fixed step's linear solve or Newton iteration failed, and the solve ended at the state before the step | a boundary's surface solve that fails in a stage or in the Jacobian of a step under `adaptive = false` (`statistics.transport_rejections`) | §15.3.4, §15.10 |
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
| `accepted`, `rejected` | accepted steps, and steps refused by the error test, by the domain test, or under `Rodas5P` because a linear solve failed; with `nonlinear_failures` they are the steps attempted, each counted once | a stiff transient, proposals the domain test rejects, or a transport solve that fails (§15.10) |
| `rhs_evaluations`, `jacobians`, `linear_solves` | residual evaluations, colored Jacobian evaluations, linear solves | the cost of the solve |
| `nonlinear_failures` | steps refused because their Newton iteration failed, none of them in `rejected`; always zero under the default Rosenbrock policy, which has no nonlinear iteration | a front the Newton of `fbdf_policy` or `kencarp4_policy` cannot converge on (§15.5) |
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
  its mass tolerances, or a gas mass lies below zero by more than its pressure
  tolerance and the gas's deficit over the mesh has grown (§8.3);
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
both tests accept, or when the linear solve of every attempt fails (§15.10). Read
`sol.outcome` first: a gas-transport domain outcome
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
is inadmissible". A step whose linear solve fails, or whose Newton iteration does
under `kencarp4_policy` or `fbdf_policy`, is not accepted: there is no shorter step to
retry, and the solve ends with `:ConvergenceFailure` at the state before it.
`largest_constraint_residual` is zero for a fixed-step solve.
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
it fails the linear solve that reads it, and the integrator refuses the step and
retries it smaller; `sol.statistics.transport_rejections` counts these evaluations. The
refused steps are among `sol.statistics.rejected`, under `kencarp4_policy` and
`fbdf_policy` among `sol.statistics.nonlinear_failures`. The default integrator evaluates
a Jacobian that failed again at the retry, so a failure met once is passed;
under `kencarp4_policy` and `fbdf_policy`, which keep the Jacobian of the state a step
starts from, one that fails there fails every retry. A solve whose every attempt fails
ends `:DtLessThanMin`; a fixed step (`adaptive = false`) is not retried, and the solve
ends `:ConvergenceFailure` at the state before it. A solve that stops after a failure
warns with the reason of the failure raised last. Under `UMFPACKFactorization()`, which
reports no such failure, the step's later stages are evaluated at the state a first
failure left not finite, and the reason can be such a later stage's
(`nonfinite_local_residual`, or `coefficient_overflow` under the dusty-gas law) and not
the first. Check coefficient support, complete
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
the first solve of the moving one. From a fresh process the moving section's `setup` takes
28.3 s at 100 × 50 cells and 33.0 s at 200 × 100, the residual's compilation in it, and its
first `jacobian!` 37.3 s and 40.7 s, where a later one takes 1.1 s and 4.5 s (§15.13.4).
Later solves of the same types in the same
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
| `setup`, the first of a process; again | 28.3 s; 1.33 s | 33.0 s; 5.74 s |
| the first `residual!` after it; the first `jacobian!` (its compilation included) | 0.010 s; 37.3 s | 0.036 s; 40.7 s |
| a `residual!`; a `jacobian!` | 0.010 to 0.011 s; 1.13 to 1.16 s | 0.035 to 0.039 s; 4.49 to 4.67 s |
| accepted and rejected steps over the 600 s | 1,704 and 30 | 1,960 and 47 |
| the union at 600 s; its growths | 4.31 million entries; 254 | 17.4 million entries; 279 |
| the factors at 600 s: physics and mesh | 27.0 million and 1.7 million entries | 140.0 million and 9.4 million entries |
| the 600 s in a fresh process, `setup` and compilation included | 6,653 s (1.85 h) | 50,888 s (14.14 h) |
| the resident peak at the solve's end | 5.3 GB, with 601 output times | 13.6 GB, with 61 output times |

The figures were measured as those of §15.13.3 were: alone on one performance core of the
same laptop, on AC power under its `performance` profile, with one Julia thread and one BLAS
thread. `setup` evaluates the residual, so the first `residual!` after it is compiled
already; the first `jacobian!` compiles at its own dual width (§15.13.2). A `residual!` and a
`jacobian!` allocate nothing. The 600 s at 100 × 50 ran with the system's transparent huge
pages, those at 200 × 100 and the other rows on 4 kB pages alone: between 1 s and 10 s of
exposure the section at 100 × 50 takes 406 s with huge pages and 422 s without.

Beside the fixed section's 15 unknowns a cell the state holds one multiplier a cell and two
positions a node. A cell's rows read up to thirteen cells, those within two faces of it, and
the heights of the twenty-four nodes about them, where the fixed section's read five cells:
the prototype holds about 2.9 times the fixed section's entries. A `jacobian!` runs the
residual ten times in dual numbers of 22 partials, where the fixed section's runs it four
times with 19.

**Steps.** The motion adds few. Over 600 s the moving section takes 1,237 accepted and
71 rejected steps at 20 × 10 cells and 1,396 and 52 at 40 × 20, where the fixed one takes
1,222 and 72, and 1,377 and 50: 1.01 times the attempts at both sizes. At 100 × 50 the
600 s take 1,704 accepted and 30 rejected steps and at 200 × 100 1,960 and 47, which is 1.03
and 1.07 times the fixed section's attempts (§15.13.3). After the first minute an attempt
takes 3.96 s on average at 100 × 50 and 27.7 s at 200 × 100. Of it 1.58 s and 17.4 s go to
the first solve on the attempt's new `W`, which factors its two blocks and analyses them
again where the union has grown, 0.91 s and 4.6 s to the seven further solves on it, and
1.15 s and 4.67 s to the `jacobian!` of an accepted step. An attempt costs more as the
factors grow: 3.43 s between 30 and 60 s and 3.91 s between 300 and 600 s at 100 × 50,
and 19.0 s and 30.2 s at 200 × 100.

**Memory.** The Jacobian and `W` take 16 bytes an entry of the prototype each: 0.26 GB each
at 100 × 50 and 1.06 GB each at 200 × 100. The default solve's union filter reads the
structure of `W` itself and keeps no copy of it, so that beside the union and the factors it
holds a bit an entry and at most three numbers an unknown: 0.13 MB at 20 × 10, where a copy would add
9.5 MB. A `SplitUMFPACK()` named by the caller keeps the copy, 16 bytes an entry more, and
takes the same steps to the same values. The Jacobian cache's own arrays take 64 kB a cell
and the residual workspace with its dual buffers 57 kB a cell, counted at 20 × 10: 0.33 GB
and 0.28 GB at 100 × 50, 1.33 GB and 1.11 GB at 200 × 100. The factors grow with the union,
at 10 to 11 bytes an entry. At 200 × 100 the physics' block holds 62.0 million entries at
1 s, 107.8 million at 60 s and 140.0 million at 600 s, and the mesh's block 9.4 to 12.5
million; at 100 × 50 the two hold 27.0 million and 1.7 million at 600 s (§11.4.3). The
process's resident peak over the 600 s is 5.3 GB at 100 × 50, with an output saved every
second, and 13.6 GB at 200 × 100, with one saved every 10 s, of which the first second
already reaches 12.0 GB.

**Saved output times.** Each output time keeps the whole state, 8 bytes an unknown, and one
entry of every series: 0.73 MB at 100 × 50 and 2.89 MB at 200 × 100. The section's own
`output_times`, one a second, keep 601 of them over 600 s, 1.74 GB at 200 × 100;
`output_times = collect(0.0:10.0:600.0)` keeps 61, 0.18 GB, and takes the same steps.
`snapshots` keeps the fields at fewer times than the series, and `snapshot_file` keeps them
out of memory (§8.12).

`scripts/timing/douglas_fir_section_run.jl` makes such a run from the command line
(`NX NY T_END PRESSURE_TOLERANCE --moving`, with `--output-every S` for the spacing of its
output times) and prints its counts, the factors' entries and the resident peak as it goes,
the largest tilt, dropped conductance and alternation of its rows, and the largest residual
of its linear solves; with `--unit-costs` it adds the bytes each part of the solve holds and
the time of each part of a step. The 600 s of the table are its runs, and their times hold
its record of every linear solve, 335 s at 100 × 50 and 1,642 s at 200 × 100, which `solve`
alone does not spend.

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
