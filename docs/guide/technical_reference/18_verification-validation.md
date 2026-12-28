# 18. Verification and Validation

This chapter sets out the verification and validation (V&V) methodology for
Pyrolysis.jl. Following Roache's standard distinction, *verification* asks
whether the discrete equations are solved correctly (a mathematics question,
internal to the code) and *validation* asks whether the right equations are
solved (a physics question, answered against experiment and trusted reference
codes). We catalogue the exact-solution and manufactured-solution checks of the
verification suite, the Jacobian-against-reference tests, the conservation
ledgers, the spatial, temporal and tolerance convergence studies, the
experimental and code-to-code validation cases, the regime-validity checks that
tell the user when a modelling approximation is being stressed, and the known
discrepancies that still require attention. Every tolerance, sign convention and
discrete formula stated here has been traced to the implementing source or test;
where a formula appears it is the one the code evaluates.

All symbols conform to the nomenclature of §2; the binding conventions are reused
throughout: (i) a face flux is the transport per unit area along the face normal,
which points from the owner cell to the neighbour ($+z$ on interior faces and on
the last face, out of the domain on the first); (ii) the discrete divergence
$(1/V_i)\sum_fs_{i,f}A_fF_f$ is positive for net outflow; (iii) heat of reaction
$h>0$ is endothermic, with the volumetric source $Q_\mathrm{rxn}=-\sum_rh_rr_r$.

---

## 18.1 The V&V philosophy

### 18.1.1 Verification versus validation

A pyrolysis solver is a chain of approximations: a continuum PDE system (§3) is
closed by constitutive laws (§4–§10), projected onto a finite-volume mesh (§13),
advanced by a stiff integrator with a colored sparse Jacobian (§15), and read out
through post-processing (§16). Errors can enter at every link, and they have
qualitatively different remedies. We therefore separate the two questions
explicitly.

- **Verification** — *Are we solving the equations right?* This is purely
  internal. It compares the code's discrete output against (a) closed-form
  solutions of the *same* continuous equations, or manufactured ones, (b) the
  dense forward-mode reference of its own Jacobian, and (c) the conservation laws
  the discretization is designed to satisfy. A verification failure is a *bug* (a
  wrong sign, a missing factor, a flux scattered with one sign, a Jacobian entry
  outside the pattern), not a modelling deficiency. Verification can, in
  principle, be made exact: the component masses are states, so a conservative
  scheme conserves mass to the integrator's tolerance; the colored Jacobian equals
  the dense reference per entry to round-off; and cell volumes recomputed from the
  node positions satisfy the geometric conservation law as an identity.

- **Validation** — *Are we solving the right equations?* This is external. It
  compares the code's predictions against measured cone-calorimeter mass-loss and
  surface-temperature histories, against thermogravimetric (TGA) curves, and
  against the output of established codes (ThermaKin2Ds, Gpyro V2, the FDS solid
  phase). A validation discrepancy can be a modelling choice (one-temperature gas,
  gray-body radiation, single-reactant kinetics), a parameter-calibration issue,
  or genuinely missing physics. Validation is never exact: it is bounded by
  measurement uncertainty and by the irreducible approximations of a 1D
  condensed-phase model.

The two are kept methodologically distinct because conflating them is the most
common way to draw a wrong conclusion. A model that agrees beautifully with a TGA
curve after the activation energy has been tuned to it has been *calibrated*, not
validated; conversely, a perfectly verified code can still disagree with
experiment because its physics is incomplete. Throughout this chapter we keep the
ledger checks (verification) separate from the experimental comparisons
(validation), and we report the regime checks (§18.7) that quantify how hard a
given run leans on an approximation.

### 18.1.2 The verification hierarchy in Pyrolysis.jl

Pyrolysis.jl layers its verification from cheap, fundamental checks to experimental
validation:

1. **Kernel-level and exact-solution checks** (§18.2): the kernels tested in
   isolation (`test/kernels/`, `test/physics/`), and the cases of the verification
   suite compared against closed-form, manufactured or independently computed
   solutions — conduction
   (on a line; on a planar mesh, on the meridian section of a body of revolution
   and on a polar mesh, isotropic and per material axis under an orientation; per
   material axis on a mesh of hexahedra), kinetics, radiative
   transfer, gas transport (on a line; on a planar mesh and on the meridian section
   of a body of revolution, isotropic and with a permeability per material axis
   under an orientation; on a slab shrunk with its grain along the mesh lines),
   coupled fronts, the geometric conservation law (on a line and on a moving meridian
   section), a planar or meridian section that shrinks as its line does,
   burnout through a deactivation event.
2. **Jacobian verification** (§18.3): the colored Jacobian compared per entry with
   the dense forward-mode reference of the whole residual, in the test suite. There
   is no in-solve Jacobian check; a user's problem is checked with the same
   functions from a script.
3. **Conservation ledgers** (§18.4): the mass and energy ledgers of §16, which any
   solve can carry (`callback = ConservationRecorder()`, then
   `conservation_audit(sol, rec)`), driven by the module tests and by the burnout
   cases' own per-step ledgers.
4. **Convergence studies** (§18.5): spatial, temporal and tolerance refinement,
   confirming that the discretization error shrinks at the designed rate.
5. **Code- and experiment-level validation** (§18.6): cone calorimeter, Douglas fir,
   pressure-treated wood, moisture transport and the MaCFP PMMA property sets, against
   measurements and other codes.

The first three run in the test suite, and the verification suite asserts
convergence orders as well (§18.1.3); the convergence studies of §18.5 and the
validation cases are scripted examples in `examples/`, and the MaCFP PMMA suite is
in `scripts/macfp_pmma/`.

### 18.1.3 The verification suite: test mode and report mode

The exact-solution and manufactured-solution cases form a verification suite that
runs in two modes from a single case definition. The suite has to stay cheap enough
for `Pkg.test()`, while publishable evidence (fine meshes, resolution ladders,
figures) is far too expensive for it and needs plotting dependencies the test
environment should not carry.

- **Test (assert) mode** runs inside `Pkg.test()`. `test/runtests.jl` runs the
  module suites directory by directory, each file in its own module, and then
  `test/verification/runcases.jl`, the suite's entry point. It first runs the
  self-tests of the exact-solution library (`test/verification/exact/selftests.jl`),
  then every case: a discarded warm-up solve, so the wall-time budget measures the
  case and not compilation; the timed solve at the case's CI resolution, asserting
  `sol.retcode == case.expected_retcode` and each quantity of interest (QoI) below
  its pinned tolerance; where the case defines one, a spatial-convergence spot check
  whose every solve must return the case's expected return code, asserting every
  observed order between consecutive resolutions above a minimum and, where the
  case sets one, below a maximum, and their mean above a second minimum; and the
  wall time below five times the case's budget. It plots nothing and writes no files. Four environment variables steer
  it: `PYROLYSIS_VERIFICATION_ONLY` runs the cases it names alone, their identifiers
  separated by commas; `PYROLYSIS_VERIFICATION_PRINT_QOIS=1` prints every observed QoI and
  convergence rate (how tolerances are re-pinned, at about three times the
  observed error); `PYROLYSIS_TEST_FAST=1` skips the convergence spot checks and the
  cases of the full tier alone (V-CPL-08);
  `PYROLYSIS_ENERGY_STATE=enthalpy` runs every solve of the suite in the enthalpy
  form (a run of `runtests.jl` in that form runs only the verification cases, since
  the module suites cover both energy forms themselves). `PYROLYSIS_TEST_GROUP`
  selects a part of the tests (`jacobian`, `multid`, `solves`, `moving`, `kernels`,
  `burnout`, `policies`, `outputs`, `other`, `domains` for the verification cases
  on a line, `domains_multid` for those of two and three dimensions, or `all`). A
  group of the cases reads their tags and names its cases in
  `PYROLYSIS_VERIFICATION_ONLY`; a list already in that variable is left as it is.
- **Continuous integration** (`.github/workflows/tests.yml`) runs a fast matrix on
  every pull request and every push to `main` (the nine module groups and the
  two groups of verification cases side by side, in the temperature form, without
  the spot checks, the case of the full tier alone and the module suites' longest
  solves) and a full matrix weekly (the same eleven parts side by side as
  `Pkg.test()` runs them for a user, with the spot checks, and the two groups of
  verification cases in the enthalpy form with their spot checks). On every run
  two jobs on Julia 1.10, the oldest version the package's compat admits, run
  `test/integration/test_policies.jl` and two solves of the Douglas fir section
  of two dimensions, on a fixed mesh and on a mesh that moves with the solid, each
  job in an environment of its own (`.github/oldest_environment.jl`: the package
  and the solvers the tests load at the test manifest's versions where Julia 1.10
  admits them), since the test environment needs Julia 1.12.
- **Report mode** runs in the isolated environment `scripts/verification/` (its
  own `Project.toml` with CairoMakie, so the test manifest stays free of plotting
  dependencies):

  ```
  julia --project=scripts/verification scripts/verification/run_reports.jl [--cases=… --outdir=… --chapters=… --timings=false]
  ```

  `run_reports.jl` runs each case over its report resolution ladder with its report
  solver settings and writes the artifact set under `<outdir>/assets/<case id>/`:
  overlay figures (solver values as markers over densely sampled exact curves),
  pointwise-error figures that show *where* the discretization struggles, a log–log
  convergence figure with the fitted observed order and an expected-order reference
  slope, and CSVs of every curve, the resolution ladder, the QoIs at the finest
  rung, the ladder QoI errors and the solver configuration (`report_harness.jl`,
  with all plotting in `render.jl`). `chapters.jl` then writes one Markdown chapter
  per case family (problem statement, figures, error and order tables) and an index.
  Use `--timings=false` for accuracy-only runs on a loaded machine: it skips the
  timing warm-up, wall-clock measurements, timing columns and timing comparisons.
  Report mode does not assert the QoIs (a failed solve still aborts the run): coarse
  ladder rungs may exceed the pinned tolerances, and the tables record
  within-tolerance yes/no instead. Nor does it assert the ladder's rates: the pairs of
  rungs a case holds within a band of its expected order, and those it reports, are
  named in its statement and read from the ladder's errors. The default output directory is the committed
  `docs/guide/verification/`; the documentation build publishes it, and the manual
  `verification-report` workflow regenerates it and opens a pull request with the
  diff.

**The shared case definition.** `test/verification/casedefs.jl` declares the types
both modes consume and depends on nothing from `Test`, so the report runner can
include it from its isolated environment. Each file in `test/verification/cases/`
defines a `VerificationCase` with

- identity and provenance: `id`, `title`, physics `tags`, `references`;
- `build(n) -> PyrolysisProblem`, `n` the resolution: the cell count of a line, or
  on a mesh of more dimensions the cell count along one axis (the rectangle of
  V-HC-06 has $2n\times n$ cells, the square of V-MMS-06 and the meridian sections of
  V-HC-08 and V-HC-12 $n\times n$, the annuli of V-HC-09 and of V-HC-11a, b, e and f
  $n$ rings of $6n$ cells, the sectors of V-HC-11c and d $n$ rings of $n$ cells, the
  sections of V-HC-10 $n$ rings by two rows or two rings by $n$ rows, the box of
  V-HC-13 $n\times n\times n$ hexahedra, the rectangles of V-GT-10 $2n\times n$, the
  meridian sections of V-GT-11 and the square of V-GT-12 $n\times n$, the sections of
  V-GT-13 two columns, two rows or two rings of $n$ cells along the line, the slabs of
  V-GT-14 $5n\times n$, the sections of V-CPL-07 four columns, two rings or two rows of
  $n$ cells along the line, the slab of V-CPL-08 four columns of $n$ cells, the meridian
  sections of V-MMS-07 $n\times n$); optional
  `solve_kwargs`; a `solve_fn` when the case solves through its own path (the
  manufactured-solution cases on a line use `solve_mms`, V-MMS-06 passes its source
  to `suite_solve` and sets the problem up again for its discrete steady state,
  V-HC-12 the same without a source, V-HC-13 only sets its problem up for the
  discrete steady state and integrates nothing, V-GT-10, V-GT-11 and V-GT-12 set
  their problem up, with its gas source where it has one, and solve its gas rows for
  their discrete steady state, V-GT-10a and V-GT-11b at 16 cells also integrating
  the problem through `suite_solve` with a recorder, V-GT-14 does so for every flow of a
  member once it has placed the nodes of its mesh, V-HC-07, V-HC-10 and V-GT-13
  solve the box or section and then its line, V-CPL-07 both at two tolerances, V-CPL-08
  two slabs and then their line, V-HC-09f and V-HC-11f the annulus and
  then the cylindrical line, V-MMS-07a to g pass their sources to `suite_solve` and
  V-MMS-07h solves two sections, the burnout cases a solve with their step recorder); and
  `expected_retcode`
  (`:Success` by default, `:Terminated` when the stop is the answer);
- `qois(sol) -> Vector{QoIResult}`: each QoI's value, exact value, error and
  tolerance, with a `comment` recording the tolerance's provenance;
- `ci::CIConfig`: the CI resolution, the wall-time budget, an optional
  `ConvergenceSpec` (resolutions, error functional, expected order, minimum
  observed order, an optional maximum observed order, `max_order`, and minimum
  mean order; or, where the discretization reproduces the reference, `exact`, the bound
  every error is held to, as in V-MMS-07a) and `full_tier_only`, true for a case that
  assert mode leaves out where `PYROLYSIS_TEST_FAST=1` (V-CPL-08);
- `report::NamedTuple`: the report-mode keys — the resolution ladder
  `n_cells_ladder` and `resolution`, what its `n` counts, which names it in the
  tables, the CSVs and the convergence figure (`n_cells` by default),
  `curves(sol) -> Vector{ReportCurve}` (plain data: `CurveSeries`
  samples, each with an optional `exact` callable on the same abscissa from which
  the pointwise error is derived), `error_norms`, `expected_order`, report
  `solve_kwargs`, and optional temporal or parameter sweeps. A case with
  `report = (;)` is skipped in report mode.

Every solve a case makes goes through `suite_solve`, which applies the energy state
of `PYROLYSIS_ENERGY_STATE`, so all of a case's quantities come from one energy form.
The case file's leading comment banner is the problem statement the report chapter
prints, so the published chapter cannot drift from what the test runs. Reference
solutions are computed in the run at high precision (series summed to machine
tolerance, transcendental roots by bisection), never hard-coded; they live in the
shared library `test/verification/exact/` (series, roots, the manufactured-solution
driver), which carries its own self-tests. `casedefs.jl` also holds the six
helpers of the cases on meshes of more dimensions: `field_error(sol, k, exact)`,
the error of snapshot `k`'s cell temperatures at the cells' centroids, its $L^2$
norm weighted by the cell volumes (on a meridian section the volumes of revolution)
and its $L^\infty$ norm, the centroids and the volumes the mesh's own on a fixed mesh and
those of the snapshot's node positions and cross-section measure on a moving one;
`concentration_error(sol, k, j, exact)`, the relative error of the concentration of
component `j` in the same two norms; `node_error(sol, k, exact)`, the largest distance of a
node from its exact position at that time; `discrete_steady_temperatures(cp)`, the
steady state of a set-up problem's discretization by two Newton steps on its
energy rows, with the residual left relative to the largest source term; and
`discrete_steady_temperatures_from_start(cp)`, the same two steps for a problem
without volumetric sources, the residual left relative to the residual at the start;
and `discrete_steady_gas(cp)`, the steady state of the gas on a set-up problem's
discretization by a Newton iteration on its gases' mass rows with the solver's
residual and Jacobian, the solid's masses and the cells' temperatures held at the
start's (in the enthalpy form each cell's enthalpy follows its gas at that
temperature), for an inert body at one temperature between reservoirs at that
temperature. It ends where its update falls below $4\times10^{-16}$ of the largest
gas mass, or stops falling below $10^{-13}$, and returns the cell pressures, the gases' partial pressures, each tag's outward
mass flux of each gas as `get_boundary_exchange` reports it, with the tag's area and
its total mass rate, and the largest gas-row residual left.

**Case catalogue.** Each case family has one file in `test/verification/cases/`;
lettered members (V-HC-02a–d, V-HC-04a–d, V-HC-06a/b, V-HC-08a/b, V-HC-09a–f, V-HC-10a/b, V-HC-11a–e, V-RX-02a–d, V-RX-04a/b, V-RX-05a–c,
V-RX-06a–c, V-GT-03b–d, V-GT-07a/b, V-GT-08a/b, V-GT-10a–d, V-GT-11a–c, V-GT-13a–e, V-GT-14a–f,
V-PC-01a–c, V-PC-02a–c, V-PC-03a/b, V-PC-04a–c, V-PC-05a/b, V-CPL-01b, V-CPL-02b,
V-CPL-07a–e, V-MMS-07a–h) share
the family's file and its report chapter; V-HC-11f has a file of its own (`V-HC-11f.jl`)
and shares the family's chapter; the lettered burnout members (V-BO-09a/b, V-BO-10a–c,
V-BO-12a/b) share their family's file and have no report chapter. Most families compare
against an exact or manufactured solution; the burnout cases V-BO-01, 02, 03 and
05 to 08 check mass budgets, ledgers and a pinned reference run instead.

| Family | Cases | Reference solution | What it verifies |
|---|---|---|---|
| Heat conduction | V-HC-01 – V-HC-13 | Carslaw–Jaeger erfc and eigenfunction series, resistance network, Kirchhoff transform, the product of two slab series (V-HC-06), the line's own solve (V-HC-07, V-HC-10), the product of a slab and a cylinder series (V-HC-08), the harmonic fields of an annulus (V-HC-09a–e), the package's cylindrical line (V-HC-09f, V-HC-11f), the steady fields of ring orthotropy about a pith (V-HC-11a–e), a slab mode times modified Bessel functions in $r$ (V-HC-12), a $\mathbf K$-harmonic cubic (V-HC-13) | the convective surface Newton (V-HC-01; Biot sweep V-HC-02a–d), the constant-flux slab to its back-face plateau (V-HC-03), the harmonic-mean face conductivity at a layer jump on and off a face, including the same interface on a fitted mesh (V-HC-04a–d), $k(T)$ (V-HC-05), a rectangle cooled on two adjacent sides, isotropic and conducting four times as well along $x$ as along $z$ (V-HC-06a/b), a box of columns with adiabatic sides against its line under a nonlinear, radiating condition (V-HC-07), a finite cylinder cooled on its side and its convective or held ends on a meridian section with its axis and a symmetry mid-plane (V-HC-08a/b), steady fields on an annulus of chords, the error an insulated pith hole leaves at two radii and two modes, and the annulus against the cylindrical line under joint refinement (V-HC-09a–f), meridian sections uniform along one axis against the cylindrical and the planar line (V-HC-10a/b), steady ring orthotropy on an annulus and on quarter sectors, the pith at the centre, beside the sector or off the centre in the hole (V-HC-11a–e), a charring material of two per-axis components on a ring-oriented annulus against the cylindrical line along the radial axis (V-HC-11f), a hollow cylinder conducting four times as well along its axis as radially, on a meridian section (V-HC-12), a per-axis material under a frame off every coordinate direction on distorted hexahedra (V-HC-13) |
| Kinetics and surface radiation | V-RX-01 – V-RX-08 | Bateman chain, Khawam–Flanagan isothermal integrals, parallel-reaction splits, implicit radiative-cooling law, insulated-reaction logarithmic temperature history, conversion-basis burnout on fixed and moving meshes (V-RX-06), a series scheme on conversions with an order other than one on the intermediate (V-RX-07), a graded conversion in the closed form cell by cell (V-RX-08) | multi-step coupling, reaction order and the depletion limiter (V-RX-02d keeps it on as a guard), two-product yields and heat superposition, `RadiativeBC` through the surface Newton, reaction heat and sensible-enthalpy formation with unequal species heat capacities |
| Radiative transfer | V-RAD-01 – V-RAD-07 | closed forms of the two-stream rows, exact gray transfer, an independent method-of-lines solution of the same rows | equilibrium in an enclosure at the slab's temperature (V-RAD-01), a diffuse, collimated or cone heater through a slab (V-RAD-02), an isothermal slab's emission (V-RAD-03), a linear emissive power (V-RAD-04), the two-stream closure against exact transfer on burning profiles (V-RAD-05), the radiative energy ledger through burnout (V-RAD-06), in-depth heating with emission and a sub-surface temperature peak (V-RAD-07) |
| Gas transport | V-GT-01 – V-GT-14 | Gaussian plane source, integrated wall/Darcy resistance, binary dusty-gas exchange, coupled thermal-film solution, Robin diffusion, prescribed-inflow Darcy $P^2$ profile, linear trace friction equation, the series of the steady $P^2$ under a uniform source in a rectangle and in a cylinder (V-GT-10a–c, V-GT-11), a quadratic $P^2$ under a full permeability tensor (V-GT-10d), the sharp front of a uniform oblique flow (V-GT-12), the line's own solve (V-GT-13), bilinear finite elements at twice the mesh (V-GT-14) | wall transport and conservation, pressure closure and upwinding, interfaces and flow reversal, binary exchange, nonisothermal transport, transient mass-film uptake, imposed gas inflow and pressure outflow, multicomponent exchange with trace and absent species, steady Darcy flow on a planar mesh and on a meridian section with a permeability given per material axis and taken along each face's normal, equal on every axis or up to a thousand times larger along one (V-GT-10a–c, V-GT-11a–c), the flux a grain tilted to a K-orthogonality defect of 0.75° leaves out (V-GT-10d), the upwind composition's smearing of a front oblique to the mesh (V-GT-12), a box of two columns and meridian sections of two rows or two rings exchanging and moving gas under the lumped law, Darcy flow and the dusty-gas law against their line (V-GT-13a–e), what the two-point flux costs a steady Darcy flow through a slab shrunk with its grain along the rows of its mesh, the rows tilted or in a zigzag, the slab $10^2$ to $10^4$ times as permeable along the grain as across it or ten times less, its ends sealed or open (V-GT-14a–f) |
| Coupled physics | V-CPL-01 – V-CPL-05, V-CPL-07, V-CPL-08 | Neumann two-phase Stefan solution, Landau ablation wave, exact shrink/swell endpoints, Frank-Kamenetskii slab, 0D TGA curve, the line's own solve (V-CPL-07, V-CPL-08) | a latent-heat front (apparent heat capacity, V-CPL-01; gated reaction, V-CPL-01b), surface regression on a moving mesh (V-CPL-02, 02b), volume change and the lateral-shrinkage law, the reaction–conduction bifurcation, the boundary and volume coupling of the kinetics, a charring planar box and meridian sections moved by the column closure against their moving line, without and under a lateral shrinkage law (V-CPL-07a–e), a drying and charring Douglas fir slab of four columns that moves gas and shrinks by 40 % against its line, the wood passing gas alike in every direction and with its grain along the slab (V-CPL-08) |
| Phase change | V-PC-01 – V-PC-05 | quadrature and Runge–Kutta integration of the uniform sealed cell, the total enthalpy of a closed cycle, the Neumann drying front with Kirchhoff's latent heat, Crank's uptake by a plane sheet | relaxation to the isotherm without (V-PC-01) and with its heat (V-PC-02), the energy of a heating and cooling cycle on free and bound water (V-PC-03a, b), a drying front of free water against the exchange rate and from the boiling point (V-PC-04a–c), sorption from a humid reservoir under lumped and dusty-gas transfer (V-PC-05) |
| Manufactured solutions | V-MMS-01 – V-MMS-07 | the manufactured-solution driver of §18.2; a steady planar field (V-MMS-06); fields on a moving meridian section (V-MMS-07) | design order of the coupled residual on a fixed mesh in space and time, free-stream preservation under prescribed motion, order under prescribed and reaction-driven motion, order with radiative transfer on a moving mesh (V-MMS-05), order of a per-axis conductivity under a frame turned in the plane, on a distorted planar mesh at its steady state (V-MMS-06), on a moving meridian section the free stream, the order under a prescribed motion and the order in time (V-MMS-07a–d, g), the order of a reacting solid the column closure moves and a uniform one that stays uniform (V-MMS-07e, f, h) |
| Burnout | V-BO-01 – V-BO-12 | exact exponential thickness (V-BO-04); otherwise exact mass and thickness budgets, conservation ledgers and termination constraints | deactivation through complete burnout on a moving mesh under radiative transfer (V-BO-01) and on a fixed mesh under surface absorption (V-BO-02); the radiation leaving through a transparent substrate (V-BO-03); the interior-void stop (V-BO-05, `expected_retcode = :Terminated`); a graded mesh (V-BO-06), a layer of mixed composition (V-BO-07) and a thin layer on a deep substrate (V-BO-08); burnout through the event path on the exact conversion at orders 0.5 and 1.2 (V-BO-09a, b); heated burnout without a residue at orders 0, 0.5 and 1.2 with its threshold and mesh pairs (V-BO-10a–c); a cell that dies under a live one at order one against the corrected default (V-BO-11) |

**Gpyro guide adaptations.** V-GT-07a/b, V-GT-08a/b and V-RX-05a–c cite
Abdelhafiz et al., [*Gpyro Verification and Validation Manual*, version 1.0
(15 January 2026), Gpyro V2.0](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/documentation/gpyro_verification_manual.pdf).
The case statements document each change from the guide's problem:

- **§4.4, pp. 30–31:** V-GT-07 compares transient binary diffusion through
  a mass-transfer film at two conductances with the Robin erfc solution,
  its surface flux and its integrated uptake. Equal-mass tracers preserve
  constant pressure and temperature; the run ends before the sealed back
  affects the semi-infinite reference. The wall coefficient is chosen to
  reproduce the guide's constant diffusivity.
  Cell-average profile errors use the analytical integral over each Julia
  cell alongside the existing center-value metric. Gpyro retains its nodal
  point reference. Resolution plots use actual mesh spacing and maximum
  errors over all output times; the spatial-order check retains the 400 s
  point profile. Gpyro's refinement changes both space and time resolution.
- **§4.3, p. 29 and Appendix A.2:** V-GT-08 checks the analytical $P^2$
  profile with prescribed gas inflow and a pressure outlet, including the
  mirrored flow direction. A specified constant viscosity replaces the
  guide's Chapman–Enskog correlation.
- **§3.6, p. 23:** V-RX-05 retains the endothermic, exothermic and zero-heat
  gas-producing variants, but uses an insulated cell and $E=0$ to obtain
  independent closed-form species, temperature and sensible-enthalpy
  histories. Unequal heat capacities exercise formation terms in the
  enthalpy formulation. Unlike the guide's source-term comparison, these
  references do not use reaction rates extracted from the numerical solution.

The gas cases assert spatial convergence; all three families run in both
energy formulations through the existing suite harness. Their reference
functions have independent integral, constitutive-law and ODE checks in
`test/verification/exact/selftests.jl`.

The burnout cases share V-BO-01's deck (`V-BO-01.jl` defines it, its step
recorder and its QoIs): a 5.9 mm PMMA slab on 12 mm of Kaowool under 50 kW m⁻², the
MaCFP PMMA gasification case with the Gpyro V2 property fits under radiative transfer,
the heater diffuse and the Kaowool's back open to the surroundings, solved at 60 PMMA
cells (0.098 mm). V-BO-01 requires complete burnout (the live thickness at the end is
the substrate's), the exact mass of the PMMA layer lost (within 0.3 % of the initial
mass), a mass ledger closed within $3\times10^{-5}$ (§18.4.1), and no accepted state
whose surface balance did not converge or sits on the trial clamp; the number of
deactivation invocations is reported, not asserted. V-BO-02 runs the deck on a fixed
mesh under surface absorption, where only the top cell deactivates, one cell at a time
(60 events), with the live-cell temperature below 1000 K. V-BO-03 makes the substrate
transparent and requires the radiation leaving through the back
(`extras.radiation_back`) to exceed 1 % of the radiation entering
(`extras.radiation_absorbed`); its share peaks at 0.889. V-BO-05 runs the deck on a
fixed mesh, where the PMMA beneath the surface empties nearly uniformly, the exposed
cell slowest; the crossing cells leave with the spent cells above them, and the run
must burn the layer out under V-BO-01's requirements in fewer invocations than cells,
with no cavity (§14.4). V-BO-06 grades the PMMA cells toward the surface (each
1/1.02 of the one beneath at 60 cells) under V-BO-01's requirements; V-BO-07 mixes in
a second solid of half the density and a tenth of the pre-exponential factor, graded
from none at the substrate to half at the surface, under the same requirements;
V-BO-08 burns a 1 mm layer off the 12 mm substrate and requires the correction
velocity to be exactly zero at every Kaowool node at every saved time.

The cases from V-BO-09 hold the event path at reaction orders other than one and on
Lagrangian cells. V-BO-09 compares it with the exact solution of each material point at
orders 0.5 and 1.2. V-BO-10 burns a column without a residue through to the thickness floor
at orders 0, 0.5 and 1.2; at 0.5 the threshold pair and the mesh pair are saved every
0.025 s over the window they compare, since each event is a step in the rate and their
peak differences read the time between two runs' steps, and a further pair keeps the
temperature and enthalpy forms' difference in sight (§14.10). V-BO-11 runs `examples/06`
at order one on Lagrangian cells, where cells leave from under live ones, against the
corrected default. V-BO-12a holds what deactivation costs at order zero to what the mesh
costs, between 40 and 80 cells of the same deck without deactivation, in the integrated
rate and the mass; the gate `burnout_order_zero.jl` holds `examples/06` to the same rule at
72 and 144 cells. V-BO-12b requires a char that keeps its volume to keep its cells: no
event, and the burn without deactivation.

Kernel-level checks sit beside the suite in the module tests: the radiation rows
against the exact two-stream solution, the telescoping of the cell sources, the
isothermal equilibrium and the heaters' beams (`test/kernels/test_radiative_transfer.jl`),
the interface's emissivity in both directions (`test/physics/test_radiation.jl`); the depletion limiter, the
constant-heating-rate peak temperature and the Kissinger slope
(`test/kernels/test_kinetics.jl`); the gas-transport fluxes, the vent and the
upwind side at zero velocity (`test/kernels/test_gas_transport.jl`); the relative
fluxes' free stream, isothermal advection and convergence order
(`test/kernels/test_relative_flux.jl`); and the closures of `test/physics/`. Two
conventions matter when a case transcribes literature parameters: $h>0$ is
endothermic here, the opposite of ThermaKin's published sign (Gpyro V2 and FDS use the
same sign as Pyrolysis.jl, §6.10.2); and most exact-kinetics cases disable the
depletion limiter (`DepletionLimiter(enabled = false)`) and leave the temperature
gates open (§18.2.2), while V-RX-02d keeps the limiter on as a guard.

**Cross-code overlays.** Native inputs must represent the same active equations,
material laws, boundaries and observable before a curve is included. Retained
outputs, provenance and transformations are under `test/verification/reference/`.
The matched-series registry reads them in report mode; assert mode never
touches them. The coverage matrix in
`docs/guide/verification/comparison_coverage.md` identifies full and partial matches.
Both FDS and Gpyro cover V-HC-01/02/04/05, V-RX-01, V-RX-02a–c, V-RX-04,
V-RX-05a–b, V-CPL-03 P1/P2/P3 and the subcritical V-CPL-04 steady profile.
Gpyro additionally covers V-HC-03, the apparent-heat-capacity route
of V-CPL-01, V-GT-07/08 and V-RX-05c. The FDS flux-input restriction is
discussed in §12.11.3. No page shows another code for the cases on meshes of more
dimensions. FDS 6.11.1's three-dimensional solid conduction (`HT3D`) runs the problem
of V-HC-06a on two meshes, the finer at two time steps
(`test/verification/reference/fds/README.md`), and its comparison with the exact
solution and with Pyrolysis.jl is recorded outside the published pages. Beside it,
OpenFOAM-dev's solid module of `foamRun` runs the finite cylinder of V-HC-08a on a 5°
wedge one cell thick at $20\times20$ and $40\times40$ cells
(`test/verification/reference/openfoam/README.md`). Each code is compared with the
exact series at its own cell centres, and both at four interior points; the exact
series is the arbiter, OpenFOAM's wedge having no counterpart of the axis faces (its
cells on the axis are prisms). Over the four points and the three output times
Pyrolysis.jl's largest error is 0.46 and 0.80 of
OpenFOAM's at $20\times20$ and $40\times40$, and falls by a factor of 3.7 between
the two resolutions. This comparison too is recorded and read by no verification page.
Gpyro V2, the matched study's executable, runs the steady Darcy problem of V-GT-10c on
$2n\times n$ intervals, $n=8$ to 64, its uniform gas source a zero-order reaction
without activation energy (`test/verification/reference/gpyro/README.md`). Each code is
compared with the case's exact series at its own points, Gpyro's nodes on the boundary
and the package's cell centres off it. At the case's rise of 0.1 % of $P_0$ Gpyro's
pressure error falls at second order (its $L^\infty$ error 0.600 to 0.00964 Pa, orders
1.97, 1.99 and 2.00, against the package's 2.89 to 0.0600 Pa); its outflows, rebuilt from
its pressure field by its own face rule, converge at 1.72 to 1.80 and the package's at
1.65 to 1.77 over the same meshes, both held below two by the corners where an open side
meets the open top; and its native `MLR`, which copies the first interior face's flux
onto the boundary face, is first order low, by 12.2 % to 1.57 % of the source. This
comparison is recorded and read by no verification page.
A series marked `crosscode = true` is drawn as a muted
context layer in a separate `_vs_codes` variant of each affected figure, so the base
figure keeps the solver's own error on its own scale; for exact-solution cases the
other codes' *errors* against the same exact solution are compared.
The guide's formulation comparisons use V2 at the revision in
§1.6.5. Every cross-code comparison, with that pinned Gpyro V2 revision,
FDS 6.11.1 and ThermaKin2Ds 7, is a matched native-input run at seven
configurations (coarser and finer time steps and a finer mesh). The native
inputs and outputs, executable hashes, solve times and each deck's source
and transformations are under `test/verification/reference/matched/`.
ThermaKin2Ds is built from its source, which is not redistributable and is
not committed, with only a start-time-banner portability change; the build
script and the source and executable hashes are retained with the outputs.
The same runs are timed on one pinned core under `scripts/timing/README.md`;
the times and their provenance are in `test/verification/reference/matched/timing/`.
In particular, FDS V-RX-05a–b uses `ADJUST_H=F` to match the specified local
reaction heat. No gas-transport comparison is attributed to FDS, and the
V-CPL-04 comparison does not extend to the upper-temperature-gated runaway branch.

The reports compare accuracy, and each case compares cost at matched accuracy: for each external run, that code's cheapest run at least as accurate against this code's cheapest mesh and solver tolerance at least as accurate on every scored reference. The ratio is a cost at equal accuracy for that problem, not a pure solver speedup; on the smallest problems the external times are mostly input, setup and output. See the [comparison basis](../verification/comparison_coverage.md#comparison-basis-audit) for mesh conventions and time refinement. ThermaKin2Ds cannot express V-CPL-01, V-RX-02a/c or the pressure-driven V-GT-02–06 and V-GT-08; the [coverage matrix](../verification/comparison_coverage.md) gives the reasons.

---

## 18.2 Method of manufactured solutions and analytical checks

The most rigorous verification tool is the *method of manufactured solutions*
(MMS): one chooses analytic fields, substitutes them into the governing equations
to obtain the exact forcing, supplies that forcing to the discrete solver, and
confirms that the numerical solution converges to the chosen fields at the designed
order. The suite's driver (`test/verification/exact/mms.jl`) provides `MMSFields`,
exact-source generators that evaluate every coefficient through the package's own
property and kinetics functions (mixing rules, floors, gates and limiter included)
and take the spatial derivatives of the fields by nested ForwardDiff, manufactured
Neumann boundary conditions (`HeatFluxBC` and `MassFluxBC` with time-dependent
fluxes), and `solve_mms`. `solve_mms` passes the sources to `solve` through its
`sources` keyword as `VolumetricSources`: the species sources on the mass rows as
$S_\xi V$, the temperature-rate source on the energy row (times the heat-capacity
sum in the enthalpy form), both functions of the cell-centre position and the time,
which the colored Jacobian differentiates with the rest of the residual, so the
Jacobian stays exact with the sources active (§13.5.4). The cases are V-MMS-01
(the coupled system on a fixed mesh), V-MMS-02 (free-stream preservation under
prescribed motion), V-MMS-03 (order under prescribed motion) and V-MMS-04 (order
under reaction-driven motion); V-MMS-05 adds radiative transfer (§18.2.3),
V-MMS-06 a material that conducts per material axis under a frame turned in the
plane of a planar mesh, and V-MMS-07 fields on a moving meridian section (§18.2.4).

Mesh motion enters in two ways. Under **prescribed motion**, `solve_mms` passes the
mesh velocity to `solve` as `correction = PrescribedCorrection(w)`: the mesh moves over a
solid at rest and every inventory crosses the faces at the mesh-relative velocity
(the relative fluxes of §11.6 with the prescribed correction, §11.7.7), so the
manufactured sources are the fixed-frame ones. Under **reaction-driven motion**
(`MMSMotion`, V-MMS-04) the mesh is the solid and every inventory rides it, so each
source is assembled in the material-following frame,

$$
S_j=\partial_t\xi^*_j+w^*\partial_z\xi^*_j+[\partial_zJ^*_j]_\text{gas}-\dot\omega^*_j+\xi^*_j\theta^*,
$$

with $w^*$ the integral of the manufactured strain rate $\theta^*$; the temperature
source is assembled in the same frame. Because the boundary values a condition fixes
enter through a one-sided difference over the half-cell (§13.12), the driver imposes
fluxes rather than face temperatures, so the boundary does not cap the observed order.

**On a planar mesh (V-MMS-06).** The manufactured temperature
$T=300+100\sin(\pi x_1)\sin(\pi x_2)$ K on the unit square is held at 300 K on the
four sides, under the conductivity $k\mathbf K$ with
$\mathbf K=\mathbf R\operatorname{diag}(4,1)\mathbf R^{\mathsf T}$, $\mathbf R$ the
rotation by $30^\circ$, and $\rho=c=k=1000$ in SI units. The material conducts per
material axis, $4k$ along its first axis and $k$ along the other two
(`PerAxis(4000.0, 1000.0, 1000.0)`), under the uniform frame whose first axis lies at
$30^\circ$ in the plane, its second across it in the plane and its third along the
direction the mesh does not resolve, so the in-plane block of its conductivity is
$k\mathbf K$. The temperature-rate source $-\nabla\cdot(k\mathbf K\nabla T)/\rho c$,
evaluated at the cell centroids and passed to `solve` as `VolumetricSources`
(`test/verification/exact/planar_mms.jl`), makes it steady. The mesh is the
$n\times n$ box mesh of the square moved by a smooth distortion that keeps its
outline, so no face is axis-aligned or orthogonal to the line joining its centroids
and the cross part of the flux enters every face (§7.1.3). The solve starts from the
manufactured field and runs to 1000 s, past the slowest mode's decay time of at most
51 s, and is compared with the discrete steady state $T_{ss}$ of two Newton steps on
the energy rows (`discrete_steady_temperatures`): the steadiness
$s=\lVert T(1000\,\mathrm s)-T_{ss}\rVert/\lVert T_{ss}-T^*\rVert$ (volume-weighted
$L^2$ at the centroids) must stay below $10^{-3}$, so the transient does not enter the
measured order. It is at most $3.4\times10^{-12}$ on the report ladder of 8 to 64 cells
a side, and $1.4\times10^{-12}$ and $7.8\times10^{-13}$ at 32 cells a side in the
temperature and enthalpy forms. From 8 to 64 cells a side the $L^2$ error falls at
orders 1.738, 1.913 and 1.978, and the $L^\infty$ error at 1.358, 1.815 and 1.949,
reaching order two once the mesh resolves the distortion. Assert mode checks the
$L^2$ pair from 16 to 32 cells a side within $[1.9, 2.1]$; the pair from 8 to 16 is
reported, not held: on 8 cells a side nearly half the cells lie beside the held sides,
whose gradients are fitted with the held temperatures among their data (§13.6.4), and
the fit lowers that rung's error the most. The module test of the same field
(`test/multid/test_conduction.jl`, §13.6.4) requires the $L^2$ rates from 16 cells a
side on, and the finest $L^\infty$ rate, to be at least 1.9. The sides hold the
field's own boundary value of 300 K, through the half-cell difference of §13.12.

> **What MMS cannot see: wrong-equation defects.** MMS verifies that the
> discretization solves the code's *own* target equations at the designed order —
> the manufactured source is built from those same equations, so a term the
> formulation wrongly includes (or omits) is compensated in the source and is
> invisible at every order and every resolution. A spurious advection term on a
> mesh that rides the solid, for example, would pass every MMS case untouched. Only
> checks with an *independent physical identity* that the code does not define can
> catch a wrong-equation defect: an exact solution (the Landau travelling wave of
> V-CPL-02, the exact thickness of V-BO-04), a conservation endpoint (the
> shrink/swell endpoints and the sealed column of V-CPL-03), or the term-by-term
> construction of the energy row (§18.4.3). This is why the suite pairs MMS
> (discretization order) with exact-solution and conservation anchors (formulation
> correctness): the two families have disjoint blind spots.

Pyrolysis.jl also checks each physics kernel in a parameter regime where an exact
solution of its equation is already known and no manufactured forcing is needed.
These are the building blocks; each anchors a specific term of the residual.

### 18.2.1 Pure conduction

With gas transport, reaction and radiation absent, the energy equation of §7
collapses to the linear heat equation

$$
\rho c_p^\mathrm{eff}\,\frac{\partial T}{\partial t}=-\nabla\!\cdot\mathbf q_\mathrm{cond},
\qquad\mathbf q_\mathrm{cond}=-k\,\nabla T .
$$

For constant $\rho c_p^\mathrm{eff}$ and $k$ on a fixed mesh this is
$\partial_tT=\alpha_\mathrm{th}\,\partial_{zz}T$ with thermal diffusivity
$\alpha_\mathrm{th}=k/\rho c_p^\mathrm{eff}$, which admits a wealth of closed-form
solutions: the error-function response of a semi-infinite solid, with its
convective-surface (Biot-coupled) variant (V-HC-01), the eigenfunction series of a
finite slab with a convective front face (V-HC-02a–d over Bi = 0.1 to 100) or a
constant flux (V-HC-03, with its back-face plateau $\Delta T\to q''L/2k$ and the exact
mean-temperature rise $q''/\rho cL$), and the decaying-cosine eigenmode

$$
T(z,t)=T_\infty+(T_0-T_\infty)\cos\!\Big(\frac{\pi z}{2L}\Big)
\exp\!\Big(-\alpha_\mathrm{th}\frac{\pi^2}{4L^2}t\Big)
$$

on $[0,L]$ with an insulated bottom (`AdiabaticBC`) and a fixed top
(`DirichletThermalBC`). The single decay constant $\alpha_\mathrm{th}\pi^2/4L^2$
makes this an exacting check on the whole conduction pathway: the face
conductivity, the scatter, the heat-capacity sum and the time integration must all
be correct for the numerical decay rate to match.

The discrete face flux verified here is (§13.7.1)

$$
q_f=-k_f\,\frac{T_n-T_o}{d_o+d_n},\qquad
k_f=\frac{(d_o+d_n)\,k_ok_n}{d_ok_n+d_nk_o+\eta(d_o+d_n)},
$$

the guarded distance-weighted harmonic mean. On a *uniform* mesh
$d_o=d_n=\Delta z/2$, and for constant $k$ the scheme is the textbook second-order central
difference; V-HC-01 observes spatial orders 1.991 and 1.998 between 40, 80 and 160
cells. The harmonic mean (rather than the arithmetic one) is verified by the
two-layer slab V-HC-04: with the conductivity jump on a face, the steady cell
temperatures and the boundary fluxes match the series-resistance network to
integrator precision for ratios 10:1 and 100:1; with the interface off a face
(V-HC-04c) the numerics match the network of the face-quantized interface to
$10^{-11}$, and the whole error against the true interface is that quantization
(§13.12). V-HC-04d places a mesh face at the same prescribed 10.2 mm interface
using `line_mesh`; the prescribed and represented geometries then
coincide. Both c and d report the two error measures separately and use the
same physical native-solver comparisons. V-HC-05 measures the discretization error of a $k(T)$ slab against
the Kirchhoff-transform solution, with a convergence check.

**On a planar mesh** the operator of §7.1.3 conducts heat isotropically or, in a
material whose conductivity is given per material axis, along the axes of its
orientation, each face forming its conductivity tensor from the frame at its centre.
V-HC-06 cools a rectangle $L_x\times L_z=0.04\times0.02$ m
($\rho c=10^6$ J m⁻³ K⁻¹), uniformly at 473.15 K, by convection to 293.15 K
with $h=20$ W m⁻² K⁻¹ on its right and top sides, the left and bottom adiabatic. Its
conductivity is $ka_x$ along $x$ and $ka_z$ along $z$, $k=0.2$ W m⁻¹ K⁻¹: isotropic in
V-HC-06a ($a_x=a_z=1$); in V-HC-06b $a_x=4$ and $a_z=1$, a material of conductivities
$(4k,k,k)$ along its axes (`PerAxis(0.8, 0.2, 0.2)`) under `grain_along(1; radial = 2)`,
its first axis along $x$, its second along $z$ and its third along the depth. The
problem separates,

$$
\frac{T-T_\infty}{T_i-T_\infty}=\theta\Big(\frac{x}{L_x},\mathrm{Fo}_x\Big)\,
\theta\Big(\frac{z}{L_z},\mathrm{Fo}_z\Big),\qquad
\mathrm{Fo}_\bullet=\frac{\alpha_\mathrm{th}a_\bullet t}{L_\bullet^2},
$$

each factor the convective slab series of V-HC-02 with its own Biot number
$hL_\bullet/ka_\bullet$ (4 and 2 in member a, 1 and 2 in member b), and a side's mean
temperature is the factor at the side times the other factor's mean over its slab
(`slab_convective_theta_mean`), against which the side's area-weighted series
`sol.boundary_T` is checked. On the uniform $2n\times n$ mesh every face is normal to a
material axis and no face has a cross part, so the case verifies the conduction normal
to the faces along each material axis and the convective sides; V-MMS-06 (§18.2)
verifies a frame oblique to the faces. The volume-weighted
$L^2$ error of the cell temperatures at 600 s falls at orders 2.0015, 2.0004 and 2.0001
(a) and 2.0023, 2.0006 and 2.0001 (b) from 10 to 80 cells along $z$, each within 0.1 of
two, as the case holds for every pair (assert mode checks V-HC-06a from 10 to 20;
V-HC-06b has no spot check).

V-HC-07 is an identity with no closed form. A 10 mm conductor whose $c$ and $k$ rise
linearly with the temperature, heated on its top by 30 kW m⁻² while it reradiates and
convects, its bottom adiabatic, is solved on a line of $n$ cells graded by 1.05 toward
the top and on a box of four 1 m columns over the same node heights, its sides
adiabatic, where no heat crosses a side face and each column is the line. With a first
step of 0.1 s the two solves take the same accepted and rejected steps, every box cell
holds its line cell's temperature within $10^{-8}$ K (measured $2.4\times10^{-12}$ K in
the temperature form and $6.1\times10^{-12}$ K in the inventory form at $n=20$), the
columns agree within $10^{-10}$ K and the box's energy per column is the line's within
$10^{-12}$ relative. From the default first step of $10^{-4}$ s round-off enters the
first error estimate, and at $n=20$ the two solves, though they take the same numbers of
accepted and rejected steps, part by up to $3.7\times10^{-8}$ K in the temperature form
and $2.8\times10^{-8}$ K in the inventory form. The test
suite holds the same identity row by row (`test/multid/test_reduction.jl`, §18.9.2).

**On a meridian section** the operator of §7.1.3 runs on the metric of revolution of
§13.2.6, its fluxes weighted by the faces' areas of revolution, so the scheme carries
the cylindrical Laplacian $(1/r)\,\partial_r(r\,k\,\partial_rT)+\partial_z(k\,\partial_zT)$.
V-HC-08 cools a solid cylinder of radius $R=0.02$ m and height $2H=0.04$ m
($k=0.5$ W m⁻¹ K⁻¹, $\rho c=10^6$ J m⁻³ K⁻¹), uniformly at 400 K, to 300 K by
convection through its side ($h=50$ W m⁻² K⁻¹, a Biot number of 2) and through its
ends, convective in member a ($h=100$ W m⁻² K⁻¹, Biot number 4) and held at 300 K in
member b. The solve takes the upper half, the meridian section $[0,R]\times[0,H]$ on
$n\times n$ rectangles over the full turn, the mid-plane a symmetry tag (§12.7.6) and
the axis with no condition. The operator and the conditions separate, so the exact
field is the product of the slab series in $z$ (for the held end with the eigenvalues
$(2m-1)\pi/2$) and the cylinder series in $r$,

$$
\frac{T-T_\infty}{T_i-T_\infty}=\theta\Big(\frac zH,\frac{\alpha_\mathrm{th}t}{H^2}\Big)\,
\theta_{\text{cyl}}\Big(\frac rR,\frac{\alpha_\mathrm{th}t}{R^2}\Big),
$$

each summed over 80 roots. The cell temperatures are compared at 40, 80 and 160 s with
the field at the cells' centroids in the section, the $L^2$ norm weighted by the cells'
volumes of revolution. Both norms fall at order two at every time in both members, the
report ladder observing rates between 1.96 and 2.04 from 8 to 64 cells a side (assert
mode checks the $L^2$ pair from 8 to 16 at 160 s within $[1.9, 2.1]$). The held end
meets the uniform start with a jump, and member b's largest error at 40 s lies on the
axis inside the end's thermal layer; it falls at order two with the rest. Two scalars
are held to tolerances: the mean temperature of the cells on the axis, the solution's
`boundary_T[:axis]`, against the exact field's mean at their centroids, at
$r=\Delta r/2$; and the heat flowing in through the side, its mean net flux times its
area of revolution, against $2\pi k(T_i-T_\infty)H\,\partial_{\tilde r}\theta_{\text{cyl}}(1)\,\langle\theta\rangle$,
$\langle\theta\rangle$ the slab factor's mean over $[0,H]$, within $5\times10^{-5}$
relative at 64 cells a side in member a.

V-HC-10 is the identity of V-HC-07 on meridian sections. The conductor of V-HC-07,
heated on one face while it reradiates and convects, every other face adiabatic, is
solved on a meridian section on which the solution does not vary along one axis, and on
the line of the other axis made by the same code from the same node coordinates to the
last bit. In member a a solid cylinder of radius 10 mm heated on its side, $n$ rings by
two rows 1 m high, is compared with the cylindrical line on the same radii, of unit
axial length; the box's back is its axis (`back = :axis`), the plain mean of the axis
cells' temperatures, against the line's face at $r=0$. In member b a slab 10 mm thick
heated on top, two unequal rings about the axis (radii 0, 0.3 and 0.5 m) by $n$ cells
along $z$, is compared with the planar line on the same heights, every radial weight
cancelling in a temperature row. From a first step of 0.1 s the two solves take the same
accepted and rejected steps, every box cell holds its line cell's temperature within
$10^{-8}$ K (measured $1.5\times10^{-12}$ and $5.5\times10^{-12}$ K in member a,
$1.4\times10^{-12}$ and $2.3\times10^{-12}$ K in member b, in the temperature and the
inventory form at $n=20$), the spread across the uniform direction stays within
$10^{-10}$ K, and the box's energy is the line's times 2 in member a (two rows, each of
the line's unit axial length) and times $\pi\,(0.5\ \text{m})^2$ in member b (the rings'
area over the line's unit area), within $10^{-12}$ relative. The
reradiation and the temperature-dependent properties make the rows nonlinear, so the
identity is not one of a linear system. The test suite holds the same identities row by
row, on fixed and moving sections (`test/multid/test_reduction.jl`), and V-CPL-07 holds
them for a box and sections that char and shrink (§18.2.4).

V-HC-12 runs a material that conducts per material axis on a meridian section. A solid
of $\rho=500$ kg m⁻³ and $c=1500$ J kg⁻¹ K⁻¹, conducting 0.8, 0.2 and 0.15 W m⁻¹ K⁻¹
along its longitudinal, radial and tangential axes, fills the hollow cylinder
$a=0.01\le r\le b=0.03$ m, $0\le z\le H=0.02$ m, its grain along the axis and its radial
axis along $r$ (`grain_along(2; radial = 1)`): $k_z=0.8$ and $k_r=0.2$ W m⁻¹ K⁻¹, and the
azimuth is the tangential axis. The section is $n\times n$ uniform rectangles over the
full turn, fixed. The inner wall is held at $T_\infty+\Delta T\cos\lambda_1z$,
$T_\infty=300$ K and $\Delta T=200$ K, given at each face centre; the outer wall
convects to $T_\infty$ with $h_r=40$ W m⁻² K⁻¹ and the end $z=H$ with
$h_z=60$ W m⁻² K⁻¹; the end $z=0$ is a symmetry tag. With $\zeta_1$ the first root of
$\zeta\tan\zeta=h_zH/k_z=1.5$, $\lambda_1=\zeta_1/H$ and $\mu_1=\lambda_1\sqrt{k_z/k_r}$,
the steady field of $k_r(\partial_{rr}T+\partial_rT/r)+k_z\partial_{zz}T=0$ is

$$
T=T_\infty+\Delta T\,R_1(r)\cos\lambda_1z,\qquad
R_1=\alpha_1I_0(\mu_1r)+\beta_1K_0(\mu_1r),\quad R_1(a)=1,\quad -k_rR_1'(b)=h_rR_1(b),
$$

the first term of the series of `test/verification/exact/hollow_cylinder_series.jl`,
which carries its own self-tests; the inner wall's profile is that one mode, so the
field is analytic and every corner compatible. The solve starts from the exact field at
the centroids and runs to 3000 s, past the slowest mode's decay in about 140 s; beside
it, two Newton steps on the energy rows from the start give the discrete steady state
(`discrete_steady_temperatures_from_start`), and the steadiness, defined as in V-MMS-06
(§18.2), must stay below $10^{-3}$ on every rung (at most $1.2\times10^{-9}$ on the
report ladder). The cell temperatures are compared with the exact field at the
centroids, the $L^2$ norm weighted by the volumes of revolution, and the heat flowing
out through the outer wall and the end and in through the inner wall at 3000 s, each the
mean net flux times the area of revolution, with their closed forms: relative errors
$4.3\times10^{-3}$, $1.7\times10^{-2}$ and $1.4\times10^{-2}$ at 8 cells a side, and
$6.9\times10^{-5}$, $2.7\times10^{-4}$ and $2.2\times10^{-4}$ at 64. From 8 to 64 cells
a side the $L^2$ error falls at orders 1.966, 1.991 and 1.998 and the $L^\infty$ error
at 1.813, 1.912 and 1.957: the case holds order two in both norms from 16 cells a side
on and reports the pair from 8. Assert mode checks the $L^2$ pair from 16 to 32 within
$[1.9, 2.1]$, and the errors and heat flows at 8 cells a side within three times their
recorded values.

**On a polar mesh** (V-HC-09) the annulus $r_{\text{in}}\le r\le r_{\text{out}}=0.05$ m
of the conductor of V-HC-08, in planar coordinates 1 m deep, is meshed by
`annulus_mesh` with $n$ rings of $6n$ cells, the radial nodes of every member by one
rule (where the hole is small, the first $n/4$ rings uniform in $\ln r$ up to
$0.2r_{\text{out}}$). V-HC-09a holds both circles, $r_{\text{in}}=0.2r_{\text{out}}$, at
the harmonic field
$T=300+50\ln(r/r_{\text{in}})/\ln(r_{\text{out}}/r_{\text{in}})+50\,(r/r_{\text{out}})^2\cos2\theta$
K, given at the face centres, the chords' midpoints; from 325 K it is integrated to
$5(r_{\text{out}}-r_{\text{in}})^2/\alpha_\mathrm{th}$, steady there within $10^{-6}$ K,
and the mesh's area matches the chords' closed form of §13.9.7 within $10^{-12}$.
V-HC-09b to e hold the solid disc's field $300+50\,(r/r_{\text{out}})^p\cos p\theta$ K on
the outer circle with the inner circle insulated, for $p=1,2$ at
$r_{\text{in}}/r_{\text{out}}=0.05$ and $0.2$, and compare the solution with the
annulus's own harmonic field. The errors fall at order two: from 16 to 64 rings the
report ladder observes $L^2$ rates between 1.96 and 2.00 and maximum-norm rates between
1.92 and 1.99, except the maximum norm of V-HC-09b ($p=1$, the small hole), whose largest
error sits in the ring beside the hole and falls at 1.64, 1.84 and 1.93 from 8 to 64
rings; assert mode checks the $L^2$ pair from 16 to 32 rings within $[1.9, 2.1]$. The
hole's error, the largest difference from the disc's field over the first ring and over
the ring nearest $r_{\text{out}}/2$, matches the closed form of §13.9.7 at the ring's
centre radius within the scheme's error. For $p=1$ it is 2.4 K in the first ring and
0.19 K near $r_{\text{out}}/2$ at $r_{\text{in}}=0.05r_{\text{out}}$, and 8.9 K and
2.9 K at $r_{\text{in}}=0.2r_{\text{out}}$, of a 50 K amplitude; for $p=2$ it is 0.11 K
and 1.9 K in the first ring at the two radii. V-HC-09f takes $r_{\text{in}}=0.2r_{\text{out}}$ with the
inner circle adiabatic and the outer convective ($h=50$ W m⁻² K⁻¹, 300 K), from 400 K
to a Fourier number of 0.2, against the package's cylindrical line on the same $n+1$
radial nodes. A polar cell's centre is not the line's (§13.9.7), so the two are
different second-order schemes for one problem: under joint refinement, $n$ rings of
$6n$ cells against $n$ line cells, the largest difference of a ring's mean temperature
from its line cell falls at orders 1.98, 1.99 and 2.00 from 8 to 64 rings, while the
full ring keeps the solution axisymmetric (the spread within a ring below
$10^{-10}$ K) and the two solves take the same steps.

V-HC-11 runs a material that conducts per material axis on polar meshes: the
cross-section of a log in planar coordinates, 1 m deep. A wood-like solid
($\rho=c=1000$ in SI units) conducts $k_L=0.5$ W m⁻¹ K⁻¹ along its grain, $k_R$ along
its radial axis and $k_T=0.2$ W m⁻¹ K⁻¹ along its tangential axis, its growth rings
about a pith $\mathbf c$ (`rings_about(c)`) and its grain normal to the section, so that
in the section
$\mathbf K=k_R\hat{\mathbf r}\hat{\mathbf r}^{\mathsf T}+k_T\hat{\boldsymbol\theta}\hat{\boldsymbol\theta}^{\mathsf T}$,
$\hat{\mathbf r}$ pointing away from $\mathbf c$ and $\hat{\boldsymbol\theta}$ along the
ring. With $(\varrho,\varphi)$ polar about $\mathbf c$,

$$
T=T_0+\Delta T\Big(\frac{\varrho}{r_{\text{out}}}\Big)^m\cos n\varphi,\qquad m=n\sqrt{k_T/k_R},
$$

$T_0=400$ K, $\Delta T=100$ K, $n=2$, is steady wherever $\varrho>0$ and has no mean
over $\varphi$. Members a and b take the annulus
$0.2r_{\text{out}}\le r\le r_{\text{out}}=0.05$ m, $n$ uniform rings of $6n$ cells,
the pith at its centre, with $k_R/k_T=4$ ($m=1$) and $1/4$ ($m=4$): every face's normal
is a principal direction of $\mathbf K$ at its centre. Members c and d take the quarter
sector $0.2r_{\text{out}}\le r\le r_{\text{out}}$, $0\le\theta\le\pi/2$, $n$ rings of
$n$ cells, with $k_R/k_T=4$ and the pith outside it, at
$-0.1r_{\text{out}}(1,1)/\sqrt2$ and $-0.3r_{\text{out}}(1,1)/\sqrt2$, so the frame
turns across every cell and every face carries a cross part. Member e takes the annulus
of member a with the pith in the hole, $0.1r_{\text{out}}$ off the centre, the frame
turning against the mesh by up to $30^\circ$ on the inner circle. Every side is held at
the exact field at its face centres (`AtFace`); each member runs from a uniform $T_0$ to
$5(0.8r_{\text{out}})^2/\alpha_\mathrm{th}$, the diffusivity taken from the smaller of
$k_R$ and $k_T$, and is steady there within $10^{-6}$ K (at most
$9.1\times10^{-13}$ K on every rung in the temperature form). The $L^2$ and $L^\infty$ errors of the cell
temperatures at the centroids are taken against the exact field, the expected order
two in both norms and the rate of a held pair within $[1.9, 2.1]$:

- V-HC-11a: both norms fall at order two from 8 to 64 rings (rates 2.001 to 2.031),
  held from 16 rings on;
- V-HC-11b: the $L^2$ rates are 1.941, 1.985 and 1.996, held from 16 rings on; the
  $m=4$ field curves most in the outer ring, where the largest error sits, and the
  $L^\infty$ rates 1.771, 1.897 and 1.952 are held on the finest pair only;
- V-HC-11c and d: the largest error sits in the first column of cells beside a held
  straight side, where the face carries a cross part and the held value enters the flux
  with its derivative along the face, and decays inward over a few columns. From 8 to 256
  rings the $L^2$ rates are 1.861, 1.947, 1.986, 1.999 and 2.002 (c) and 1.861, 1.957,
  1.997, 2.008 and 2.008 (d), held on 32 → 64 and 64 → 128; the $L^\infty$ rates rise
  from 1.577 to 1.912 (c) and from 1.541 to 1.902 (d), held on 128 → 256 only;
- V-HC-11e: the largest error sits beside the hole, where the frame turns most against
  the mesh; the $L^2$ rates are 1.820, 1.908 and 1.957, held from 16 rings on, and the
  $L^\infty$ rates 1.715, 1.834 and 1.910, held on the finest pair only.

The pairs not held are reported. Assert mode checks the $L^2$ pair from 16 to 32 rings
within $[1.9, 2.1]$ in members a, b and e; c and d have no spot check, their held pairs
lying on the report's rungs from 32 to 256 rings. At 8 rings assert mode holds every
member's errors within three times their recorded values and its steadiness within
$10^{-6}$ K.

V-HC-11f runs a reacting material of two per-axis components on the annulus
$0.2r_{\text{out}}\le r\le r_{\text{out}}=0.02$ m, $n$ uniform rings of $6n$ cells,
its rings about the centre. A wood ($\rho=500$ kg m⁻³, $c=1500$ J kg⁻¹ K⁻¹,
conducting 0.35, 0.15 and 0.13 W m⁻¹ K⁻¹ along its longitudinal, radial and tangential
axes) chars by one first-order reaction without gas ($A=10^4$ s⁻¹, $E=80$ kJ mol⁻¹,
$h=300$ kJ kg⁻¹, endothermic) to a char ($\rho=150$ kg m⁻³, $c=1100$ J kg⁻¹ K⁻¹,
conducting 0.10, 0.07 and 0.05 W m⁻¹ K⁻¹), $k_R\neq k_T$ in both, so a tangential
conductance taken where a radial one is due would show. The outer circle is heated by a
gas at 700 K ($h=25$ W m⁻² K⁻¹), the inner circle adiabatic, from 300 K to 800 s; the
outer ring chars partly (its conversion, a quantity held inside $(0.2, 0.9)$, is 0.49 to
0.63 on the report ladder), so the kernels mix two components of different anisotropy
along a turning frame through a reaction. The reference is the package's cylindrical
line on the same $n+1$ radial nodes along the material's radial axis
(`line_mesh(r; coordinates = Cylindrical(), material_axis = 2)`). As in V-HC-09f the
two are different second-order schemes for one problem: under joint refinement the
largest difference of a ring's mean temperature from the line's cell at 200, 400 and
800 s falls at orders 1.985, 1.996 and 1.999 from 8 to 64 rings, every pair held within
0.1 of two (assert mode checks the pair from 16 to 32); the spread within a ring stays
below $10^{-10}$ K (at most $1.1\times10^{-11}$ K) and the two solves take the same
accepted and rejected steps. Under the uniform frame `grain_along(3; radial = 1)`, whose
axes do not follow the rings, the difference does not fall with refinement (7.29, 8.19
and 8.41 K on 8, 16 and 32 rings).

**On a mesh of hexahedra** (V-HC-13) a solid of $\rho=c=1000$ in SI units, conducting
$\mathbf k=(0.8, 0.2, 0.5)$ W m⁻¹ K⁻¹ along its three axes, fills the box $[0,L]^3$,
$L=0.05$ m, under the uniform frame $\mathbf Q=\mathbf R_y\mathbf R_z$ whose axes
$(0.48, 0.6, 0.64)$, $(-0.36, 0.8, -0.48)$ and $(-0.8, 0, 0.6)$ lie along no coordinate
direction, so $\mathbf K=\mathbf Q\operatorname{diag}(\mathbf k)\mathbf Q^{\mathsf T}$ is
full. With $\mathbf S=\operatorname{diag}(\mathbf k)^{-1/2}\mathbf Q^{\mathsf T}$ and
$\boldsymbol\xi=\mathbf S\mathbf x/L$, $\mathbf S\mathbf K\mathbf S^{\mathsf T}=\mathbf I$
and

$$
T=T_0+\Delta T\,u(\boldsymbol\xi),\qquad
u=\xi_1\xi_2\xi_3+\xi_1^3-3\xi_1\xi_2^2+\xi_1^2-\xi_3^2,
$$

$T_0=400$ K, $\Delta T=5$ K, satisfies $\nabla\cdot(\mathbf K\nabla T)=(\Delta T/L^2)\,\Delta_\xi u=0$,
spanning 354.3 to 453.7 K over the box. The mesh is the $n\times n\times n$ box mesh,
every node moved by $0.05L\sin(\pi x/L)\sin(\pi y/L)\sin(\pi z/L)\,(1,-0.5,0.75)$, which
vanishes on the sides, so they stay planar while the cells inside are neither
parallelepipeds nor orthogonal to the lines joining their centroids; the mesh is fixed
and its six sides are held at the exact field at their face centres. The answer is the
discretization's steady state, found without integrating in time by two Newton steps on
the energy rows from the exact field at the centroids
(`discrete_steady_temperatures_from_start`), the residual left at most $10^{-10}$ of the
start's on every rung (at most $6.4\times10^{-12}$). From 4 to 32 cells a side the
$L^2$ error falls at orders 1.838, 1.940 and 1.986 and the $L^\infty$ error at 1.556,
1.803 and 1.915, the largest error in a cell beside a held side. The case holds the
$L^2$ rates of 8 → 16 and 16 → 32 and the $L^\infty$ rate of 16 → 32 within
$[1.9, 2.1]$, and reports the pairs from 4 and the $L^\infty$ pair from 8 to 16, where an
isotropic solid on the same mesh is as slow. Assert mode has no spot check for it: it
holds the errors at 4 cells a side within three times their recorded values and the
residual within $10^{-10}$ of the start's.

> **Implementation note.** `ConductionKernel` (`src/Kernels/conduction.jl`) writes
> the flux on the interior faces between two live cells and skips every other face;
> the boundary faces belong to the thermal boundary kernel. `assemble_rows!`
> (`src/Assembly/residual.jl`) scatters $\mp q_fA_f$ into the owner and neighbour
> energy rows, and the temperature row divides by the floored heat-capacity sum
> (§13.3.4).

### 18.2.2 Single-reaction TGA (0D-idealized cell)

A thermogravimetric experiment heats a small, thermally thin sample at a constant
rate $\beta=dT/dt$ and records the residual mass fraction. In the limit of a single,
well-mixed cell with a uniform temperature ramp, all transport vanishes and the
species balance for a one-step first-order decomposition becomes the 0D ODE

$$
\frac{d\xi_1}{dt}=-A_1\exp\!\Big(-\frac{E_1}{R_gT}\Big)\,\xi_1,\qquad T(t)=T_0+\beta t .
$$

Changing the independent variable to temperature and integrating gives the classic
non-isothermal conversion law

$$
\frac{\xi_1(T)}{\xi_1(0)}=\exp\!\left[-\frac{A_1}{\beta}\int_{T_0}^{T}\exp\!\Big(-\frac{E_1}{R_g\,T'}\Big)\,dT'\right],
$$

whose integral is the Arrhenius temperature integral. Its inflection (maximum
reaction rate) sits at the peak temperature $T_p$ fixed by

$$
\frac{E_1\,\beta}{R_g\,T_p^2}=A_1\exp\!\Big(-\frac{E_1}{R_g\,T_p}\Big),
$$

the FDS-style recipe for recovering $(A_1,E_1)$ from a measured $T_p$ and peak rate
(§6.10, §18.6.2). The module tests drive a 0.1 mm cell between two faces whose
temperature follows the ramp: the mass-loss rate peaks within 2 K of the exact $T_p$
at 10 K/min, and the Kissinger slope over 5, 10, 20 and 40 K/min recovers $E_1$ within
5 % (`test/kernels/test_kinetics.jl`). V-CPL-05 makes the chain exact: the 0D curve
against the temperature integral computed to high precision, then 1D slabs under the
same ramp on both faces, whose volume-mean mass must converge to the 0D curve at
second order in the thickness (the interior lags the faces by the quasi-steady
parabola $\Delta T\approx\beta(L/2)^2/2\alpha$).

Two implementation details must be accounted for when the check is made
*quantitatively* exact:

- **Mass-concentration basis.** The rate law is evaluated on the mass concentration
  $\xi_j$ (kg m⁻³), not a mole fraction or a normalized conversion; for a first-order
  single reactant it is linear in $\xi_1$, and the solution above holds with $\xi_1(0)$
  the initial concentration. Published constants for a normalized mass convert as
  $A_\text{ours}=k_\text{pub}\,\xi_0^{1-n}$ (the header of
  `test/verification/exact/kinetics.jl`).
- **Smooth gates and the depletion limiter perturb the tails.** The temperature gates
  are smooth tanh ramps of width `gate_width` (default 1 K) that leak outside the
  nominal window (§6.2), and the one-sided depletion limiter multiplies each
  reactant's rate by $g(\xi/\xi_\mathrm{th})$, a cubic onset that is zero with zero
  slope at $\xi=0$ joined to $\tanh$ (default $\xi_\mathrm{th}=1$ kg m⁻³), with the
  reaction-order power taken on a finite base (§6.3). Far above the threshold the
  factor is one to within $2e^{-2\xi/\xi_\mathrm{th}}$ (below $5\times10^{-9}$ at
  $10\,\xi_\mathrm{th}$). To compare against the bare Arrhenius solution one either
  leaves the gates fully open and keeps $\xi_1$ well above the threshold, or disables
  the limiter with `DepletionLimiter(enabled = false)`; the exact-kinetics cases do
  the latter (V-RX-01, V-RX-02a–c, V-RX-03, V-CPL-01b, V-CPL-03, V-CPL-05, V-GT-02),
  and V-RX-02d keeps the limiter
  on to require a nonnegative residue below its conversion threshold at twice the
  zero-order burnout time.

### 18.2.3 Radiative transfer: the rows, equilibrium and conservation

The radiative transfer rows (§8.3.3) are the exact solution of the gray two-stream
equations across each cell for its constant emissive power, so for frozen
temperatures and absorption coefficients they have closed forms
(`test/verification/exact/two_stream.jl`, with its own self-tests in
`test/verification/exact/selftests.jl`):

- **Equilibrium.** An isothermal slab facing diffuse radiation at its own temperature
  has $I^- = I^+ = \sigma T^4$ on every face and no source, at any optical thickness,
  mesh and emissivity, behind a mirror or an open back. V-RAD-01 asserts it on the
  rows to $10^{-12}\sigma T^4$ for $\alpha L = 10^{-3}$–$10^{3}$ and, integrated in time
  through the whole solver, every cell held at the surroundings' temperature to
  $10^{-8}$ K.
- **Isothermal emission.** A slab at $\sigma T^4$ facing 0 K through an exposed face of
  transmissivity $\varepsilon$ emits $\varepsilon\sigma T^4(1-t^2)/(1-(1-\varepsilon)t^2)$
  behind a mirror, with $t$ standing for $e^{-\tau_L/\bar\mu}$ and $\tau_L$ the slab's
  optical thickness, independent of the mesh (V-RAD-03, with
  the open backs, to $10^{-12}$).
- **A heater through a slab.** Collimated, diffuse and cone heaters through a cold
  slab, by superposition on the solver's consistent start (V-RAD-02, to $10^{-12}$ of
  the absorbed flux); three cone beams against the exact cone integral.
- **Linear emissive power.** A drop $\Delta\mathcal B$ per cell carries the net flux
  $\Delta\mathcal B\coth\big(\tau_i/(2\bar\mu)\big)$ at every face (V-RAD-04), which
  exceeds the Rosseland flux by about $\tau_i^2/(12\bar\mu^2)$ of it for thin cells (§8.6).

`test/kernels/test_radiative_transfer.jl` asserts the rows against
`two_stream_solve` to $10^{-12}$ for frozen piecewise-constant profiles, both backs,
diffuse and beam heaters and a first live cell inside the column ("rows against the
exact two-stream solution"); that the cell sources sum to the net radiation entering
through the exposed face less the net radiation leaving through the back at arbitrary
trial fluxes ("the cell sources telescope"); and that at a consistent state the three
extras balance the sources and `radiation_emitted` equals $\varepsilon_e I^+_e$ ("the
radiation crossing the faces at a consistent state"). A transparent cell
($\alpha_i=0$) passes every flux unchanged; in the opposite limit $\tau_1\gg1$ the
exposed cell absorbs what crosses the interface and emits at its own temperature.
V-RAD-07 couples the rows with conduction and a convective face against an
independent method-of-lines solution, V-RAD-06 closes the radiative energy ledger
through burnout at every accepted step, and V-MMS-05 measures second order with
radiative transfer on a moving mesh.

The incident flux is sampled at every residual evaluation:
`test/kernels/test_boundary_conditions.jl` ("a time-varying incident flux is sampled
at every evaluation") solves under $q_0(1+\sin2\pi t)$ and under $q_0$ and requires
the radiation entering at $t=0.25$ s to be twice the constant run's, to $10^{-12}$
(a flux frozen at its initial value would make the two runs identical, since
$\sin 0=\sin2\pi=0$).

### 18.2.4 Moving meshes: the Geometric Conservation Law and sections against their line

The single most decisive moving-mesh verification is the Geometric Conservation Law
(GCL, §11.5). A moving-mesh scheme that does not reproduce the swept cell volume
exactly injects *phantom* mass and energy sources proportional to the volume error;
over hundreds of stiff steps these can swamp the genuine reaction-driven mass loss.
Pyrolysis.jl satisfies it *geometrically*: the node positions are states
($dz_n/dt=w_n$) and every residual evaluation recomputes $V_i$ from them and the
cross section, so the volume the scheme uses is always the swept one and no
separately evolved volume can drift (§11.5.2). With the balance rows of a line this gives
$dV_i/dt=\theta_iV_i+\Gamma_i$ identically, with $\Gamma_i$ the sweep of the
correction; on a mesh of more dimensions that a closure moves, the cells' balances give
$dV_i/dt=\theta_iV_i$ (§11.3.5). Since the masses are the states, a uniform field with no
sources and no transport fluxes stays uniform.

V-MMS-02 asserts exactly that: a spatially uniform state with no reactions and
zero-flux boundaries, on a mesh compressed to 70 % of its thickness through a
`PrescribedCorrection` with the uniform-stretch velocity $w^*(z,t)=(\dot s/s)\,z$, must
stay uniform. The temperature drift is pinned at $10^{-10}$ K (observed exactly zero
at 20 cells) and the relative concentration drift at $10^{-12}$ (observed zero for the
solid and $1.5\times10^{-16}$ for the gas): the relative flux of the constant field must
balance the change of the cell volumes discretely. The node trajectories
$z_n(t)=z_n(0)\,s(t)$ are known exactly, so the top-cell-centre position doubles as a
check on the prescribed-motion path ($4\times10^{-7}$ relative at `reltol = 1e-8`).
The module tests repeat the free-stream check in both energy forms at fixed steps
(`test/kernels/test_relative_flux.jl`): exact to round-off on a planar line, and
convergent at the integrator's order on cylindrical and spherical lines, whose
volumes are not linear in the radii (§11.5.2). On meshes of more dimensions
`test/multid/test_motion.jl` holds the uniform state under a prescribed motion to the
integrator's order, on a planar mesh under a uniform stretch and on a distorted
meridian section with axis cells under a time-varying velocity, whose axis nodes stay
exactly on the axis (§11.5.2). V-MMS-03 then measures the observed
order of a smooth manufactured solution under prescribed mesh motion, and V-MMS-04
under reaction-driven motion, which closes the kinetics → strain rate → balance rows
→ geometry chain. A drift in V-MMS-02 is a moving-mesh transport defect that the
smooth-field order studies could hide inside their truncation error.

**On a moving meridian section** (V-MMS-07) the section of a solid cylinder from its axis,
1 cm in radius and 1 cm high, on $n\times n$ smoothly distorted quadrilaterals, moves over
5 s and is held at the end against manufactured fields of the temperature and of two
concentrations (`test/verification/exact/meridian_mms.jl`, self-tested), read at the
cells' centroids where they are then and weighted by their volumes of revolution then
(§18.1.3); the flux of the manufactured temperature enters through the side and the two
ends. Members a to d move the mesh by a prescribed velocity over two inert solids of
different density, specific heat and conductivity, at rest, so every inventory crosses the
faces at the mesh-relative velocity (§11.6.5). Members e and f move it with the solid under
the column closure (§11.3.5): a solid turns to gas, its strain rate is posed first, so that
the velocity along the columns is its integral in closed form, its concentration follows
from the kinetics, and nothing crosses a face.

- V-MMS-07a: uniform fields, the outline shrinking along $r$ and $z$ and the interior
  swirling. The relative fluxes of a uniform state balance the change of the cells' volumes
  on any mesh, so the errors are the time integration's: from 8 to 64 cells a side at most
  $3.4\times10^{-10}$ of each concentration and $2.1\times10^{-13}$ K in $L^2$ in either
  energy form, held within
  $10^{-5}$ (a hundred times `reltol`) and $10^{-10}$ K on every rung. No order shows this:
  a relative flux that breaks the balance at second order leaves the orders of b to d as
  they are.
- V-MMS-07b and c: fields of $(r,t)$ on a mesh moving along $z$ by an amount that varies in
  $r$ (b), and fields of $(z,t)$ on a mesh moving along $r$ with the outer radius (c). The
  fields do not vary along the motion, so the upwind value is the face's to second order.
  From 16 to 64 cells a side the temperature's $L^2$ error falls at orders 2.015 and 2.009
  (b) and 1.909 and 1.968 (c) and the concentrations' at 1.987 to 2.000, each held within
  $[1.9, 2.1]$; c's temperature from 8 to 16, at 1.742, is reported.
- V-MMS-07d: fields of $(r,z,t)$ under a's motion. The upwind value is first order along
  the motion, and so is the solution: the order approaches one from below and is 0.959 in
  the temperature and 0.945 and 0.944 in the concentrations from 32 to 64 cells a side,
  held there within $[0.9, 1.1]$ and reported on the coarser pairs.
- V-MMS-07e and f: the columns along the height (e) and along the radius (f). From 16 to 64
  cells a side the $L^2$ errors fall at 2.015 and 2.013 (e) and 1.980 and 1.992 (f) in the
  temperature and between 1.958 and 2.022 in the solid's and the gas's concentrations, held
  within $[1.9, 2.1]$; the maximum norms are reported, the solid's falling at 1.192 (e) and
  1.750 (f) from 32 to 64. The largest distance of a node from its exact trajectory, reported,
  falls from $3.6\times10^{-5}$ m at 8 cells a side to $4.6\times10^{-6}$ m at 64 in e, at
  order one, and from $1.3\times10^{-5}$ to $2.1\times10^{-7}$ m in f, at order two: along
  the height the velocities that the cells' balances leave free alternate from column to
  column, with an amplitude largest on the axis. The cells' volumes are held whatever that
  amplitude, and with them the order of the fields.
- V-MMS-07g: the order in time, d's fields on $8\times8$ rectangles that contract along $r$ and
  $z$, so that no face's relative velocity reverses (at a reversal the upwind side changes
  and the flux has a kink, which costs the order). Against fixed steps of 1/64 s the
  temperature converges at orders 4.985 and 4.993 over steps of 1/4, 1/8 and 1/16 s (5.062
  and 5.050 in the inventory form), held within $[4.5, 5.5]$; the integrator's order is 5.
- V-MMS-07h: a uniform state of a reacting solid under the column closure. Wood turns to
  15 % char and 85 % gas on $6\times6$ rectangles from 650 K, every side adiabatic, over 60 s, to
  half its volume, the columns along the height and then along the radius. At every accepted
  step the spread over the cells is at most $1.5\times10^{-11}$ K and $1.6\times10^{-13}$ of
  a concentration, held within $10^{-10}$ K and $10^{-12}$.

Assert mode holds the errors of b to f at 8 cells a side within three times their recorded
values, a's, g's and h's quantities within the bounds above, a's errors at 16, 32 and
64 cells a side within its bound, and the orders of the temperature's $L^2$ error in b to f
on the pairs named.

**Sections that shrink against their line** (V-CPL-07, V-CPL-08) close the same chain from
the kinetics to the geometry on a mesh of two dimensions. In V-CPL-07 a wood 10 mm thick
chars by one first-order reaction to a quarter of its mass, heated on one face by
50 kW m⁻² for 60 s while it reradiates and convects, its gas staying in its cell, and
shrinks as it chars. A section on which nothing varies along one axis, moved by the column
closure, is solved beside the moving line of the other axis, made by the same code from the
same node coordinates, 20 cells growing by 1.05 from the heated face: a planar box of four
columns 1 m wide (a) and a meridian section of two unequal rings, its columns along the axis
(b), against the planar line, and a meridian section of two rows, its columns along the
radius from the axis (c), against the cylindrical line. Members d and e put a's box and b's
section, and their line, under the lateral shrinkage law $A/A_0=1-0.3\,\bar\chi$ (§10.6),
under which the columns close up by the law's uniform stretch. The section's state holds
unknowns the line's does not, so each solve takes steps of its own and the two differ by the
integrators' errors: each difference is bounded from the tolerance. At `reltol` $10^{-6}$
and $10^{-8}$ the temperatures are held within $10^{-3}$ and $10^{-5}$ K (at most
$1.2\times10^{-4}$ and $1.6\times10^{-6}$ K in either energy form) and within $10^{-4}$ and
$10^{-6}$ the position of the heated face over the 10 mm, $A/A_0$ against the line's and
every node's stretch across the columns against $(A/A_0)^{1/2}$ (at most
$1.2\times10^{-8}$ and $1.7\times10^{-10}$); the columns agree with one another within
$10^{-10}$ K ($10^{-9}$ K in e) and their heated ends within $10^{-12}$ m at both.

V-CPL-08 is the 12 mm Douglas fir board of `examples/douglas_fir_deck.jl` over 600 s at
50 kW m⁻²: fourteen components, five pyrolysis steps, the two-way phase change of the bound
water, gas moved by lumped transfer and Darcy flow, and 7.22 mm of the 12 mm left at the end.
The slab is four columns of 20 cells, its sides adiabatic and sealed, under the column
closure, so every column is the line. It is solved twice against the one line, the wood
passing gas alike in every direction and with its grain along the slab's width, the material's
axes convected with the solid (§7.1.3). At `reltol` $10^{-8}$ and a pressure tolerance of
0.1 Pa the largest mass-loss rate lies within $3.8\times10^{-9}$ of the line's (held within
$10^{-6}$) and at the same output time, the back's temperature within $2.0\times10^{-6}$ K
(held within $10^{-5}$ K) and the thickness within $4.7\times10^{-10}$ of the 12 mm (held
within $10^{-6}$), in either energy form. The case runs in the full tier alone (§18.1.3).

### 18.2.5 Exact burnout through a deactivation event

Deactivation (§14.3) is a discrete event: cells whose reactive inventory falls below the
threshold $\varepsilon_m$ of their reference leave the system, their inventories
transferred to the live cell beneath. V-BO-04 checks it against an exact solution that
passes through the event. An adiabatic 10 mm slab at a uniform 600 K carries one
first-order reaction solid → gas with no heat of reaction, on
40 cells of a moving mesh. The temperature stays at $T_0$ exactly (no source, no
gradient), and at the concentration $\rho_s$ the volumetric rate $r = k\,\rho_s$ is
constant, so every cell loses the same fraction $r/\rho_s$ of its volume per unit
time. On a mesh that rides the solid the solid concentration stays at $\rho_s$ (the
shrinkage removes volume, not concentration) and the thickness is

$$
L(t)=L_0\exp\!\Big(-\frac{r\,t}{\rho_s}\Big).
$$

Every cell reaches the threshold at the same instant,
$t=\ln(1/\varepsilon_m)\,\rho_s/r$ (460.5 s at $\varepsilon_m=10^{-2}$), the worst case for
the event: every cell is in the near-threshold band when the first crosses, so the
whole column merges into the innermost cell in one invocation of 39 events, and that
survivor holds the column's mass (about $40\,\varepsilon_m$ of its own initial mass) at
$\rho_s$ and burns on at the exact rate. The QoIs require the thickness to follow the
exact law through the event within $10^{-6}$ relative (observed $8.9\times10^{-10}$ in
the temperature form, $8.0\times10^{-10}$ in the enthalpy form), the solid
concentration to stay at $\rho_s$ within $10^{-8}$, the temperature at $T_0$ within
$10^{-6}$ K, one invocation leaving one live cell, and the located event within
$10^{-6}$ of the exact crossing time (observed $1.9\times10^{-10}$). The case checks the event location
(§14.3.5), the conservative transfer (§14.3.3) and the restart after the event
together.

### 18.2.6 Gas transport on planar and meridian meshes

On a mesh of more than one dimension the gas kernel takes each side's
coefficients along the face normal from the material's axes and the frame at the face,
and evaluates the interface law of a line at every face (§9.6, §13.7.3); where the mesh
is aligned with the transport the two-point flux between the cell centres is the flux
along the normal, and on the rows a moving mesh tilts it leaves out a part of it
(§13.6.1). V-GT-10 to V-GT-12 compare the discretization's steady
state, found by Newton's iteration on the gas rows (`discrete_steady_gas`, §18.1.3),
with exact steady fields: the cell pressures at the centroids in the volume-weighted
$L^2$ norm (the volumes of revolution on a meridian section) and in $L^\infty$, and the
gas leaving through each open tag with its exact outflow. V-GT-13 compares boxes and
sections that move gas through a reacting solid with their line. V-GT-14 finds the steady
state on a slab whose mesh has shrunk with it and compares it with finite elements at twice
the mesh.

**Steady Darcy flow under a uniform source.** One ideal gas ($M=0.029$ kg mol⁻¹,
$\mu=2\times10^{-5}$ Pa s) is produced uniformly, at $S$, in the pores (porosity 0.5)
of an inert solid at 300 K and leaves by Darcy flow alone (the lumped law with no gas
transfer coefficient) through sides held at $P_0=10^5$ Pa, in direct contact with
reservoirs at the solid's temperature, so the body stays isothermal. Darcy's mass flux
is $-(M/2\mu RT)\,\boldsymbol\kappa\nabla u$ with $u=P^2$ and $\boldsymbol\kappa$ the
permeability tensor, so the steady mass balance
$-(M/2\mu RT)\,\nabla\cdot(\boldsymbol\kappa\nabla u)=S$ is linear in $u$. $S$ puts the
peak pressure at $1.001\,P_0$, 100 Pa above $P_0$, so that $P=\sqrt u$ is nearly linear
in $u$ and the pressure errors are those of the linear problem; the order does not
depend on that choice: `test/multid/test_darcy_order.jl` holds the $L^2$ and $L^\infty$
errors of the isotropic rectangle below between orders 1.9 and 2.1 from 8 to 16 cells
along $z$ at peak rises from $10^{-4}$ to $10^{-1}$ of $P_0$, in both energy forms, each
half cell carrying its gas at its mean pressure (§13.7.3;
`test/integration/test_darcy_order.jl` is the line's).

On a planar mesh (V-GT-10) the solid fills $[0,W]\times[0,H]$, $H=0.01$ m, 1 m deep, on
$2n\times n$ uniform cells of a fixed mesh; its permeability is given per material axis
(`PerAxis`), $\kappa_z=10^{-12}$ m² along the second and third axes and $\kappa_x$ along
the first. Members a ($\kappa_x/\kappa_z=1$, $W=2H$), b
($\kappa_x/\kappa_z=1000$, $W=2H\sqrt{1000}$) and c ($\kappa_x/\kappa_z=10$, $W=2H$) take the
grain along $x$ (`grain_along(1; radial = 2)`), seal the bottom and hold the other three
sides at $P_0$; the exact $u$ is the line's parabola across the rectangle less a remainder
summed in $\sin(n\pi x/W)\cosh(\gamma_nz)/\cosh(\gamma_nH)$ over odd $n$,
$\gamma_n=(n\pi/W)\sqrt{\kappa_x/\kappa_z}$ (`DarcyRectangle`,
`test/verification/exact/darcy_series.jl`, self-tested). Stretching b's width by the
square root of its ratio makes its solution a's in the stretched coordinate, and its
errors are a's to the printed digits: it shows that each axis's coefficient reaches the
faces it belongs to, and c what the mesh makes of an anisotropic field, whose layer under
the open top is $1/\gamma_1=0.2H$ thick. The $L^2$
errors fall at orders 1.996 and 1.999 in a and b on 16 → 32 → 64 cells along $z$ and at
1.989 and 1.997 in c on 32 → 64 → 128, the $L^\infty$ errors at 1.98 and 1.99, and at 1.95
and 1.98; the case holds order two in both norms on these pairs and reports c's pairs
from 8 cells, which do not resolve the layer. The outflows of a and b split evenly
between the top and the two sides by symmetry, and their errors, at most
$1.7\times10^{-12}$ relative, are round-off; c's converge at 1.65, 1.72, 1.77 and 1.80
from 8 to 128 cells, held between 1.6 and 2.1 on c's pairs and below two by the two corners where an open
side meets the open top, about which $u$ has an $r^2\ln r$ term. Member d takes
member c's ratio on $W=2H\sqrt{10}$ with the grain turned by $0.0833^\circ$ out of
the $x$ axis, which puts $\boldsymbol\kappa\hat{\mathbf n}$ $0.75^\circ$ off the normal on
the faces across $z$ and a tenth of that on the faces across $x$, inside the $1^\circ$
that `setup` accepts. Its exact field is a quadratic, $u=c_0-aX^2-bZ^2-cXZ$ with $X$ and
$Z$ from the centre and $S=(M/\mu RT)(\kappa_{xx}a+\kappa_{zz}b+\kappa_{xz}c)$
(`DarcyQuadratic`), held on all four sides at each face's centre. The two-point flux
leaves out the part of the flux carried by $\kappa_{xz}$, the tangential gradient
$\partial_xu$ through the bottom and the top and $\partial_zu$ through the sides, at every
resolution, so the error of each side's outflow stays at $9.45\times10^{-4}$ to
$9.48\times10^{-4}$ of it from 8 to 64 cells along $z$ (the case holds it within 2 % at
every rung) and the pressure errors approach a limit ($L^2$ 0.252, 0.0846, 0.0440 and
0.0344 Pa).

On a meridian section (V-GT-11) the solid fills the cylinder $r\le R$, $0\le z\le H$,
$R=H=0.01$ m, on $n\times n$ uniform rectangles of the section from the axis over the
full turn, fixed, its grain along the axis (`grain_along(2; radial = 1)`: $\kappa_0$
across the axis and $\kappa_z$ along it), its side held at $P_0$ and its bottom sealed. In
member a ($\kappa_z/\kappa_0=1000$) the top is sealed too, nothing flows along $z$, and the
exact $u=P_0^2+S(R^2-r^2)\,\mu RT/(2M\kappa_0)$ does not hold the axial permeability, a
thousand times the radial, which must not enter; in b ($\kappa_z/\kappa_0=1$) and c
($\kappa_z/\kappa_0=10$) the top is held at $P_0$ and $u$ is the radial parabola less a
Fourier–Bessel remainder in $J_0$
(`DarcyCylinder`). The $L^2$ errors fall at orders 2.000 and 2.000 (a) and 1.991 and 1.997
(b) on 16 → 32 → 64 cells a side and at 1.986 on 32 → 64 (c, whose layer along the open
side, $0.2R$ thick, its coarser pairs do not resolve), the $L^\infty$ errors at 2.000 and
2.000, 1.96 and 1.98, and 1.91, each held within $[1.9, 2.1]$. All of a's gas leaves
through the side, to round-off ($5.2\times10^{-12}$ at most); the outflows of b and c
converge at 1.88 and 1.94, and at 1.74, held below two by the corner where the open side
meets the open top; the faces on the axis carry no gas at all.

On every rung of both cases the outflows sum to the source within $10^{-9}$ relative
(at most $5.2\times10^{-12}$) and every cell's pressure lies above $P_0$. Assert mode
holds each member's quantities at its CI rung (16 cells along $z$ or a side in
V-GT-10a, b and V-GT-11a, b, 32 in the others) and checks the $L^2$ pair from 16 to 32
within $[1.9, 2.1]$ in V-GT-10a, b and V-GT-11a, b and from 32 to 64 in V-GT-10c and
V-GT-11c; V-GT-10d has no spot check. V-GT-10a and V-GT-11b at 16 cells are also
integrated through `solve` from $P_0$ to
0.2 s, twenty times the pressure's diffusion time $H^2\mu\phi/(\kappa P_0)$ at the
isotropic $\kappa=10^{-12}$ m², at
`reltol` $10^{-9}$: their pressures lie within $8.8\times10^{-13}$ and
$7.3\times10^{-13}$ of the rise of the Newton iteration's, their outflows as
`get_boundary_exchange` reports them within $1.8\times10^{-12}$ and $1.6\times10^{-12}$
(each held within $10^{-8}$), and the gas's species ledger closes to at most
$1.4\times10^{-8}$ of the gas produced (held within $10^{-6}$ in the enthalpy form;
§18.4.1). These solves stand in the members' notes and in their ladder QoI files, the
pages' tables holding the finest rung. The convergence figure of each member fits an
order to every column of its ladder: for the outflows of V-GT-10a, b and V-GT-11a, whose
errors are round-off, the fitted figure is no order.

**Across an oblique stream** (V-GT-12). Two ideal gases A and B of equal properties flow
by Darcy's law alone through the pores of the inert solid of V-GT-10, isotropic, filling
the square $[0,L]^2$, $L=0.01$ m, on $n\times n$ uniform cells. Every side opens to a
reservoir in direct contact whose pressure is held at each face's centre at $\sqrt u$,
$u=u_0-G(x+z)$, $u_0=(1.01\,P_0)^2$, $G=(u_0-P_0^2)/2L$: $u$ is linear, so the steady
flow is uniform along the diagonal and the two-point Darcy flux holds it exactly (on 16
cells a side every cell pressure is $\sqrt u$ at its centroid to $6\times10^{-11}$ Pa).
A enters through the left side and B through the bottom; in the exact steady field the
front between them is the sharp diagonal $z=x$ and A leaves through the top alone. With
no gas transfer coefficient nothing mixes the gases but the discretization: the
composition at a face is the upwind cell's (§9.7.2), which mixes A into B across the
stream over a layer some $\sqrt{hL}$ wide, $h=L/n$. The share of the A leaving the square
that leaves through the right side, zero for the sharp front, is 0.140, 0.0994, 0.0704 and
0.0498 from 16 to 128 cells a side, falling at orders 0.494, 0.497 and 0.499, held within
$[0.4, 0.6]$; the volume-weighted $L^1$ error of A's mole fraction against the cell
averages of the sharp front falls at orders 0.33, 0.39 and 0.42, approaching one half
from below and held on 64 → 128 only. At an order of one half the share falls by 29 % of
itself at each refinement (4.1, 2.9 and 2.1 points of A's outflow), so its change between
a mesh and its refinement stays above 2 % of itself at every size: that change is
reported, not held. On the finer meshes the pressures depart from the uniform flow's by up
to 0.13 Pa, $1.3\times10^{-4}$ of the rise, where one gas's partial pressure falls below
its share of the pressure tolerance, on which budget the derived state guards its mass
(§9.10.2); this moves the share by $3\times10^{-5}$ of itself. On every mesh each gas's
outflow balances its inflow within $10^{-9}$.

**Boxes and meridian sections against their line** (V-GT-13). A wood ($\rho=500$ kg m⁻³
of a skeleton of 1500 kg m⁻³) pyrolyses into a char and a gas, its pores starting full of
air at 1.01 times the pressure of the air outside; one face is heated by 50 kW m⁻² while it
reradiates, convects and exchanges gas with that air through the analogy film, and every
other face is adiabatic and sealed. The gas moves under the lumped law with a transfer
coefficient alone (member a), with Darcy flow (b, d, e) or under the dusty-gas law (c). The
line has 20 equal cells over 10 mm, and the section's nodes along it are the line's to the
last bit: two columns 1 m wide (a to c); two rows 1 m high of a meridian section heated on
its outer face, its axis the back, against the cylindrical line (d); two rings about the
axis, of radii 0.3 and 0.5 m, against the planar line (e). No gas or heat crosses the faces
between the copies, so each copy is the line. Both solves start with a 0.1 s step and run
to 30 s at `reltol` $10^{-6}$, and are compared every 3 s. Under the lumped law, with or
without Darcy flow, the case holds the two solves to the same accepted and rejected steps,
their temperatures within $10^{-8}$ K and the outward mass flux through the heated face
and the peak pore pressure within $10^{-8}$ of the line's largest. The dusty-gas law's
interface solve stops at a tolerance (§9.8), so c is held to the integrator's tolerance:
its temperatures within $10^{-6}$ of the line's largest, its flux and pressure within
$10^{-5}$, each component's mass per copy within $10^{-4}$ of the line's largest of it,
and its accepted steps within 5 %. In both energy forms every member, c included, takes
the same accepted and rejected steps as its line; the temperatures agree within
$3.5\times10^{-10}$ K in a, b, d and e and within $1.1\times10^{-12}$ of the line's largest
in c, and the flux and the pressure within $8.3\times10^{-11}$ of the line's largest. The
pores start above the outside pressure because at that pressure the start is a
knife-edge: the last bit of the cell under the heated face decides the sign of the first
pressure difference there, and with it the first steps. The test suite holds the same
identities row by row and after integration, under the material's frames and on boxes of
hexahedra as well (`test/multid/test_reduction.jl`, §18.9.2). On a mesh that shrinks with
its solid V-CPL-08 holds a slab that dries, chars and moves gas to its line (§18.2.4).

**Through a slab shrunk with its grain along the mesh lines** (V-GT-14). The grain of a
solid turns with the rows of the mesh that moves with it, and on a tilted row the two-point
flux leaves out what a pressure gradient along the face drives (§13.6.1): the case measures
what that costs. One ideal gas ($M=0.029$ kg mol⁻¹, $\mu=2\times10^{-5}$ Pa s) is produced
in the pores of an inert solid at 300 K, a slab $W=0.10$ m long and $H=0.02$ m thick, and
leaves by Darcy flow alone into air at $P_0=101325$ Pa in direct contact, the bottom sealed.
The permeability is $10^{-13}$ m² across the grain and $\mathcal R$ times that along
it, and the grain lies along $x$ before the slab shrinks. The mesh of $200\times40$ cells is
set up on the rectangle under the column closure, and its nodes are then placed where a
shrinkage along $z$ leaves them, $(X,Z)\mapsto(X,Z\,h(X))$:

| Member | Ends | Top | Source | $\mathcal R$ | $h(X)$ |
|---|---|---|---|---|---|
| V-GT-14a | sealed | open | uniform | $10^2$, $10^3$, $10^4$ | $1-b\sin(\pi X/W)$, $b=0.3$ and $0.5$ |
| V-GT-14b | sealed | open | proportional to $1+\cos(\pi X/W)$ | as a | as a |
| V-GT-14c | open | open | uniform | as a | as a |
| V-GT-14d | open | open | as b | as a | as a |
| V-GT-14e | sealed | open | a's and b's | 0.1 | $1-b\sin(\pi X/W)$, $b=0.0476$ |
| V-GT-14f | open | sealed | uniform | $10^2$ | 1 and 0.9964 on alternate lines of nodes |

The rows of a to d are tilted by up to 10.7° ($b=0.3$) and 17.4° ($b=0.5$). Those of e, whose
grain is the direction that conducts least, are tilted by up to 1.71°, where the dropped share
$\eta_{\text{dr}}$ is 0.298, just under the 0.3 at which a solve ends. Those of f zigzag from one
column to the next, the top row by slopes of ±0.144: their alternation is 0.144, and a solve
ends at 0.2 (§13.6.1). The steady state of the gas is found on the placed mesh
(`discrete_steady_gas`). With the grain along $(1,Z\,h'(X))$, $u=P^2$ obeys the linear
equation above under the permeability tensor turned with it, and the reference is its
bilinear finite-element solution on $400\times80$ elements, the tensor formed at each Gauss
point from the exact $h$ and $h'$ (`test/verification/exact/darcy_fe.jl`, self-tested);
no relative error depends on the strength of the source.

The peak of $P^2-P_0^2$ is off by at most 0.141 % (a), 0.140 % (b), 0.213 % (c) and 0.190 %
(d) over the six flows of each member, held within 0.3 %; the largest of a and b, at
$\mathcal R=10^4$, falls to 0.04 % against $800\times160$ elements, so most of it is the reference's
own. The share of the outflow that leaves through the left half of the top is off by at most
0.110 percentage points in a and b, held within 0.25, and the share through a quarter of the
top by at most 0.349, reported. With open ends the left half's share is off by up to 0.210 (c)
and 0.375 points (d) and an end's by up to 0.329 (d), all at $\mathcal R=10^4$, where the top drains a
layer $W/(\pi\sqrt{\mathcal R})=0.3$ mm thick, about one cell: these are reported and held to nothing.
The peak is off by +1.31 and +1.57 % in e under its two sources and by −1.45 % in f, each held
within 5 %. On every flow the outflow balances the source within $10^{-9}$ (at most
$5.3\times10^{-14}$) and no cell's pressure lies below $P_0$. The figures are those of one mesh,
the case's only rung, and are the same in both energy forms.

Each bound is that of its own flows, and neither they nor the two limits at which a solve ends
bound the error on tilted rows in general. A flow solved with e's, reported and held to nothing,
shows it: $\mathcal R=10$, sealed ends, all of the gas from the slab's top fifth, and rows shaped by two
periods of a cosine, $h=1-0.35\,(1-\cos(4\pi X/W))$, whose slope reaches 0.88 (41°). Its dropped
share is 0.087 and its rows do not alternate, inside both limits, and its peak is off by +5.16 %.

---

## 18.3 Jacobian verification

### 18.3.1 Why and against what

Every integrator policy linearizes the system with the Jacobian
$J=\partial\boldsymbol f/\partial\boldsymbol u$ through the matrix
$W=J-\mathsf M/(\gamma_\mathrm{RK}\Delta t)$ (§15.5.2). The default, `Rodas5P`, is a
Rosenbrock method: each stage solves one linear system with $W$, with no Newton
iteration, and the method's order conditions are built on the Jacobian of the
right-hand side, so an inexact $J$ lowers the accuracy of the step and corrupts its
embedded error estimate. The Newton-based policies (`fbdf_policy`,
`kencarp4_policy`) iterate on $W$: a wrong $J$ leaves the fixed point of the Newton
iteration unchanged, so a converged step still solves the discrete equations, but it
degrades or destroys convergence, inflating step rejections and, at worst, stalling
the solve on an Arrhenius transient. Under either kind a Jacobian entry missing from
the sparsity pattern is silently dropped.

The Jacobian is colored sparse forward-mode automatic differentiation of the whole
residual on a pattern built from the mesh connectivity (§15.6–§15.10). The reference
against which "true" is defined is `dense_jacobian(def, ws, u, t)`
(`src/ColoredJacobian/oracle.jl`): every column of the same `residual!` the
integrator evaluates, differentiated by forward mode without the pattern or the
coloring. It is correct by construction and slow. Verification compares the two,
and the reference itself is compared with central differences, an oracle
independent of automatic differentiation.

### 18.3.2 The comparison functions

Three functions of `Pyrolysis.Internal` (from `ColoredJacobian`) carry the check:

- `dense_jacobian(def, ws, u, t) -> Matrix{Float64}`, the reference;
- `missing_entries(J_ref, pattern) -> Vector{Tuple{Int,Int}}`, the nonzero entries
  of the reference that the pattern does not contain, empty when the pattern
  contains it;
- `compare_entries(J, J_ref; rtol = 1e-12, atol = 0.0)
  -> (passed, max_abs_dev, worst_ratio, worst_index)`, the per-entry comparison.

### 18.3.3 The per-entry criterion and the containment tests

`compare_entries` requires, for every entry,

$$
|\Delta J_{ij}|\;\le\;\texttt{atol}+\texttt{rtol}\cdot
\max\big(|J^{\rm ref}_{ij}|,\ \max\nolimits_{j'}|J^{\rm ref}_{ij'}|\big).
$$

The row-magnitude floor keeps honest round-off at a structural zero of a stiff row
from failing (a $10^{-9}$ residue in a $10^6$-scale Arrhenius row passes), while a
wholly missing block in a small-magnitude row (a velocity row lies many orders of
magnitude below a mass row) is measured against its own row's scale and fails
regardless of the problem's size. A global normalization by $\max|J^{\rm ref}|$
would make pass and fail scale-dependent: a small-magnitude row could lose an entire
block behind the Arrhenius rows. An entry of either matrix that is not finite fails
the comparison, whatever the bound, and is named as the worst. `test/jacobian/test_pattern.jl` checks the
criterion's behaviour on a stiff row above a small one.

There is one Jacobian and one regime: the colored Jacobian must contain every nonzero
of the reference and equal it per entry at `rtol = 1e-12`. The containment tests
(`test/jacobian/test_containment.jl`; §15.12) require, at every state they visit, a
finite residual and reference, an empty `missing_entries`, a colored Jacobian with
the pattern's structure, and that agreement. They cover fixed and moving columns of a
PMMA-like and a permeable wood-like material, without radiation, with surface
absorption and with radiative transfer, with wall and pressure-driven lumped transport, in
both energy forms and at 6 and 8 cells; at the set-up state, at uniform hot, hot and
gas-heavy, partially decomposed and mixed reacting states, and at trial states
outside the physical domain (perturbed, zero and negated states); the chain-rule
regimes of the smooth temperature gates within a kelvin of both edges, of a gas heat
capacity that depends on temperature, of the gas viscosity of a hot Darcy column, of
permeability mixing, of a single cell and of 200 cells; the cross section's
back-reaction under a lateral-shrinkage law; cylindrical and spherical meshes; a
prescribed mesh velocity; the states after `deactivate!` with in-depth radiation; the
boundary mass flux on the energy row; and a surface absorptivity and an emissivity
that depend on temperature. The dense reference equals central differences to
$10^{-6}$ per entry with the same row floor (the testset "the dense Jacobian equals
central differences"). Each kernel's tests repeat the containment check for its own
physics (`test/kernels/test_gas_transport.jl`, `test_radiative_transfer.jl`,
`test_relative_flux.jl`; `test/jacobian/test_radiative_containment.jl`); on meshes of more
dimensions `test/multid/test_gas.jl` repeats it on six decks that move gas (an open-sided
box, the same box sheared by 0.5°, a meridian section from the axis, a box of hexahedra,
and the open-sided box and an annulus of a wood whose conductivity, permeability and
transfer coefficient are given per material axis) under the three transport laws in both
energy forms, at the start, at reacting and hot states and at trial states that move gas
(negative gas inventories beside positive solids, near vacuum, a cell beside an open face
emptied), and requires the pattern of reach 1, with conduction and the thermal boundary in
their two-point forms, on the decks aligned with the transport and the pattern of reach 2
on the sheared box (§15.10). `test/assembly/test_residual_jacobian.jl` checks the
assembled residual and Jacobian on a stretched mesh under closed-form, convective and
combined boundary conditions, on and off the physical states. A residual and a
colored Jacobian allocate nothing after warm-up (`test/jacobian/test_allocations.jl`),
and JET's `@test_call` analyses both entry points at the concrete types `setup` builds
(`test/type_analysis/`).

### 18.3.4 Checking a user's problem

No solve option compares Jacobians; the same functions check any problem from a
script, at any state, through `setup` and `integrate`:

```julia
using Pyrolysis
using Pyrolysis.Internal: jac_prototype, jacobian!, dense_jacobian, missing_entries,
    compare_entries

# A charring slab on a moving mesh, integrated to a reacting state.
virgin = SolidComponent(:virgin, ρ = 1190.0, φ=.3, c = 1500.0, k = 0.2, λ = 1e-6)
char = SolidComponent(:char, ρ = 200.0, φ=.3, c = 1200.0, k = 0.1, λ = 1e-6)
gas = GaseousComponent(:gas, M = 0.1, c = 1500.0, k = 0.02,)
rxn = Reaction(:decomp, 1 => (2, 3); A = 1e13, E = 1.88e5, h = 8.7e5, yields = (0.2, 0.8))
material = Material(name = :slab, components = (virgin, char, gas), reactions = (rxn,))
problem = PyrolysisProblem(
    mesh = uniform_mesh(5e-3, 20),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),
            bottom = AdiabaticBC(),
        ),
        mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
    ),
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1190.0, z -> 0.0, z -> 0.0],
    tspan = (0.0, 120.0),
    output_times = [0.0, 60.0, 120.0],
)

cp = setup(problem; use_ale = true)
sol = integrate(cp)
u, t = sol.raw_solution.u[end], sol.t[end]           # the state the solve ended on

J = jac_prototype(cp.jacobian)                       # the colored Jacobian's sparse matrix
jacobian!(J, cp.jacobian, u, t)
J_ref = dense_jacobian(cp.def, cp.ws, u, t)          # dense forward-mode reference
println(sol.retcode, ", ", size(J_ref), ", ", count(!iszero, J_ref), " nonzero reference entries")
println(isempty(missing_entries(J_ref, cp.jacobian.pattern)))
println(compare_entries(Matrix(J), J_ref; rtol = 1e-12))
```

prints

```
Success, (122, 122), 888 nonzero reference entries
true
(passed = true, max_abs_dev = 0.0, worst_ratio = 0.0, worst_index = (1, 1))
```

The colored Jacobian evaluates the residual on dual numbers in batches of its color
count and the reference in batches of the same width, so the two agree to the last
bit here. The dense reference costs one residual evaluation per batch of columns, so
it is for checks, not for production.

### 18.3.5 Deactivated states

Deactivation (§14.3) keeps the state's size and turns the rows of the dead cells and
nodes into identity rows, so the colored Jacobian is the one the integrator uses
through burnout and the containment check covers it.
`test/deactivation/test_deactivation.jl` ("masked rows are identity rows and the live
block is the compacted problem's") builds a six-cell problem and a problem of only its
live cells, on fixed and moving meshes, under in-depth radiation, gas transport
with a surface balance, and a lateral-shrinkage law, in both energy forms, with one and
two dead cells, at the set-up state and a perturbed one. It requires the live rows'
residual to equal the compacted problem's to $10^{-11}$ of the magnitude of their
terms; the live block of the dense Jacobian to equal the compacted problem's per entry
to $10^{-11}$, with no live row reading a dead unknown; every dead differential row to
be zero with a zero derivative and every dead algebraic row to equal its unknown, an
identity row; and the colored Jacobian to equal the dense reference to $10^{-12}$.
`test/jacobian/test_containment.jl` repeats the containment check after `deactivate!`
under in-depth radiation.

---

## 18.4 Conservation-based verification

The ledgers of §16 serve as verification: the module tests and the burnout cases
drive them per accepted step, and any solve can carry them
(`callback = ConservationRecorder()`, then `conservation_audit(sol, rec)`; without a
recorder the audit integrates the saved series by the trapezoid, §16.8). The checks
divide into those that must close by construction (a failure is a bug) and those that
quantify an approximation (a large value is a regime warning, not a bug).

### 18.4.1 Mass ledger

The component masses are the states and every face flux is scattered antisymmetrically
(§13.3.3), so the live mass changes only by the outflow through the live boundary faces
and by the masses deactivation removes (§16.3). The recorder integrates the outflow over
each accepted step, up to an event that ends a step early, by the integrator's own
quadrature over the step's stages in the inventory form under KenCarp4 and Rodas5P and by
three-point Gauss–Legendre quadrature on the step's interpolant otherwise (§16.5.3), and
the audit writes the defect

$$
d_m=\big[m_\text{live}(t_1)-m_\text{live}(t_0)\big]+\int_{t_0}^{t_1}\dot m_\text{out}\,dt+\sum_em^\text{lost}_e ,
$$

which closes to the residual of the stage solves under the stage quadrature (round-off
under Rodas5P) and to the integrator's tolerance otherwise; a defect above that, or one
that does not fall with the tolerance, is a flux-assembly or event bookkeeping bug. The
module tests (`test/outputs/test_conservation.jl`) assert at `abstol = 1e-8`,
`reltol = 1e-6` a mass defect of at most $10^{-8}$ of the inventory on a gasifying
column; across deactivation events on fixed and moving meshes, in the temperature form a
fall by more than tenfold from `reltol = 1e-6` to `1e-8` and in the inventory form a
relative defect of at most $10^{-12}$ at both; and on a venting column whose cross
section shrinks a relative defect of at most $10^{-7}$ with the outflow integrated at
the current face area (§16.5.4). The burnout cases carry their own per-step ledger of
the same construction (the live mass drop against the integrated outflow and the vented
mass): V-BO-01 and its variants require it within $3\times10^{-5}$ (it closes to at most
$5.2\times10^{-7}$ in the temperature form and $3.2\times10^{-6}$ in the enthalpy form
on the moving-mesh cases at their CI resolution), and V-BO-02 within $3\times10^{-4}$,
since each deactivation on a fixed mesh leaves a gas transient (observed
$6.1\times10^{-5}$ at 60 cells, $1.9\times10^{-8}$ at `reltol = 1e-8`). V-GT-01 asserts
total-mass conservation of a diffusing gas pulse in a sealed column, and V-CPL-03
total-mass conservation in every shrink/swell permutation, the sealed char-and-gas
column among them. On an open-sided box of a reacting wood whose gas leaves through its
top and both sides, the recorder closes the mass, the energy and each gas's ledger in the
inventory form within $10^{-6}$ under each of the three transport laws (measured at most
$4.9\times10^{-13}$; `test/outputs/test_conservation.jl`, skipped under
`PYROLYSIS_TEST_FAST=1`). The total mass
ledger books what crosses the faces and what deactivation takes out, so a mass source
given to a solve from outside (`VolumetricSources`, the verification hook) stands in its
defect; `gas_species_audit` books a gas source as the gas's production and closes it.
V-GT-10a and V-GT-11b, whose gas such a source produces, therefore read the gas's species
ledger, closed within $10^{-6}$ of the gas produced in the enthalpy form (§18.2.6).

### 18.4.2 Energy ledger

The energy ledger balances the live sensible-enthalpy inventory
$H_\text{live}=\sum_i\sum_jm_{j,i}h_j(T_i)$ (the extended caloric relation, §16.4)
against the enthalpy rate read from the energy rows (the boundary energy fluxes of the
live boundary faces, the reaction heat, the absorbed radiation and the formation terms)
and against what the deactivation events remove (§16.5, §16.7). It closes **exactly in
both energy forms**: in the enthalpy form $H_\text{live}-\int\dot H_\text{in}\,dt$ is a
linear invariant of the semi-discrete system, which a fixed-step solve closes to
round-off (at most $10^{-13}$ of the integrated rate in
`test/outputs/test_energy_ledger.jl`); in the temperature form the closure converges at
the integrator's order under fixed-step refinement (§16.5.2). With the recorder, the module tests assert a relative energy defect of
at most $10^{-6}$ in both energy forms on a gasifying column whose escaping gas carries
its enthalpy out, and at the tighter tolerance across deactivation events; in the
inventory form, where the recorder takes the integrator's stage quadrature, at most
$10^{-12}$ across deactivation events and $10^{-11}$ on a sealed wet slab, at each
tolerance tested (§16.5.4). A defect that does not fall with the tolerance, or one above the
residual of the stage solves, is a bookkeeping bug.

**The boundary flux.** The ledger's boundary term is the energy flux of the live
boundary faces: reservoir-control-surface heat minus the signed donor-enthalpy sum (§9.5). The ledger *audits
bookkeeping, not double counting*: it reads the same kernel contributions the residual
assembles, so if the residual counted a mechanism twice the ledger would still close.
Detecting a double count requires an *independent* check (§18.4.3).

### 18.4.3 Independent checks of the gas-enthalpy coupling

The gas enthalpy is carried by the face energy flux: on an interior face the
gas-transport kernel adds $\sum_jJ_{j,f}h_j(T_f)$ at the distance-weighted face
temperature, with the conduction of §7.4.2 where the gas flux outweighs conduction,
on a boundary face the thermal boundary kernel adds the enthalpy of the
outward fluxes at the surface temperature and inward fluxes at their specified
incoming temperatures. Thermal-film heat is converted to the reservoir
control surface (§9.5). An additional outgoing surface term
$\sum_g\dot m_g\,\Delta h_g(T_s,T_\infty)$ added on top would count the escaping
enthalpy twice, and the ledger of §18.4.2 would record both and still close. The
coupling is therefore pinned by checks built independently of the residual:

- **The energy row term by term** (`test/outputs/test_energy_ledger.jl`, "energy row
  term by term against the ledger"): in both energy forms, with wall and pressure-driven lumped
  transport, on uniform and stretched meshes, every face energy flux equals the
  conduction (Fourier between cells with the distance-weighted harmonic-mean
  conductivity; the condition's conducted flux on the boundary) plus the enthalpy its
  mass fluxes carry at the face temperature (the column's faces are resolved, so they
  add no conduction), to $10^{-12}$ relative, and every cell's
  energy row equals the sum of its conduction, carried, source and formation terms to
  $10^{-11}$ of their scale. The carried term is not small and the surface temperature
  departs from the cell temperature by more than 1 K, so an omission, a double count or
  enthalpy taken at the cell temperature would show. On a box of unequal cells whose
  temperature is linear in position, the gas moving below the upwinding switch's
  threshold, the gas kernel's energy flux through each of the 31 interior faces equals
  $\sum_jF_{j,f}h_j(T(\mathbf x_f))$, the field's temperature at the face centre, to $10^{-12}$
  relative under each of the three transport laws (`test/multid/test_gas.jl`, "the gas
  carries its enthalpies at the temperature of the face's centre").
- **Prescribed-heat independence**
  (`test/boundary_conditions/test_boundary_temperature.jl`, "Outward gas flux enters
  only through blowing"): under a prescribed flux, the solved surface temperature and
  the conducted flux are identical with and without a gas flux across the face.
- **Isothermal transport** (`test/kernels/test_gas_transport.jl`, "gas enthalpy at a
  uniform temperature: no transport heating"): two gases moving through an isothermal
  column under both transport laws leave every temperature at rest in both energy forms.
  On a box of unequal cells whose four sides exchange gas at its temperature under four
  kinds of condition and four pressures, so that the gas crosses the mesh obliquely, the
  temperature rate of every energy row is at most $10^{-12}$ of the rate the advected
  enthalpy alone would give, under the three transport laws in both energy forms
  (`test/multid/test_gas.jl`, "gas carried at one temperature leaves every cell's
  temperature unchanged").
- **No extremum at an unresolved front** (`test/kernels/test_gas_transport.jl`, "gas
  enthalpy at a plateau edge: no extremum"): at a cell Péclet number of 45 gas leaving a
  hot plateau for a colder cell leaves the plateau at its temperature, in both flow
  directions and both energy forms, and over a solve no temperature leaves its initial
  range.
- **An exact solution that would see a spurious term.** V-CPL-02 sets the gas heat
  capacity equal to the solid's, which makes the Landau travelling-wave identity
  $v=v_{ss}(T_s)$ exact for a steady wave with stationary virgin material in
  the far field and steady gas holdup. A cold reaction gate, the domain length
  and the measurement window establish these prerequisites. A spurious advection of the temperature at
  the mesh velocity on a mesh that rides the collapsing solid would break it by about
  $c\,(T_s-\bar T_\text{form})\approx R T_s^2c/E$ per kilogram, a few percent, and the
  case pins the identity at $2.1\times10^{-3}$ and reports mesh refinement.

---

## 18.5 Convergence studies

A scheme can be conservative and have a correct Jacobian yet still be *under-resolved*.
Convergence studies confirm that the discretization error shrinks at the designed rate
as the mesh, the time step or the integrator tolerance is refined, and they let the user
pick a resolution that is converged for the quantity of interest (QoI) at acceptable
cost.

### 18.5.1 Spatial convergence (uniform and stretched)

The cell-centered finite-volume scheme of §13 is second-order accurate in space for
smooth solutions: the two-point face gradient and the harmonic-mean face coefficient
are $O(\Delta z^2)$ on a uniform mesh, and the distance-weighted forms keep second order
on smoothly stretched meshes (§13.6). The verification suite asserts the orders against
exact solutions where it can: expected order 2 (each observed order above 1.5 and their
mean above 1.8) for V-HC-01, 02c, 03 and 05, V-GT-01, V-CPL-04 and V-MMS-01 and 03,
above 1.7 with a mean above 1.9 for V-MMS-04, and above 1.8 for the radiative transfer
of V-RAD-07 and V-MMS-05, with means above 1.8 and 1.85; V-HC-01 observes 1.991 and
1.998. On a planar mesh the cases bound the order from both sides (`max_order`):
V-HC-06a and V-MMS-06 assert their $L^2$ pair (10 to 20 cells along $z$; 16 to 32
cells a side) within $[1.9, 2.1]$, and their report
ladders observe 2.0015, 2.0004 and 2.0001 (V-HC-06a, 10 to 80 cells along $z$), 2.0023,
2.0006 and 2.0001 (V-HC-06b) and 1.738, 1.913 and 1.978 (V-MMS-06, 8 to 64 cells a
side, the first pair reported; §18.2). On a meridian section and on a polar mesh V-HC-08 and V-HC-09 do the same
(V-HC-09f on the difference of the annulus from the line), their report ladders
observing rates between 1.96 and 2.04 (V-HC-08, both norms, three times) and, from 16
to 64 rings, between 1.92 and 2.00 (V-HC-09), the maximum norm beside the small hole of
V-HC-09b excepted (§18.2.1); V-HC-10 is an identity, not an order. Under an
orientation V-HC-11a, b and e, V-HC-11f and V-HC-12 assert their pair from 16 to 32
(the $L^2$ error; the ring–line difference in V-HC-11f) within $[1.9, 2.1]$, while
V-HC-11c, d and V-HC-13 assert their quantities at the CI rung alone. On the pairs
these cases hold, their report ladders observe $L^2$ rates between 1.908 and 2.009
and the ring–line difference of V-HC-11f 1.985, 1.996 and 1.999; the maximum norm,
whose largest error sits beside held faces that carry a cross part (V-HC-11c, d and
e, V-HC-13) or in the outer ring of a strongly curved field (V-HC-11b), reaches the
band on each of these cases' finest pair only (§18.2.1). On a moving meridian section
V-MMS-07 asserts the temperature's $L^2$ order within $[1.9, 2.1]$ on its pairs from 16 to
64 cells a side where nothing varies along a prescribed motion (b, c) and where the column
closure moves the mesh with the solid (e, f), observing 1.909 to 2.015, and within
$[0.9, 1.1]$ from 32 to 64 where the fields vary along a prescribed motion (d, observing
0.959), the relative flux being first-order upwind (§11.6.5, §18.2.4). V-CPL-07 and V-CPL-08
are identities with the line, and V-GT-14 runs on one mesh.
V-GT-02 expects second order (observed 2.002 and 2.003): one gas carries no
composition gradient, and the Darcy flux of each half cell at its mean pressure is second
order (§13.7.3, §18.7.3). On a planar mesh and on a meridian section the steady Darcy
cases V-GT-10a–c and V-GT-11 hold the pressure's order two in both norms on their pairs
(§18.2.6), their report ladders observing $L^2$ rates between 1.986 and 2.000 and
$L^\infty$ rates between 1.91 and 2.000 there, and assert mode checks their $L^2$ pair
from 16 to 32 cells (32 to 64 in V-GT-10c and V-GT-11c) within $[1.9, 2.1]$; the order
holds at peak rises up to a tenth of the ambient pressure
(`test/multid/test_darcy_order.jl`). V-GT-10d, whose two-point flux leaves out a part of
the flux at every resolution, has no order, and V-GT-12 measures the upwind composition
across an oblique stream, the share of a species carried to the wrong side converging at
0.494, 0.497 and 0.499, the order one half of a layer $\sqrt{hL}$ wide (§18.7.3). The
boundary faces are first-order
(§13.12); the manufactured-solution cases on a line impose fluxes there so that they do
not cap the observed order.

With an exact solution unavailable, the finest mesh is the reference
(Richardson-style self-convergence): `examples/convergence_douglas_fir.jl` solves the
Douglas-fir cone case of §18.6.2 on 480, 240, 120, 60, 30 and 15 uniform cells (finest
first, the reference) at `abstol = 1e-9`, `reltol = 1e-7`, and reports per-QoI relative
errors

$$
\Delta f(n)=\frac{|f(n)-f_\mathrm{ref}|}{|f_\mathrm{ref}|}\times100\%
$$

for the scalar QoIs (peak mass-loss rate and its time, the time to ignition, the total
mass loss, the peak surface and back-face temperatures) and curve-level $L_2$ relative
errors

$$
\frac{\lVert f(n)-f_\mathrm{ref}\rVert_2}{\lVert f_\mathrm{ref}\rVert_2}\times100\%
$$

for the mass-loss rate, the surface temperature and the back-face temperature
histories. Plotting $\Delta f$ against the cell count on log–log axes recovers the slope
$-p$; a slope near $-2$ confirms second-order convergence, a shallower slope flags a
first-order contribution (the upwind composition Darcy flow carries, a surface-absorbed
flux resolved by the boundary half-cell).

Stretched and graded meshes (`stretched_mesh`, `line_mesh`, §13.9)
put the resolution where the steep thermal and reaction fronts live. V-CPL-01 runs the
Stefan problem on a mesh stretched toward the cold wall (about 14 μm at the wall), the
energy-row test runs on stretched meshes (§18.4.3), the relative fluxes converge above
order 1.5 on cells alternating between $h$ and $2h$ (`test/kernels/test_relative_flux.jl`),
and V-BO-06 burns the V-BO-01 layer on a mesh graded threefold toward the surface under
V-BO-01's requirements. An incorrect non-uniform treatment shows up as a loss of order on
the stretched run that is absent on the uniform one.

### 18.5.2 Temporal convergence

The default integrator `Rodas5P` is a fifth-order Rosenbrock method with an embedded
error estimate; `fbdf_policy` (variable-order BDF) and `kencarp4_policy` (fourth-order
ESDIRK) are the alternatives (§15.5.1). A temporal study fixes the mesh and sweeps the
step: V-MMS-01's report mode runs a fixed-step sweep (`adaptive = false`, steps 0.5,
0.25, 0.125 and 0.0625 s at 80 cells) against the manufactured solution, and the
energy-ledger test measures the temperature form's closure at fixed steps halved three
times (§18.4.2). In practice the Arrhenius transients, the sharp onset of decomposition
as the temperature rises, dominate the temporal error and force the adaptive controller
to small steps; the smooth temperature gates and the one-sided depletion limiter
(§6.2–§6.3) keep the residual and its Jacobian differentiable through them, so the error
estimator behaves. A deactivation event is located inside its step at the first root of
the threshold margin and the integration restarts from the state the event leaves
(§14.3.5); V-BO-04 locates it within $1.9\times10^{-10}$ of the exact crossing
(§18.2.5), and the module tests require a located event's time to converge with the
tolerance on fixed and moving meshes.

### 18.5.3 Integrator-tolerance study

The step size is chosen adaptively to meet `abstol`/`reltol` (defaults $10^{-8}$ K on the
temperature rows, with the mass and enthalpy rows' tolerances derived from the cell's
reference condensed mass and `threshold`, and `reltol = 1e-6`; §15.5.6), so the tolerance
pair is the practical temporal-error control. A tolerance study sweeps `reltol` (and
`abstol` in proportion) and tracks a QoI to its tolerance-converged plateau; the
convergence example uses tightened tolerances (`abstol = 1e-9`, `reltol = 1e-7`) so that
the *spatial* error dominates the comparison and is not masked by temporal error. The
ledger audit of §18.4 provides an independent confirmation that the tolerance is tight
enough: its defect falls with the tolerance, so a defect that does not shrink as `reltol`
is tightened indicates a bookkeeping issue rather than under-resolution. The three knobs
($\Delta z$, the step, the tolerance) are studied separately so that the dominant error
source is unambiguous; only when all three are converged is a quoted QoI a property of
the *model* rather than of the *discretization*.

**Burnout: joint refinement of the mesh and the tolerance.** Through a burnout the
deactivation threshold is a numerical parameter too, and the end-of-layer burst (the
largest per-step mass-loss rate just after a layer's deactivation) is the sensitive
quantity. The burnout path (the equidistribution correction with its layer time estimated
twice, the near-threshold band, located events) is verified under joint refinement
of the mesh and the tolerance on five decks built on V-BO-01: the uniform mesh, the mesh
graded threefold toward the surface (V-BO-06), the mixed layer (V-BO-07), the 1 mm layer
(V-BO-08), and the 5.9 mm layer with a convective loss in place of re-radiation and an
adiabatic back. Inside the supported envelope every QoI (complete burnout, the mass lost,
the mass ledger, a converged surface balance) is within tolerance at every resolution and
the burst converges (the largest per-step excess of $N$ cells over $2N$ and the successive
$L_1$ differences falling at least 1.5× per doubling): $\varepsilon_m=10^{-2}$ with $\varepsilon_{\text{band}}=0.1$, the default, on all five decks
from 30 cells across the layer (10 on the 1 mm layer) under the default activation, and
from 60 cells on the mixed layer and the convective-loss deck under $(0.7,0.3)$; and
$\varepsilon_m=3\times10^{-3}$ with $\varepsilon_{\text{band}}=0.1$ on the uniform and 1 mm
layers and the convective-loss deck from 30 cells (60 under $(0.7,0.3)$ on the last), on
the graded mesh from 60, and on the mixed layer from 60 under the default activation
only, since under $(0.7,0.3)$ it does not burn out at 30 and 60 cells;
at `reltol` $10^{-6}$ and $10^{-7}$, the enthalpy form checked at each deck's CI resolution. The largest per-step rate
just after a layer's deactivation stays below the main peak on every deck but the graded
mesh at 30 cells, where it exceeds it by up to 9.5 %. V-BO-01 at 25 and 100 kW m⁻², at half
and twice its pre-exponential factor and with its flux halved or raised by half at 150 s,
at 30 to 120 cells, passes the same QoIs in one or two invocations; its burst converges
on all but the 100 kW m⁻² deck and the raised flux (§18.8.2). Materials outside these
decks (other materials, thicker or charring layers, higher heating) are not inside the
envelope by this study. The full statement with its numerical parameters is §14.2.4 and
User Guide chapter 10.

---

## 18.6 Validation against experiments and reference codes

Validation compares converged Pyrolysis.jl predictions against measured data and
against the output of established condensed-phase pyrolysis codes. The notation of
the reference codes is mapped to ours on first use; the comparisons draw on the
governing-form, kinetics, transport and radiation contrasts documented throughout
§3–§9.

### 18.6.1 Cone calorimeter: HRR/MLR/$T_s$

The cone calorimeter is the canonical bench-scale validation experiment: a sample is
exposed to a constant radiant flux (typically 25–75 kW m⁻²) and the mass-loss rate
(MLR), the surface temperature and the oxygen-consumption heat-release rate (HRR) are
recorded. Pyrolysis.jl, being a condensed-phase solver, predicts the MLR and $T_s$
directly and an HRR *proxy* through an effective heat of combustion times the
gas-generation rate; the gas-phase flame is not modelled. `examples/06_cone_calorimeter.jl`
(PMMA under a 25 kW m⁻² cone, an incident flux with absorptivity 0.96 plus
re-radiation and convection on the top face, a convective mass condition, back-face
re-radiation and convection with an impermeable back, single-step Arrhenius
kinetics, temperature-dependent properties, a moving mesh with deactivation) is the
reference workflow.

The validation QoIs are the peak MLR and its timing, the residual (char) mass
fraction, a time-to-ignition surrogate (a surface-temperature or gas-generation
threshold), and the $T_s(t)$ history. Two implementation points materially affect
quantitative agreement and are themselves verified:

- **Surface temperature in a cell-centered scheme.** Temperatures live at cell
  centres, but a $T^4$ radiation condition must be evaluated at the *surface*. The
  thermal boundary kernel solves the surface energy balance
  $q_\mathrm{bc}(T_s)=k\,(T_s-T_\mathrm{cell})/d$ for $T_s$ by Newton's method at
  every residual evaluation (§12.2, §13.7.5) and stores it; the solution's
  `surface_T` reads it at every saved time. Validation against a measured $T_s$
  requires this solved value, not the boundary cell's temperature; V-HC-01, V-HC-02
  and V-RX-04b verify it against exact solutions.
- **MLR normalization.** `sol.extras.surface_mass_flux` is the outward mass flux of
  the surface faces (`:top` by default, §12.9.1) per unit current face area, and
  `sol.extras.MLR_gauge` the mass leaving the live boundary faces per unit *initial*
  area of the surface faces, the
  cone gauge convention. Under a lateral-shrinkage law the two differ by $A(t)/A_0$
  (§10), and a prediction compared with a measurement reported per initial sample
  area uses the gauge series.

### 18.6.2 Douglas fir and the convergence case

`examples/07_douglas_fir_cone.jl` is the most fully featured validation case:
multi-step wood decomposition kinetics (five sequential steps through four
intermediates to char), the two-way phase change of the moisture on `CAST_SPRUCE`
with its vapour starting in equilibrium and a humid ambient (§6.7), surface absorption of the incident flux (wood is opaque),
gas gas transport with the pore gas initialized at ambient pressure
(`background_gas_concentration`; the species molar masses enter the pressure
closure, and all gases share one diffusive transfer coefficient, §5.11), and a
moving mesh tracking the shrinking sample, solved at `abstol = 1e-9`,
`reltol = 1e-7` with the default integrator and the colored Jacobian. The companion
`convergence_douglas_fir.jl` (§18.5.1) establishes the mesh resolution at which the
validation QoIs are converged, so that any residual disagreement with experiment is
attributable to physics or parameters rather than to under-resolution. Validation
here checks the MLR$(t)$ shape (the characteristic two-peak signature of
hemicellulose/cellulose and lignin decomposition), the char yield, and the back-face
temperature rise (a sensitive probe of the in-depth conduction and of the effective
conductivity's mixing rule, §5.5).

The FDS-style kinetic recovery of §18.2.2 is the practical link between TGA data and
the cone model: $(A_1,E_1)$ are recovered from a measured TGA peak temperature and
peak rate through the inflection relation, then carried into the cone run. This is a
*calibration* step (the kinetics are fitted to TGA), so the cone comparison that
follows is a genuine *validation* only insofar as the cone data were not used in the
fit, the distinction §18.1.1 insists on.

### 18.6.3 Pressure-treated wood and moisture transport

`examples/08_pressure_treated_wood_cone.jl` demonstrates the Darcy-driven
transport path: a permeable charring
solid develops an internal pressure $P=\sum_g\xi_jR_gT/(M_j\varphi)$ (§9.1), and the
Darcy velocity $v_g=-(\kappa/\mu)\,\partial P/\partial z$ (§9.2) advects the pyrolysis
gases outward. Diagnostics include the MLR change and the internal-pressure
history relative to a lumped wall-only run; `08_gas_transport.jl` isolates the
pressure-driven transport for a controlled check. Its water step is ThermaKin's one-way
reaction, transcribed for the comparison.

Four suites run the phase change of §6.7 against measurements; each README
(`scripts/lemta_moist_wood/`, `scripts/bilbao_wet_wood/`, `scripts/lee_ptw_capa/`,
`scripts/fredlund_wet_wood/`) gives the deck, its sources and the one-way drying laws scored
beside it.

- **LEMTA cone-heater drying** (Diarra et al. 2026; data of Terrei, Diarra and Parent,
  and the authors' along-grain records and slice values, L. Terrei, personal
  communication). Blocks of 10 × 10 × 5 cm of five species at 0–30 % moisture, the grain
  across or along the flux, heated at 4 kW·m⁻² for 2.5 h and then cooled, with
  thermocouples from 2 to 40 mm and the mass, and spruce blocks at about 10 and 30 %
  sliced after 0.5, 1 and 2 h. The decks take `CAST_SPRUCE` for the softwoods and
  `CAST_BEECH` for oak and poplar, an ambient of 50 % relative humidity, and for the virgin
  wood $\lambda = 1.5\times10^{-6}$ m²·s⁻¹ across
  the grain and ten times that along it, Siau's ratio near 20 % moisture (§9.2.1), with
  the along-grain densities of Diarra et al. (2026) and conductivities of Flity et al.
  (2024). Each species is one wood whose conductivity, permeability and $\lambda$ take
  one value per material axis (`PerAxis`), the longitudinal from the along-grain deck and
  the others from the across-grain one, and each run's line declares the axis it runs
  along.
  - *Across the grain*, on the eleven long runs, the thermocouples are matched to 5.6 K
    rms (5.8 K on all 22 runs), the passage from 85 to 115 °C comes 4.9 min late on
    average, the ratio of the heating rates at 100 and 70 °C is the measured 0.30, and
    the sign of the mass change after the heater is withdrawn is right in all eleven.
    The water lost is 0.67 of the measured, with the deep thermocouples 4–7 K warm.
  - *Along the grain*, on ten moist runs (temperatures on six), the water lost is 0.99 of
    the measured (0.78–1.25), the thermocouples are matched to 5.4 K rms, the passage
    from 85 to 115 °C at 10 mm comes 3.9 min late, the heating-rate ratio is 0.59 against
    0.53 measured, and the samples at about 10 % regain water after the withdrawal, as
    measured, in five of five. At the across-grain $\lambda$ the same runs keep 0.61 of
    the water, the across-grain shortfall, and the across-grain permeability in place of
    the along-grain one leaves the water at 0.97: the drying is set by $\lambda$. The
    across-grain shortfall is therefore consistent with water leaving those blocks through
    their end grain, which a one-dimensional column across the grain does not carry.
  - *The moisture profiles.* The water driven inward builds a bank in every slice set,
    the wettest slice at 1.17–1.24 times the unexposed moisture across the grain and
    1.16–1.22 along it, against 1.02–1.05 measured (`profiles.jl`); a larger $\lambda$
    shrinks it without removing it. No constant $\lambda$ matches the water lost and the
    temperatures together in either direction, so the case does not validate moisture
    transport; the bank is open.
- **Bilbao et al. (1996)**, *Pinus pinaster* slabs of 19 mm at 0, 9 and 20 % moisture,
  heated by a radiant panel in nitrogen, with thermocouples at 1, 9 and 19 mm and the
  mass: the case under pyrolysis, with vapour driven inward against a sealed back. The
  back face passes 373 K within 1–2 min of the measurement, the later plateau at 9 mm sits
  at 380–382 K against 375–378 K measured, the moisture ahead of the front rises 1.3–1.4
  times and the pore pressure reaches 144–159 kPa gauge. These are computed below the 1 mm
  thermocouple, whose record is the boundary. There the early heating at 9 mm in the 20 %
  runs is lost (375 and 364 K measured at 8 min in the two tests, when the 1 mm record is
  at 440 K, against 339–343 K under every variant): the boundary puts the reservoir's dry
  nitrogen on a plane that sat in saturated vapour, and leaves out the vapour made above it.
  On the whole slab, under the panel's flux scaled to the dry run, the model gives 360 K.
- **Lee et al. (2025)**, disks of pressure-treated southern pine 9.0 mm thick at 6.2 %
  moisture, heated in nitrogen at 29 and 63 kW·m⁻² in the Controlled Atmosphere Pyrolysis
  Apparatus II, with the temperature of the bottom face (an IR camera on a painted copper
  foil) and the mass loss rate, three tests at each flux, read from the paper's Figs 6 and
  7. The deck is the material of `examples/08` under the boundary conditions of the
  authors' ThermaKin2Ds model; with the paper's one-way water step it reproduces that
  model, each passage of 340, 360, 375 and 400 K within 6 s. The measured bottom face holds
  a shoulder at 375–385 K for 69 s at 63 kW·m⁻² and 129 s at 29 kW·m⁻², and reaches 340 K at
  34 s at 63 kW·m⁻², where the one-way step needs 79 s. Under the phase change the vapour
  driven to the cold back condenses there and the back reaches 340 K at 57 s, but at the
  deck's permeability, $10^{-15}$ m², its pore pressure rises to 2–3 bar and the shoulder
  sits at 405–410 K. With $\kappa = 10^{-14}$ m² the 29 kW·m⁻² history is matched to 4.4 K
  rms, the shoulder's 118 s against 129 s included; at 63 kW·m⁻² only
  $\lambda = 2\times10^{-5}$ m²·s⁻¹, about 200 times the measured bound-water transfer at
  6 % (§9.2.1), heats the back as fast as measured, and that value runs 36 s early at
  29 kW·m⁻². No constant pair of $\lambda$ and $\kappa$ fits both fluxes. The mass lost,
  3.6 and 3.4 kg·m⁻², is the pyrolysis model's and lies within the tests' (the rig's records,
  S. Lee, personal communication).
- **Fredlund (1988, 1985)**, cubes of spruce at 14.5 % and pine at 24 % moisture, 135 mm,
  heated across the grain at 90 kW·m⁻² in air with flaming, with thermocouples and gauge
  pore-pressure needles at 10–70 mm, and a pine cube at 14 % with resistive moisture
  sensors, read from the reports' figures. The deck takes the inputs of Fredlund's model
  with its permeability, $0.88\times10^{-16}$ m². The flame and the char's oxidation are
  outside the deck, so the cubes are solved below their measured 10 mm thermocouple, with
  the conductivities fitted to the oven-dry cube (wood ×0.6, char ×2.7), which leaves 30 K
  rms there. In the pine the passages of 150 and 200 °C at 20–40 mm are matched within
  1.5 min. The measured interior waits between 100 and 150 °C for 5.5–19.5 min, two to three
  times as long as the dry one; the phase change waits half that, the gated one-way law a
  sixth to a quarter. The measured pressure peaks, 106–113 kPa gauge at 30–50 mm in the
  spruce and 188 kPa at 20 mm in the pine, come when the needle's depth is at 280–400 °C, in
  the pyrolysis zone, where the deck holds less than 10 kPa; while the moisture passes, the
  measured pressure rises to at most 35 kPa in the spruce and about 80 kPa in the pine, and
  the phase change gives 71 and 69–91 kPa. The moisture rises ahead of the front to
  1.18–1.22 times its start against 1.31–1.47 in the 1985 record, which peaks 1.4–5 min
  before the local 100 °C at 40–85 °C (uncorrected resistance readings); ten times the
  transfer coefficient gives 1.34, ahead of 100 °C. The wet spruce stays 31–64 K cold at depth (its 70 mm thermocouple reads 69 °C
  at 40 min, the model 24 °C): the case's thermal side does not carry, and its plateau
  lengths may hold the thermal model's error.

Over the exchange rates $10^2$–$10^4$ s⁻¹ (§6.7.5) the temperature scores move by at most
0.02 K in the LEMTA and Bilbao cases and 0.05 K in the Lee and Fredlund ones, and the
crossing times by at most 0.2 min; only readings taken at the time of a flat peak move
more (the 1985 cube's moisture peak by 0.24 min, the temperature read there by 1.4 K).
At the default tolerance the energy and mass closures of the Bilbao, Lee and Fredlund
cases (the LEMTA suite keeps no ledger), up to $5\times10^{-4}$ at the default exchange
rate and $7\times10^{-4}$ at $10^4$ s⁻¹, are the integration error of the trace vapour
multiplied by $K_{\text{pc}}$; at reltol $10^{-8}$ they fall below $2\times10^{-7}$ (mass)
and to $2\times10^{-5}$ (energy).

### 18.6.4 Comparison to ThermaKin2Ds, Gpyro V2, and FDS

Cross-code agreement is evidence of consistency for the equations and inputs
actually matched. It does not by itself validate the physical model or
separate modeling differences from numerical errors. Remaining disagreement
can arise from either, from input transcription, or from output definitions.

- **ThermaKin2Ds:** match reaction extent, heat sign, component properties,
  gas-transport and radiation algorithms (§§6.10, 8.9, 9.2). Its bimolecular
  kinetics are not represented by our single-reactant solves, nor is its 2D
  configuration of a sample shrinking freely on several sides: planar and axisymmetric
  2D conduction with reactions is, and so is gas transport through a planar or
  axisymmetric mesh, fixed or moving under the column closure (§1.2.2, §9.6). Replacing a bimolecular reaction by a sequence
  is a new model, not an exact conversion. The ThermaKin2Ds 7 overlays
  cover matched conduction, reaction, volume-change, thermal-feedback and
  gas-diffusion cases (§18.1.3). Its boundary conditions act at element
  centers, so its fixed-temperature and film cases carry a first-order
  boundary offset (§12.11.1). The cone examples' ThermaKin overlays read
  separately supplied outputs and are not part of that dataset.
- **Gpyro V2:** this is the reference for formulation comparisons (§1.6.5).
  Match condensed/gas density definitions, conversion-rate normalization,
  diffusion, thermal exchange and volume-change laws. Every overlay uses the
  pinned V2 executable in the matched study (§18.1.3), which retains its
  native outputs, refinements and solve times.
- **FDS:** the retained 6.11.1 overlays concern matched solid conduction,
  reaction kinetics/heat, radiative boundaries, solid-only volume change
  and subcritical thermal feedback (§18.1.3). Its instantaneous gas release and optional two-flux
  radiation are not general equivalents of our transport and radiative transfer
  models: its two-flux closure attenuates a diffuse field at $2\kappa_s$ where our
  two-stream rows attenuate at $1.5\,\alpha$, and integrates each cell implicitly to
  first order (§8.9.3). At that attenuation on FDS's cells, with the item FDS cannot
  express aligned on UMD, UMET_GP and UMET_TK, the eight MaCFP PMMA property sets that
  absorb in depth agree with FDS 6.11.1 within 0.71 % in the time to half mass loss and
  in peak mass-loss rate (§18.6.5).

The benchmark definitions, actual input decks and exact-solution errors
provide the evidence for each comparison (§18.1.3). The MaCFP community
predictions use differing calibrated models; their spread is not a
solver-only verification result. Cost is compared only at matched accuracy
(§18.1.3).

### 18.6.5 MaCFP PMMA property sets

The MaCFP condensed-phase working group's database (matl-db, read at a pinned commit)
holds property sets for one black PMMA, each calibrated by an institution in its own
code; for the 2021 sets it also holds that institution's predictions of the MaCFP-2
targets (TGA at 10 and 100 K/min; anaerobic gasification of 6 and 12 mm slabs at 10, 25
and 65 kW/m² with an insulated back), and for most sets their predictions of the MaCFP-3
experiments in the NIST gasification apparatus. `scripts/macfp_pmma/` runs every set in
Pyrolysis.jl, FDS 6.11.1, Gpyro V2 and ThermaKin2Ds 7 from one solver-neutral deck per
set, and its `report.jl` writes the [MaCFP PMMA validation](../validation/macfp_pmma.md)
page from those runs. The submissions are calibrated models, not measurements: agreement
with them tests how faithfully a deck and a code reproduce another code's model, and the
apparatus experiments are the measurements.

Sets that absorb at the surface run under `SURFACE_ABSORPTION`. On them, BUW-FZJ_A aside,
Pyrolysis.jl and FDS solve the same problem and agree to 0.0–0.3 % in the median time to
half mass loss, $t_{50}$, and the runs that reproduce what a group evidently ran
(BUW-FZJ_B's convection, DBI_1's temperature tables read as °C, Aalto's 303 K start) agree
with those submissions to 0.04, 2.2 and 0.2 % in median $t_{50}$. Sets with an absorption
coefficient run under `RADIATIVE_TRANSFER` with a diffuse heater and a mirror back. Per
set, their median $|\Delta t_{50}|$ is 0.8–5.5 % to the submissions and 0.6–3.4 % to FDS;
matched to FDS's attenuation (§8.9.3), with the item FDS cannot express aligned on UMD,
UMET_GP and UMET_TK, every case of the eight agrees within 0.71 % in $t_{50}$ and peak
mass-loss rate. The differences to Gpyro V2 and ThermaKin2Ds follow their deposition: of
the variants that absorb in depth, the shallowest-depositing one is closest to Gpyro's
net-flux march on three of the four in-depth sets Gpyro runs, and surface absorption is
closest to ThermaKin2Ds' `MAX` mode on all four in-depth sets it runs. BUW-FZJ_A, whose
low-emissivity residue collects in the surface cell, depends on the cell size in every
code and, in Pyrolysis.jl, on how long the moving mesh keeps a burnt-out layer in the
surface cell; it is reported apart.

In the apparatus one shared deck (convection, walls, the Kaowool board, a cone heater
inferred from the measured flux profile) runs every set, and MaCFP's normalized RMS
scores the runs against the measured repeats beside the groups' own predictions. On the
apparatus's inert Kaowool stack the shared deck runs above the measurements, by 6–27 K at
5.72 mm and by up to 93 K at 17.16 mm after 1200 s, so the back-temperature scores
measure the shared deck as much as the property sets.

---

## 18.7 Regime-validity checks

A model is only valid in the regime where its approximations hold. The checks below
tell the user when a run is leaving the validated regime; they are validation aids,
not verification checks, because they assess the *applicability of the equations*,
not the *correctness of the solve*.

### 18.7.1 Optical thickness and the radiation model

The optical thickness of the column,

$$
\tau_\mathrm{total}=\int\alpha\,dz=\sum_i\alpha_i\,\Delta z_i,\qquad
\alpha_i=\sum_j\alpha_j\,\xi^+_{j,i},
$$

with $\alpha_j$ the components' mass absorption coefficients (m² kg⁻¹), selects the
radiation model (§8): for $\tau_\mathrm{total}\gg1$ the incident flux is absorbed within a
few cells of the surface and `SURFACE_ABSORPTION` is adequate; for an intermediate or
thin column `RADIATIVE_TRANSFER` carries it through the depth, with the column's own
emission; for $\tau_\mathrm{total}\ll1$ the medium is effectively transparent. The
package computes no regime verdict; $\tau$ follows by hand from the components'
absorption coefficients and the cell thicknesses, and a solve under
`RADIATIVE_TRANSFER` reports the radiation crossing the exposed face inward and outward
and the net radiation leaving through the back at every saved time
(`sol.extras.radiation_absorbed`, `radiation_emitted`, `radiation_back`). A back share
that is not small means that radiation leaves through an open back without heating the
column; a mirror back keeps it in. V-BO-03 exercises it on a transparent substrate
(its back share exceeds 1 % of the radiation entering as the PMMA thins). Within a
column the mesh criterion of §8.6 ($\alpha_i\Delta z_i \le 0.5$ where the emission
matters) decides the resolution. The telescoping identity of §18.2.3 is the underlying
conservation check; the regime judgement layers on top of it.

### 18.7.2 Pore-gas thermal equilibrium

The energy equation stores the pore gas at the matrix temperature (§7.3). That
one-temperature assumption holds when the gas equilibrates with the pore walls within
a cell, which is the case for pore-scale heat-transfer lengths far below the cell size —
every validated regime here (1 atm, pore sizes well below the mesh spacing, gas
residence times of milliseconds). A run with coarse open pores or very fast, hot
throughput, where the gas does not equilibrate with the walls, is outside the model:
there is no two-temperature gas option (§3.9), and the prediction should be treated
with caution.

### 18.7.3 Péclet number and upwind diffusion

The gas species transport takes the composition its advective part carries from the
upwind cell (§9.7.2, §13.7.3). The upwind composition introduces a numerical diffusion of order
$|v_g|\Delta z/2$, so its importance is measured by the cell Péclet number
$\mathrm{Pe}=|v_g|\Delta z/\lambda$, on a mesh of more dimensions with $\Delta z$ the
two cell centres' distances from the face along its normal, summed, and $\lambda$ the
transfer coefficient along the normal (§9.6, §13.2.2); when $\mathrm{Pe}\gg1$ the scheme stays robust but the
artificial diffusion can smear a gas-composition front. The convergence study (§18.5.1)
exposes it as a first-order contribution to the spatial error where Darcy flow carries a
composition gradient. On a mesh of more dimensions a flow oblique to the faces also
smears a front across the stream: V-GT-12 carries the front between two gases at
$45^\circ$ to a square mesh by Darcy flow alone, and the upwind composition spreads it
over a layer some $\sqrt{hL}$ wide, the share of a gas carried to the wrong side falling
only as $h^{1/2}$ (29 % of itself at each refinement; §18.2.6). The pressure itself is second order: each half cell carries its flux
at its mean pressure, and V-GT-02, one gas against the exact $P^2$ profile, observes the
orders 2.002 and 2.003. The practical regime check is to confirm that the cell Péclet number is
moderate over the resolved front; if it is large, refine the mesh near the front (a
stretched mesh) until the upwind diffusion is below the physical diffusion. The
conduction analogue is benign (the conductive flux is a two-point central difference,
second-order), so this regime concern is specific to the advective gas transport.

### 18.7.4 Threshold sensitivity

Two thresholds govern near-zero-concentration behaviour, and a validated run should be
insensitive to both within their physically negligible range.

- The **depletion limiter** threshold $\xi_\mathrm{th}$ (`DepletionLimiter(threshold)`,
  default 1 kg m⁻³, §6.3) sets where the rate roll-off begins; the factor is one to
  within $2e^{-2\xi/\xi_\mathrm{th}}$ above it.
- The **deactivation** threshold $\varepsilon_m$ (`threshold`, a fraction of a cell's
  reference condensed mass, default $10^{-2}$, §14.3.2) sets when a cell leaves the
  system, together with the near-threshold band (`band`, default $\max(\varepsilon_m,0.1)$
  where the equidistribution correction moves a layer, otherwise $\varepsilon_m$) that
  takes the cells close to the threshold in the same event. The events are located
  inside the step.

A sensitivity check varies each threshold by a factor of a few to ten and confirms that
the QoIs (peak MLR, char yield, burnout time) move by less than their tolerance. A
strong dependence means the limiter is acting in a physically active region rather than
only damping the stiffness near true depletion, or that the deactivation numerics sit
outside the supported envelope (§18.5.3); lower the threshold in either case (the
envelope holds at $\varepsilon_m=3\times10^{-3}$ on every deck it covers). Both
thresholds act smoothly or through located events: the limiter is $C^1$ (§17.6), and a
located event's time is a smooth function of the parameters, so finite-difference
sensitivities remain valid across a deactivation, with the caveats of §18.8.3.

---

## 18.8 Known discrepancies and re-validation needs

The following are documented incompletenesses that affect, or require re-checking of,
validated results.

### 18.8.1 Energy-control-surface consistency in calibration

Incoming gas carries the specified reservoir enthalpy and outgoing gas carries
surface enthalpy. An LTE wall film converts its heat to the reservoir control
surface with `q_r=q_s+H_r-H_s`; this gives the same total boundary energy
flux in either description. Calibrations must use this complete species and
energy closure, the declared gas model, physical pore volume and appropriate
blowing correlation. Numerical convergence and conservation qualify the
implementation; experimental data are needed to validate material parameters.

---

### 18.8.2 The end-of-layer burst outside the supported envelope

The burnout path is verified inside the envelope of §18.5.3 (§14.2.4). Outside it the
QoIs can still pass while the end-of-layer burst (the largest per-step mass-loss rate
just after a layer's deactivation) does not converge with resolution. The V-BO-01 deck at
100 kW m⁻², and the same deck with its flux raised by half at 150 s, are the documented
cases: their QoIs pass at 30 to 120 cells, but the largest per-step excess of $N$ cells
over $2N$ falls only 1.23 and 1.40 times per doubling, short of 1.5, and both leave the
layer in two invocations. The mixed layer of V-BO-07 is inside the envelope at the default
threshold, its other cells holding at most 3.9 % of their initial mass when the first
crosses $\varepsilon_m=10^{-2}$; under the activation $(0.7,0.3)$ at
$\varepsilon_m=3\times10^{-3}$ it does not burn out at 30 and 60 cells. A run whose layer is
not of the decks' kind, or whose heating is outside theirs, should be checked by
refinement before its burst is trusted; the integrated QoIs (mass lost, complete burnout,
the ledger) are the robust ones.

### 18.8.3 Sensitivities across deactivation events

Deactivation is a sequence of discrete state changes (§14.3). The Jacobian runs through
them (§18.3.5), and a located event's time is a smooth function of the parameters (it is
the first root of the threshold margin), so the trajectory after the event moves
smoothly with the parameters as long as the event takes the same cells. Two things break
that smoothness (§17.7.3): an objective that samples the solution at fixed times sees
the event's burst move across its sample times, which adds a roughness of the period of
one sample interval in the event time (on V-BO-01 the deactivation moves 0.46 s per
$10^{-3}$ of flux against the reference's 1 s samples, and the $10^{-3}$ difference
departs by 6 %; §17.2.2); and a perturbation that changes which cells an invocation
takes, or splits one invocation into two, changes the merged state by a finite amount.
The finite-difference convergence check of §17.2.2 selects the usable steps;
`sol.statistics.invocations` and `sol.events` compared between the perturbed solves
detect a change of decision.

### 18.8.4 Heuristic and unvalidated closures

Several constitutive closures are heuristic and carry their own validation debt: the
Lennard-Jones parameter estimates for the Chapman–Enskog diffusivity
($\sigma\approx3.5+0.5\log_{10}(M/0.016)$, $\varepsilon/k\approx150+100(M/0.044)$, §5.10)
are explicitly flagged as unvalidated; the lateral-shrinkage laws (§10.5) are empirical
rather than first-principles; and the single gray radiation model is a simplification.
Validation cases that depend sensitively on these closures should report that
dependence.

### 18.8.5 Stale-flux regression

One silent failure mode carries a standing regression guard. The incident radiative flux
is evaluated at *every* residual evaluation with no constancy detection (§8.4, §13.5.3),
so a time-varying flux can never be frozen at its initial value. A regression would be
silent, so the modulated-flux comparison under $q_0(1+\sin2\pi t)$ against a constant
$q_0$ (§18.2.3) is kept as a permanent check in `test/kernels/test_boundary_conditions.jl`.

---

## 18.9 Reproducibility

Verifiable results must be *reproducible*, which requires a controlled software
environment and an automated quality gate.

### 18.9.1 Quality tooling

Static and dynamic quality tools run in isolated environments, so the package's own
manifest is not pinned to their dependencies (`.github/workflows/quality.yml`):

- **JuliaFormatter** — `julia --project=scripts scripts/format.jl` enforces one
  canonical source format (`--check` in CI, gating), so diffs are semantic and review is
  reliable.
- **Aqua.jl** — `julia --project=test/quality test/quality/aqua.jl` audits package
  hygiene; the compat bounds, undefined exports, method ambiguities and unbound type
  parameters gate the build. A clean Aqua run is a precondition for trusting that the
  public API surface (User Guide chapter 16) is consistent.
- **JET.jl** — `julia --project=test/quality test/quality/jet.jl` runs the whole-package
  analysis restricted to the package's own modules, which the script gates to zero
  reports (the CI job is advisory). The test suite's type analysis
  (`test/type_analysis/`, run in a fresh process by `Pkg.test()`) applies JET's
  `@test_call` to `residual!` and the colored `jacobian!` at the concrete types `setup`
  builds (a fixed mesh; a moving mesh with in-depth radiation and gas transport; a
  moving mesh under the equidistribution correction; a planar mesh of quadrilaterals,
  fixed, moving between slip walls under the potential closure, without and with the
  cells' deformation gradients, moving by the column closure under a lateral shrinkage
  law, and fixed beside a symmetry plane; a meridian section from the axis, fixed and
  moving between slip walls at its ends under the potential closure, without and with the
  deformation gradients; a fixed
  annulus; a fixed planar mesh whose pore gas moves under the lumped law with Darcy flow
  and leaves through a film; a material that conducts per material axis under an
  orientation on four fixed meshes: a box of hexahedra under a frame with no axis along a
  coordinate direction, a waved planar mesh beside a symmetry plane under a frame whose
  grain leaves the plane, an annulus whose rings lie about a pith off its centre and a
  waved meridian section from the axis with the grain along the axis; the same material on
  two meshes the column closure moves, its frames convected with the solid: a planar slab
  with the grain along it and a meridian section from the axis with the grain along the
  axis; a gas-bearing
  material under a frame on a fixed planar mesh, its conductivity, permeability and
  transfer coefficient per material axis holding laws of different types along its axes,
  its gas moving under the lumped law with Darcy flow and under the dusty-gas law; and the
  Douglas fir section of `examples/douglas_fir_deck.jl`, fourteen components with a phase
  change, its permeability and gas transfer coefficient per material axis under the grain
  along the section, open at both sides, on a fixed mesh and on one that moves with the
  solid; both energy forms). On the fixed meshes aligned
  with the transport (the slab, the half slab, the meridian section, the annulus, the gas
  boxes and the Douglas fir section) `setup` builds the two-point forms of conduction and
  of the thermal boundary (§13.6.1), on the others the forms with the cross parts, so the
  analysis reaches both. A type
  instability or a dynamic dispatch in the hot paths would slow the solve and threaten the
  dual-number evaluation the colored Jacobian relies on.
- **The VTK extension** — `julia --project=test/vtk test/vtk/runtests.jl` tests
  `PyrolysisVTKExt` in an environment of its own with WriteVTK: the files it writes for
  fixed and moving meshes of two dimensions, a meridian section and a slab whose depth
  follows a lateral shrinkage law among them (the field
  data naming the coordinate system and the measure), and a fixed mesh of three, read
  back; the
  fallback's message without WriteVTK; and JET's `@test_call` on the extension's
  methods, which the whole-package analysis does not reach.
- **The code scan** — `test/code_scan/` asserts that no file of the source, test,
  example, script, extension, benchmark and workflow trees names an identifier from its
  list of names the package does not define (`removed_names.txt`), so a stale name in a
  comment, a docstring or an unexercised script cannot go unnoticed; and
  `test_coordinate_names.jl` asserts that no source file under `src/Kernels`,
  `src/Closures`, `src/Assembly` or `src/BoundaryConditions` names a coordinate type,
  `geometric_dimension` or a topology's `.coordinates`, so every coordinate system runs
  one residual and the coordinate system is read only in `Meshes` and in `setup`.

### 18.9.2 Test layout

The test suite mirrors the source module tree (`test/meshes/`, `states/`, `kernels/`,
`closures/`, `assembly/`, `deactivation/`, `jacobian/`, `outputs/`, `integration/`,
`problem/`, `multid/`, and the shared-layer `boundary_conditions/`, `materials/`,
`physics/`), and `test/runtests.jl` walks the directories, so a new `test_*.jl` file is
picked up without registration; each file runs in its own module. The full suite runs
through `Pkg.test()`. By subject:

- Jacobian verification: `test/jacobian/test_containment.jl` (the colored Jacobian
  against the dense reference over the configurations, states and regimes of §18.3.3,
  and the dense reference against central differences), `test_pattern.jl` (the per-entry
  criterion and the color counts), `test_allocations.jl` (zero bytes per residual and per
  Jacobian), the kernels' containment testsets, and `test/deactivation/test_deactivation.jl`
  for the masked rows (§18.3.5).
- Conservation: `test/outputs/test_conservation.jl` (the recorder and the audit on
  gasifying, deactivating and shrinking columns), `test/outputs/test_energy_ledger.jl`
  (the energy row term by term and the ledger's exactness in both energy forms),
  `test/assembly/test_residual_jacobian.jl` (the antisymmetric scatter), and
  `test/boundary_conditions/test_boundary_temperature.jl` (no gas enthalpy in the surface
  balance for a prescribed-heat condition), plus `test/kernels/test_gas_exchange.jl`
  for donor enthalpy and thermal-film conversion. On planar meshes,
  `test_energy_ledger.jl` holds each cell's rows against its faces and sources and their
  sum against the ledger's rates (fixed, on distorted cells of a wood and char whose
  axes are turned by 30° in the section, moving under
  either closure, and under a prescribed mesh velocity, at physical and trial states),
  and `test_conservation.jl` runs the recorder on planar decks and across the thickness
  stop and the stop on a cell about to fold. On meridian sections
  `test_energy_ledger.jl` holds each cell's rows against its
  faces and the ledger as on planar meshes (on distorted cells whose axes turn about the
  azimuth away from the axis among them), and `test_conservation.jl` runs the recorder
  on a reacting fixed section heated through its top and its side, and on inert sections
  moved by a prescribed velocity, the inventory form's energy closing within $10^{-6}$ and
  the temperature form's defect falling tenfold with the tolerance. With gas moving on a
  planar mesh, `test/multid/test_gas.jl` holds the summed cell rows of an open-sided box
  of a reacting wood against its sources less its boundary fluxes, every component's
  mass and, in the inventory form, the energy, to $10^{-12}$ of their scale under the
  three transport laws in both energy forms, isotropic and with the coefficients given
  per material axis, on a fixed mesh and on one the column closure moves, and
  `test_conservation.jl` runs the recorder on an open-sided box
  under each law (§18.4.1).
- The planar path against the line: `test/multid/test_reduction.jl` lifts a line to a
  box of one, two and four columns with adiabatic sides and compares every row kind at
  physical and trial states (fixed, moving between slip walls under the potential closure,
  and moving under the column closure), then the integrated solutions: on a fixed mesh from
  a first step of 0.1 s the
  same step counts and cell temperatures within $10^{-8}$ K, from the default first step
  counts within a few steps and temperatures within a stated multiple of the tolerance,
  and on a moving mesh, whose state holds unknowns the line's does not, differences bounded
  from the tolerance at `reltol` $10^{-6}$ and $10^{-8}$. It holds meridian
  sections uniform along $z$ and of unequal rings uniform in $r$ to the cylindrical and
  the planar line the same way, fixed and moving, and under an orientation, on fixed
  meshes, a box along, across and tangential to the grain to the line along the
  material's first, second and third axis, and meridian sections under a frame to the
  line along the axis of their flux, row by row and after integration. Under the column
  closure it holds as well the rows of a slab turned by 30° and of a sector between two
  symmetry planes to their line's, a box, a meridian section and a tube under a lateral
  shrinkage law to the line under it, row by row and after integration, a uniform reacting
  state to uniformity on straight and on bent rows, and a laterally uniform slab to its
  motion between slip walls.
- The mesh that moves with the solid: `test/multid/test_columns.jl` (the columns the
  generators and `cell_mesh` declare, the lines of nodes along them, and the refusal of
  lines that are not straight columns), `test_default_closure.jl` (the closure a solve takes
  when it names none, and the refusals of `closure` and `slip` where no closure moves a
  node), `test_slip_walls.jl` and `test_column_holds.jl` (the component or the normal a wall
  holds, symmetry planes at any angle, and the one hold of each line of nodes),
  `test_column_closure.jl` (the uniform strain exact on level rows and approached under
  refinement on tilted ones, the least norm on a level of cells against its closed form, the
  weight at the axis, and the rank check), `test_example.jl` (each cell's volume balance at
  the accepted states of a solve), `test_lateral.jl` (a lateral shrinkage law: its
  refusals, the plane or the axis the section shrinks towards, the depth as a state, a half
  slab beside a wall against the whole one, and the Jacobian), `test_mesh_validity.jl` (the
  corner fraction, the refusal of a start with a cell about to fold, and the end of a solve
  there), `test_motion.jl` (the free stream; the deformation gradient's rows and, on a
  meridian section, its determinant times the hoop stretch against the volume ratio),
  `test_mesh_tolerances.jl`, `test_held_positions.jl` (a position the closure holds: out of
  the pattern, without a color and in place through a solve), `test_moving_tiling.jl` (the
  colors of a moving lattice), `test_split_solve.jl` (the split linear solve against the
  factorization of the whole matrix), and `test/outputs/test_column_series.jl` (the columns,
  the tilt, the alternation and the corner fraction a solution reports).
- Meridian sections, polar meshes and symmetry: `test/multid/test_meshes.jl` (the metric
  against closed forms and Gauss quadrature, the axis faces, the measure, the generators
  and their refusals), `test_conduction.jl` (the mirror datum, half domains against full
  ones, the axis cells' frames, the manufactured fields of §13.6.4), `test_checks.jl`
  (the guards of §13.2.4 at collapsed states, the colored Jacobian under the column closure
  at physical and trial states, the thickness stop on a mesh with columns and on one
  without, the radius in the domain test, a solve
  carried to `:invalid_cell`, the axis radius through a moving solve), `test_closure.jl`
  (the held components of the axis and of symmetry tags, the rank check, the consistent
  multipliers against the balance rows of a line), `test/states/test_extents.jl`
  (the extents and tolerances of §15.5.6, the lateral rate's on a section among them), and
  the output tests of
  `test/outputs/` (the series of the axis and of surfaces of revolution, probes, contours
  and distributions in $(r,z)$, the snapshot file).
- The orientation and per-axis conductivities: `test/problem/test_orientation.jl`
  (`grain_along` and `rings_about`, the latter on and off the pith's line and its
  refusals, the check of a frame's form at a position, the problem's orientation kept as
  given and refused on a line), `test/materials/test_per_axis.jl` (per-axis entries, a
  material along an axis, one per-axis material on lines along two axes, a declared axis
  on a line and an orientation on a mesh of two dimensions required),
  `test/multid/test_solve.jl` (a scalar material under an orientation running the
  kernels and rows of the problem without one; an orientation accepted on a mesh the column
  closure moves and refused under the potential closure, under a prescribed mesh velocity
  and on moving hexahedra; the refusals of a frame of the wrong form at a face, of a mirror
  face oblique to axes
  of different laws or whose cell's starting conductivities turn the flux off its
  normal, of a grain across a meridian section's axis, and of a per-axis material
  without an orientation; with one, a permeability or a gas transfer coefficient per
  material axis setting up, validating and solving, the gas kernel holding the material's
  frames), `test/multid/test_conduction.jl`
  (linear fields under frames exact on distorted quadrilaterals and hexahedra, each face
  flux read with the frame at its centre, a ring-aligned annulus $\mathbf K$-orthogonal,
  piecewise-affine fields across interfaces, steady manufactured fields under frames on
  a distorted planar mesh, a meridian section and an annulus, the fitted gradients of
  the cells beside held faces on a sector and on distorted hexahedra and the linear fit
  where the data do not determine a quadratic field, the held faces' cross part, half
  domains and sectors against the full domain under frames, which kernel a per-axis
  material takes, the colored Jacobian against the dense one at physical and trial
  states, and no allocations), `test/multid/test_convected_frames.jl` (the frames convected
  with a moving mesh: the tensor turned with the body under a uniform deformation, the error
  of taking the grain along the face's chord, the first axis on the edges along the grain,
  posed and through a solve, the stretch of the direction the section does not resolve, the
  colored Jacobian against the dense one and the pattern an orientation leaves as it is),
  `test/multid/test_reduction.jl` (the oriented boxes and
  meridian sections against the line) and
  `test/outputs/test_boundary_series.jl` (an oriented box's surface conductivity along
  each surface's normal, and the conducted flux of its held side the residual's).
- Gas transport on meshes of more dimensions: `test/multid/test_gas.jl` (the colored
  Jacobian of six decks that move gas on a fixed mesh against the dense one, with their
  patterns, §18.3.3, and of five on a mesh the column closure moves;
  gas carried at one temperature and its enthalpies carried at the temperature of the
  face's centre, §18.4.3; the rows' conservation through open sides, isotropic and per
  material axis; a reservoir pressure and a film conductance given along a tag holding
  their values at each face, and each face of a corner cell exchanging under its own
  condition; the pooling film set up on a tag whose faces look along the last coordinate
  and refused by name elsewhere and on a moving mesh; on sheared cells, the flux conducted through a
  gas-exchanging face carrying the cross part of the cell's flux, isotropic and under the
  material's frames, and an adiabatic face letting gas out at the temperature through which
  its cell conducts nothing), `test/multid/test_checks.jl` (the K-orthogonality defect of
  a sheared box, of a tilted grain, of rings about an annulus's centre and of an annulus's
  own mesh; a box sheared by 1.01° or more refused by name; the faces the report counts;
  a gas coefficient zero along a material axis carrying no defect; the flux direction
  steady without frames and where the frames are aligned with the mesh, and a solve ended
  at `:misaligned` where it turns past 1°; the orientation turning by at most 50° across a
  face where gas moves; the transport support checked along each material axis; a
  symmetry face whose normal is no principal direction of the material refused; gas
  moving under the material's frames, and a box per material axis equal to the line along
  each axis; the dropped conductance of a grain turned off the mesh's lines against its
  closed form; on a moving mesh, gas transport accepted under the column closure on two
  dimensions and refused under the potential closure, under a prescribed mesh velocity and
  on hexahedra, and a grain off the mesh lines refused at the start),
  `test/multid/test_moving_gas.jl` (gas on a mesh the column closure moves: the dropped
  conductance of tilted rows against its closed forms, the alternation of rows of given
  slopes, a solve ended at `:misaligned` at the first accepted state past either limit, no
  relative flux, sealed and open slabs solved under the three transport laws, the ledgers of
  a sealed one, and a slab under its grain whose rows tilt over two minutes),
  `test/multid/test_open_gas_slab.jl` (a slab open to its gas through three kinds of
  boundary on a fixed mesh, and a failed surface solve that ends a solve by a return code),
  `test/multid/test_darcy_order.jl` (the order of Darcy flow through a
  rectangle at every pressure rise, §18.2.6), `test/multid/test_douglas_fir_section.jl`
  (the Douglas fir section of `examples/douglas_fir_deck.jl` open at both sides with the
  grain along it: on its fixed mesh a minute in the inventory form through `solve`, every
  surface solve converged, the mass, energy and gas ledgers closed within $10^{-6}$ and the
  K-orthogonality defect round-off; built to move with the solid, its first second in both
  energy forms, reached on the split linear solve alone and within every limit that would end
  it, its ledgers closed within $10^{-6}$ in the inventory form, its Jacobian in 219 colors,
  and the moving run of `scripts/timing/douglas_fir_section_run.jl` equal to a plain solve in
  every bit; what solves or sets a section up is skipped under `PYROLYSIS_TEST_FAST=1`) and
  the gas members of `test/multid/test_reduction.jl` (a box of columns, meridian sections uniform
  along $z$ and in $r$ and a box of hexahedra moving gas reproduce the line's rows,
  isotropic and under the material's frame along each axis; after integration, skipped
  under `PYROLYSIS_TEST_FAST=1`, the box and the sections reproduce the line, to the same
  steps and within $10^{-8}$ under the lumped
  law with or without Darcy flow and to the integrator's tolerance under the dusty-gas
  law).
- The verification suite: `test/verification/runcases.jl` runs every case of
  `test/verification/cases/` in assert mode (§18.1.3).
- Radiation: `test/kernels/test_radiative_transfer.jl` (the rows against the exact
  two-stream solution, the telescoping sources, the equilibrium, the heaters' beams,
  the moving mesh, planar coordinates only), `test/physics/test_radiation.jl` (the
  absorption coefficient, the interface's emissivity) and
  `test/kernels/test_boundary_conditions.jl` (the time-varying incident flux).
- Determinism: `test/integration/test_policies.jl` and `test/closures/test_correction.jl`
  require repeated solves to be bit-identical under each linear solver, with in-depth
  radiation and with the correction and its events.

### 18.9.3 Determinism and environment

Reproducible numbers require a pinned `Manifest.toml` (the integrator, linear-solver and
automatic-differentiation package versions all affect the last digits) and a fixed choice
of the integrator policy, the tolerances and the linear solver. The defaults — the
`Rodas5P` policy (`default_policy`), the mesh's linear solver (`StructuredKLU()` on a
line, `SplitUMFPACK()` on a mesh of two or three dimensions that a closure moves,
`StructuredUMFPACK()` on every other), the colored
Jacobian (the only one), `abstol = 1e-8`, `reltol = 1e-6`, `energy_state = :temperature`,
`threshold = 1e-2` and located events — are the reference configuration. `integrate`
resets the mutable pieces of a set-up problem at its start (the layout's mask, the
correction's layer times, the enthalpy form's warm-start temperatures), so repeated
integrations of one set-up problem are bit-identical, and the determinism tests hold
repeated solves to that under `StructuredKLU()`, `StructuredUMFPACK()`,
`KLUFactorization()` and `UMFPACKFactorization()`, and hold a moving slab solved under the
split solve in its two forms, the default's and a named `SplitUMFPACK()`, to the same times
and states in every bit under each of the three integrators
(`test/integration/test_policies.jl`). The BLAS thread count does not
enter: KLU calls no BLAS, and every sparse factorization of a mesh of two or three
dimensions runs with the process's BLAS held at one thread (§15.9). A LinearSolve
`UMFPACKFactorization()` named as the linear solver runs at the process's count, and its
last digits follow that count as well. The
alternatives (`fbdf_policy`, `kencarp4_policy`, `UMFPACKFactorization()`, the enthalpy
form) trade cost against robustness on particular problems and should be re-checked
against the reference configuration on a new problem when first adopted: the same QoIs
at both, a ledger audit (§18.4), and, if a modification of the residual is involved, the
Jacobian check of §18.3.4.

---

## 18.10 Limitations and open issues

The V&V coverage above has gaps that a user should weigh:

1. **MMS coverage.** The manufactured-solution driver (§18.2) covers the coupled residual
   on a fixed mesh (conduction with temperature-dependent properties, two-step kinetics
   with reaction heat, lumped wall gas transport), the moving mesh under prescribed and
   reaction-driven motion, and radiative transfer with a smooth, uniform absorption
   coefficient and no beam (V-MMS-05). On a planar mesh one manufactured case covers
   steady conduction of a per-axis material under a frame turned in the plane, on a
   fixed, distorted mesh with held sides (V-MMS-06); the moving planar mesh and the
   reactions on a planar mesh have no manufactured order study (V-CPL-07a and d, V-CPL-08
   and the reduction identities
   of `test/multid/test_reduction.jl` compare a box of columns with its line on fixed and
   moving meshes), and on hexahedra the one order study is the exact steady field of
   V-HC-13, on a fixed mesh. On a moving meridian section V-MMS-07 covers conduction, the
   relative fluxes of a prescribed motion and, under the column closure, a reaction that
   turns a solid to gas (§18.2.4); V-CPL-07b, c and e hold one that chars, without and under
   a lateral shrinkage law, to its line, and phase changes and regions on a meridian section
   are verified by no case. Fixed meridian sections
   and polar meshes have no manufactured case in the suite: their conduction is verified
   by exact series and fields (V-HC-08, V-HC-09, and per material axis V-HC-11a–e and
   V-HC-12) and identities with the line (V-HC-09f, V-HC-10, V-HC-11f),
   steady manufactured fields being order-tested in the module tests only (§13.6.4). In
   every case whose mesh a closure moves through a solve the body's outline stays straight:
   the motion of a body whose columns shrink by unequal amounts is verified by the module
   tests alone, on posed states (`test/multid/test_column_closure.jl`).
   Gas transport, the variable cross section and
   deactivation are verified by exact solutions and ledgers (V-GT-02, V-CPL-03, V-BO-04)
   rather than by a manufactured order study, and the boundary faces enter the
   manufactured cases on a line as imposed fluxes only. On meshes of more dimensions gas
   transport is verified on planar meshes and meridian sections only: by steady Darcy
   fields of one isothermal gas under held pressures in direct contact (V-GT-10,
   V-GT-11; V-GT-10d a quadratic field under a full permeability tensor), by the front of
   two gases carried by a uniform Darcy flow (V-GT-12), by the identities of boxes and
   sections with their line under the three transport laws (V-GT-13) and, on a mesh that has
   shrunk with its solid, by steady Darcy flows against finite elements (V-GT-14) and a slab
   that is its line (V-CPL-08). Of the suite's cases V-GT-14 alone measures what the
   two-point flux costs on tilted rows, and no bound of it is known (§13.6.1, §18.2.6). No case compares a
   transient gas field of more dimensions, the lumped wall transport, the dusty-gas law or
   a mass-transfer film on such a mesh with an exact solution: V-GT-13 compares them with
   the line; on polar meshes and hexahedra gas transport is verified by the module tests
   alone (on an annulus the containment and the K-orthogonality report, on a box of
   hexahedra the containment and the reduction to the line; §18.9.2).

2. **Orientation coverage.** The cases verify conduction per material axis under
   uniform frames (V-HC-06b, V-MMS-06, V-HC-12, V-HC-13) and under rings about a pith on
   polar meshes (V-HC-11), all on fixed meshes, and Darcy flow per material axis under
   uniform frames along the mesh's directions
   (V-GT-10a–c, V-GT-11), under a grain tilted to a K-orthogonality defect of $0.75^\circ$
   (V-GT-10d) and under frames convected with the rows of a shrunk mesh (V-GT-14); conduction
   under convected frames, and other frame fields, are verified by the module tests of
   §18.9.2. The largest
   ratio of axis conductivities in a case is 4, of axis permeabilities 1000 on a fixed mesh
   (V-GT-10b, V-GT-11a) and $10^4$ on a shrunk one (V-GT-14a–d); the one case that gives the
   gas transfer coefficient per material axis is V-CPL-08, where nothing varies along the
   grain. Where the
   largest error sits beside held faces
   that carry a cross part (V-HC-11c, d and e, V-HC-13) or in the outer ring of a
   strongly curved field (V-HC-11b), the maximum norm reaches order two on the finest
   pair of the report ladder only, and its coarser pairs are reported. One case varies
   the composition, and with it the anisotropy, through a solve (V-HC-11f, against the
   line); a per-axis material with a phase change runs in V-CPL-08, on a slab that is its
   line, and with its sides open in the module test of the Douglas fir section, its
   permeability and gas transfer coefficient per material axis, through a minute of its
   solve (§18.9.2), and no case runs one with regions on a mesh of two or three dimensions.

3. **Convergence reference is self-consistent, not exact, for the full cases.** The
   convergence studies of the validation cases use the finest mesh as the reference
   (Richardson self-convergence); they confirm *grid convergence* and its *rate*, but not
   the absolute error against a true solution. For QoIs with a known exact value (the
   verification suite) the absolute error is bounded; for the full nonlinear cone case it
   is not.

4. **The burnout envelope is bounded by its decks** (§18.5.3, §18.8.2): the deactivation
   numerics are verified under joint refinement on five PMMA-on-Kaowool decks and the
   V-BO-01 flux and kinetics ladder; other materials, thicker or charring layers and
   higher heating are outside it by that study, and outside the envelope the end-of-layer
   burst need not converge.

5. **Sensitivities across events** (§18.8.3): finite differences remain valid across a
   located deactivation, but objectives sampled at fixed times are rough at small steps,
   and a perturbation that changes an event's decision measures a jump.

6. **Validation is parameter-entangled.** Several cone and inverse-analysis cases were
   calibrated against the data they are compared to, and those calibrations need
   re-fitting under the surface convention of §18.8.1. Re-fitting against held-out data
   (calibration and validation data disjoint) is the outstanding validation task, and is
   the discipline §18.1.1 requires for a comparison to count as validation rather than
   calibration.

7. **Heuristic closures carry validation debt** (§18.8.4): the Lennard-Jones diffusivity
   estimates and the empirical shrinkage laws are unvalidated or simplified, and cases that
   lean on them inherit that uncertainty.

8. **Moisture transport is not validated** (§18.6.3): the phase change matches the
   temperatures of the LEMTA drying tests, the water lost along the grain, the cold-side
   plateau of Bilbao et al. and the bottom-face shoulder of Lee et al. at 29 kW·m⁻² (with a
   permeability ten times the deck's), but no constant transfer coefficient matches the
   water lost and the temperatures together in either grain direction, nor the Lee
   shoulder at both fluxes; the model builds a moisture
   bank (1.16–1.24 times the unexposed moisture) that no slice profile shows, while Fredlund's
   resistive record shows a larger and wider one (1.31–1.47 times) than the model's
   (1.18–1.22); and the early heating of the bottom face of the Lee disks at 63 kW·m⁻² is
   open.

9. **Cross-code coverage.** ThermaKin2Ds cannot express V-CPL-01,
   V-RX-02a/c or the pressure-driven gas cases, and its runs can be reproduced
   only where its non-redistributable source is available. FDS has no
   gas-transport comparison. On a mesh of more dimensions the one comparison of gas
   transport is Gpyro V2's run of V-GT-10c, recorded beside the case's exact series and
   read by no page (§18.1.3). The MaCFP-2 PMMA community submissions, committed under
   `test/verification/reference/macfp/`, are read by no case.
