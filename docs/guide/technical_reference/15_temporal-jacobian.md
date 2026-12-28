# 15. Temporal Integration, the DAE, and the Colored Jacobian

This chapter describes how the finite-volume rows of §13 become a system the
integrator advances: the state vector and its layout, the immutable definition
and the buffers one residual evaluation writes, the residual as a pure function
of the state, the algebraic rows and the consistent state they start from, the
mass-matrix DAE and the integrator policies that advance it, the domain test
that keeps accepted states physical, the per-row tolerances, and the Jacobian:
colored sparse forward-mode automatic differentiation of the whole residual on
a pattern built from the mesh connectivity, with the linear solve of the
integrator's matrix and the dense reference the pattern and the values are
tested against. Every rule is grounded in the implementing function
(`src/States/`, `src/Assembly/`, `src/Integration/`, `src/ColoredJacobian/`);
where the code makes an approximation, a guard or a sign choice, we state it and
trust the code over any idealized form.

Conventions used in this chapter (binding, from §2, Nomenclature):

- The spatial coordinate is $z$. **$z=0$ is the bottom/substrate** (tag
  `:bottom` by default); **$z=L$ is the top/exposed surface** (tag `:top` by
  default). On a line, cell
  $i$ lies between nodes $i$ and $i+1$, which are also its faces.
- A face flux $F_f$ is the transport per unit area along the face normal, which
  points from the face's owner cell to its neighbour ($+z$ on every interior
  face and on the last face, out of the domain, $-z$, on the first); it is scattered as
  $\mp F_fA_f$ into the owner and the neighbour, and $s_{if}=\pm1$ is the
  orientation of face $f$ relative to cell $i$ ($+1$ when $i$ owns it).
- Heat of reaction: $h>0$ endothermic, $Q_{\rm rxn}=-\sum_r h_r r_r$ (overload
  resolution H1).
- $i$ is a cell index, $j$ a component index, $n$ a node index, $f$ a face
  index; $r$ indexes a row of the state vector where stated. $N_C$ is the number
  of components and $n$ the number of cells where it is a count.
- $\boldsymbol u$ is the state vector, $\boldsymbol f(\boldsymbol u,t)$ the
  residual (the right-hand side the residual function writes into
  $\boldsymbol{du}$), $\mathsf M$ the diagonal mass matrix and
  $J=\partial\boldsymbol f/\partial\boldsymbol u$ the Jacobian. The sans-serif
  $\mathsf M$ distinguishes the mass matrix from a molar mass $M_j$.

---

## 15.1 The state vector: layout and row kinds

![Interleaved node and cell state strip and three actual six-cell Jacobian patterns, distinguishing algebraic rows, local coupling, wider correction reach and global area coupling.](../../assets/figures/15_state_jacobian.svg)

**Figure 15. State layout and Jacobian structure.** The schematic strip shows the interleaved ordering of a six-cell, two-component, variable-area setup. The matrices are actual stored patterns, with the radiative transfer fluxes as unknowns. Grey entries are allocated dependencies; blue entries are nonzero initial-state AD derivatives. Correction reserves a wider stencil even while initially inactive. Variable area adds history and the two global algebraic rows outlined in purple. Deactivation preserves this allocation. The CSV records each stored entry and its initial derivative.

### 15.1.1 Interleaved blocks

The state is described by a `StateLayout{NC,E,Mov,Rad,Chi,D,U,Car}`
(`src/States/layout.jl`): a sequence of node blocks and cell blocks, then the
global scalars. On a line the order is

$$
\boldsymbol u=\bigl[\,\text{node }1,\ \text{cell }1,\ \text{node }2,\ \text{cell }2,\ \dots,\ \text{cell }n,\ \text{node }n{+}1,\ \text{globals}\,\bigr],
$$

so every row's unknowns and those of its neighbours lie within a fixed distance
of it and the Jacobian is banded in every geometry. In more dimensions each
cell's block follows the blocks of its nodes not yet placed, cell by cell
(`block_order`).

| Block | Unknowns, in order | Present |
|---|---|---|
| node $n$ | position $z_n$; velocity $w_n$; the radiation rows of the face at node $n$ ($I^-_n$, $I^+_n$, then one per beam direction) | position and velocity on a moving mesh (`use_ale`, the velocities when the closure's unknowns are the node velocities); the radiation rows under `RADIATIVE_TRANSFER` (a line) |
| cell $i$ | masses $m_{1,i},\dots,m_{N_C,i}$ [kg]; the energy state; the carried fields; the closure's multiplier | always; the energy state is $T_i$ [K] (`energy_state = :temperature`) or the enthalpy inventory $H_i$ [J] (`:enthalpy`); carried fields: the conversion-history pair (under a variable cross section, or with `setup`'s `history = true` in more dimensions) and, in more dimensions, the deformation gradient (`deformation = true`); the multiplier under the column and the potential closure of more dimensions |
| globals | cross-section area $A$; its lateral strain rate $\theta_A$ | under a variable cross section (a planar line, or a mesh of quadrilaterals under the column closure, §11.3.3) |

With $N_{\rm node}=2\delta_{\rm mov}+N_{\rm rad}$ the width of a node block and
$N_{\rm cell}=N_C+1+2\delta_\chi$ that of a cell block on a line ($\delta_{\rm mov}$,
$\delta_\chi$ equal to one on a moving mesh and under a variable cross section, zero
otherwise, and $N_{\rm rad}$ the radiation rows per face, as in §3.1.2), and $N_{\rm blk}=N_{\rm node}+N_{\rm cell}$ the stride, the indices are

$$
\begin{aligned}
z_n&: (n-1)N_{\rm blk}+1, & w_n&: (n-1)N_{\rm blk}+2, & \text{rad}_{k,n}&: (n-1)N_{\rm blk}+2\delta_{\rm mov}+k,\\
m_{j,i}&: (i-1)N_{\rm blk}+N_{\rm node}+j, & \text{energy}_i&: (i-1)N_{\rm blk}+N_{\rm node}+N_C+1, & \text{history}_{i,1..2}&: (i-1)N_{\rm blk}+N_{\rm node}+N_C+1+(1,2),\\
A&: nN_{\rm blk}+N_{\rm node}+1, & \theta_A&: nN_{\rm blk}+N_{\rm node}+2, & N_{\rm state}&=nN_{\rm blk}+N_{\rm node}+2\delta_\chi,
\end{aligned}
$$

with $\text{rad}_{k,n}$ radiation row $k$ of the face at node $n$ (`radiation_index`), which
`test/multid/test_layout.jl` checks against every index function. Code
never computes an index: kernels, the closure, the deactivation and the outputs
go through `mass_index`, `energy_index`, `history_index`, `position_index`,
`velocity_index`, `radiation_index`, `area_index`, `lateral_rate_index`,
`cell_rows` and `node_rows`.

For two components on 12 cells the state has 36 rows on a fixed mesh, 62 under radiative
transfer with a diffuse heater ($N_{\rm rad}=2$), 62 on a moving mesh and 88 on a
moving mesh under radiative transfer (measured with the script of §15.12).

### 15.1.2 Row kinds and the mask

Every row is **differential** (masses, energy state, node positions, carried
fields) or **algebraic** (node velocities, multipliers, radiation rows, the
area and the lateral rate); `is_differential(layout)` flags them and
`mass_matrix(layout)` is the diagonal matrix with one on the differential rows
and zero on the algebraic ones (§15.5.1).

`layout.mask` marks the live rows. Every row is live at the start of an
integration; deactivation (§14.3.1) and element death (§14.5) clear rows, and
the assembly writes each dead row as an identity row of the system: a zero
derivative on a differential row, $0=u_r$ on an algebraic one. The state length
never changes during a solve. The mass rows of the components a cell does not hold
(§12.8.4) are identity rows of the same kind for the whole solve; they are not in the
mask, which deactivation alone changes, but in the setup's `ComponentMask` (§15.3.2).

---

## 15.2 The definition and the workspace

The residual is a pure function of the state and the time, parameterized by an
immutable definition and a set of buffers:

```julia
residual!(du, u, def::ResidualDefinition, t, ws::ResidualWorkspace) -> nothing
```

- `def::ResidualDefinition` (`src/Assembly/definition.jl`) holds the state layout;
  the state setup (the topology, the material, the caloric laws of its
  components, the per-cell reference data, the caloric extension of the
  enthalpy form, the gas transport the problem needs, and the `ComponentMask` of
  the components each cell holds, `nothing` when every cell holds every component,
  §12.8.4); the kernels, a tuple
  in assembler order; the mesh closure (`nothing` on a fixed mesh); and the
  external sources (`NoSources()`, or `VolumetricSources` for manufactured
  solutions).
- `ws::ResidualWorkspace` holds the buffers of one evaluation: the derived state
  (`DerivedState`, the quantities the state mapping produces) and the kernel
  contributions (`Contributions`) with `Float64` elements, their twins for every
  dual-number element type automatic differentiation evaluates the residual at
  (built on first use, keyed by the element type), and `T_warm`, the latest
  temperatures of a plain evaluation.
- `t` is a plain number. A dual-number state evaluates in its own buffers,
  chosen by the state's element type; a forward-mode derivative in time alone
  (a dual `t` with a `Float64` state) is not supported, and the time derivative
  of the residual is zero or a finite difference (§15.5.1).

In the temperature form the residual is a pure function of $(\boldsymbol u,t)$
given `def`. In the enthalpy form the caloric inversion starts from `T_warm`,
so the result also depends on the evaluation history at the inversion's
round-off; `integrate` copies the set-up temperatures into `T_warm` at the start
of every integration, so repeated integrations are bit-identical.

Every physics option is a type parameter of the definition (the layout's flags,
the kernel tuple, the closure's correction), not a method of the residual:
`residual!` has one method, and an evaluation after warm-up allocates nothing
(`test/jacobian/test_allocations.jl`). The definition also holds the two pieces
of state a solve mutates, the layout's mask and the correction's layer times,
so one set-up problem serves one integration at a time; `integrate` resets both
at its start.

`setup(problem; …)` builds the definition, the buffers and everything else the
integrator needs into a `PreparedProblem` (`src/Integration/setup.jl`): the problem,
`def`, `ws`, the initial state `u0` (the masses $m_{j,i}=\xi_j(z^c_i)V_i$ and the
energy state from $T(z^c_i)$ at the cell centres, the algebraic unknowns made
consistent, §15.4), the relative tolerance and the absolute-tolerance vector
(§15.5.6), the colored Jacobian (§15.6), the initial temperatures and masses,
and the deactivation state (§14.3; `nothing` without deactivation). `solve` is
`setup` followed by `integrate`; a custom loop calls the two itself.

---

## 15.3 The residual

### 15.3.1 One evaluation, in order

`residual!` runs, in this order (`src/Assembly/residual.jl`):

1. **The state mapping** (`derive!`, §13), the only reader of $\boldsymbol u$:
   the live cells from the mask; on a moving mesh the geometry from the node
   positions, with the node velocities (or the multipliers) and, under a
   variable cross section, the area, the cross-section measure it gives the mesh and
   its lateral rate, then the material's frames at the faces where they are convected
   (§7.1.3); the carried fields;
   the radiative face fluxes; the masses, volumes and concentrations; the
   temperatures (the stored temperature, or the inversion of the enthalpy
   inventory); their trial clamp; the heat-capacity sum; the sensible
   enthalpies; the cell properties; the pore-gas properties the gas transport
   needs.
2. **The node corrections** $c_n$ of the mesh closure (`correction!`): zero
   without a correction, the node velocities under a prescribed mesh velocity,
   the layers' relaxed equidistribution under the equidistribution correction
   (§11). Where a closure moves a mesh of more dimensions this step writes the node
   velocities from the cells' multipliers (§11.3.5).
3. **The kernels**, in assembler order (`_kernels`, `src/Integration/setup.jl`):
   the reactions (if the material has any); the gas transport (if gas can
   move); the radiative transfer (`RADIATIVE_TRANSFER`); conduction; the thermal
   boundary; and, under a correction, the inventory fluxes relative to the mesh.
   Each adds its face fluxes and cell sources to the contributions.
4. **The mesh closure** (`closure_rows!`): the cells' strain rates $\theta_i$
   from the reactions' mass sources, the history sources under a variable cross
   section, then the residuals of the velocity rows, or of the multipliers' rows on a
   mesh of more dimensions that a closure moves (§15.4).
5. **The external sources** (`add_sources!`).
6. **The row assembly** (`assemble_rows!`), the only writer of
   $\boldsymbol{du}$.

### 15.3.2 The rows

The assembly scatters every face flux into its owner and neighbour and writes:

$$
\frac{dm_{j,i}}{dt}=\omega_{j,i}\tilde V_i+\dot M_{j,i},\qquad
\dot M_{j,i}=-\sum_{f\in\partial i}s_{if}\,A_f\,F_{j,f},
$$

with $\omega_{j,i}\tilde V_i$ [kg s⁻¹] the cell's reaction source ($\tilde V_i$
the smoothly floored cell volume, §13.10.3; an external mass source, §13.5.4,
adds to it here and in the formation term below), $\dot M_{j,i}$ the face-flux
part of its mass rate and $s_{if}=\pm1$ the orientation of face $f$ relative to
cell $i$. With $E_i$ [W] the cell's energy sources plus its face energy fluxes
(conduction, the enthalpy the mass fluxes carry, the boundary fluxes; §7, §13.3.4)
and $C_i=\sum_j m_{j,i}c_{p,j}(\tilde T_i)$ the heat-capacity sum at the trial
temperature, smoothly floored at $C_{{\rm floor},i}$, the energy row is

$$
\text{temperature form:}\quad \frac{dT_i}{dt}=\frac{E_i-\sum_j h_j(T_i)\,\dot M_{j,i}}{C_i},
\qquad
\text{enthalpy form:}\quad \frac{dH_i}{dt}=E_i+\sum_j \omega_{j,i}\tilde V_i\,h_j(T_i),
$$

with $h_j(T)$ the sensible enthalpy of component $j$ on the $T_{\rm ref}$ datum.
The two are the same balance: $dH_i/dt=C_i\,dT_i/dt+\sum_j h_j(T_i)\,dm_{j,i}/dt$.
The enthalpy form is a linear invariant every Runge–Kutta step conserves to
round-off; the temperature form conserves energy to the integrator's order. An
external temperature-rate source $S_T$ adds $S_T$ to the temperature row and
$C_iS_T$ to the enthalpy row.

On a moving mesh the position rows are $dz_n/dt=w_n$ and the velocity rows,
or on a mesh of more dimensions that a closure moves the rows of the cells'
multipliers, carry the closure's residuals; the radiation rows carry the residuals of
their transfer equations (8.5); the history rows take their sources and face
fluxes; the area and lateral-rate rows take the residuals of the lateral rows
at the column sums of the live cells' history pairs and their rates; the
deformation-gradient rows (more dimensions, `setup`'s `deformation`) are
$dF_i/dt=(\nabla v_s)_iF_i$, with $(\nabla v_s)_i$ the cell mean of the solid
velocity's gradient over the faces' sweep vectors on a planar mesh and on
hexahedra, and on a meridian section its mean over the cell's section, from the
shape functions at the cell's centre (`cell_velocity_gradient`, §11.3.5).
The dead rows come last (§15.1.2), and after them the masked rows: where the
regions hold different components (§12.8.4), the mass row of a component a cell
does not hold is $dm_{j,i}/dt=0$, so its row of $W$ (§15.5.2) is a scaled identity
row, $-\mathsf M_{rr}/(\gamma_{\rm RK}\Delta t)$ on the diagonal and nothing else, and the state mapping
reads that mass as exactly zero (§13.10.2). The mass is zero at every state:
`integrate` refuses an initial state with a nonzero mass in such a row, and no
kernel writes a source or a flux there (§12.8.4).

### 15.3.3 Order dependencies

The order is fixed for correctness:

- **The corrections before the kernels.** The relative-flux kernel reads the
  node corrections.
- **The conduction before the thermal boundary.** A boundary face conducts with
  the cell's conductivities along the material axes and, off the two-point path,
  the cell's fitted gradient (§12.2.1), both of which the conduction kernel writes
  into the contributions. The thermal boundary solves each gas-bearing face's
  coupled balance itself and writes the face's mass fluxes (§12.2.2); the gas
  transport kernel writes the interior faces alone.
- **The closure after the kernels and before the sources.** The strain rates
  are the reactions' alone, read from the mass sources the reaction kernel
  wrote; a manufactured mass source does not move the mesh.
- **The assembly last.** It is the only writer of $\boldsymbol{du}$, so every
  kernel only adds to the contributions.

---

## 15.4 The algebraic rows and the consistent state

The algebraic rows carry every non-local dependence of the physics as a local
equation (§15.8):

- **The balance rows** of the node velocities (`BalanceRowClosure`, §11): the
  pinned node at rest, $0=w_1$, and for each cell, on the velocity row of its
  node farther from the pinned node,

  $$
  0=A_{i+1}(w-c)_{i+1}-A_i(w-c)_i-(\theta_i-\theta_A)V_i ,
  $$

  the solid velocity $w-c$ satisfying the cell's volume balance. The rows are
  bidiagonal from the pinned node. Under a prescribed mesh velocity every row
  is $0=w_n-w(z_n,t)$, on a mesh of more dimensions one row for each component
  (§11.7.7).
- **The radiation rows** (`RadiativeTransferKernel`, §8.3.3): per face the two
  hemispherical fluxes and one row per beam direction, each the exact transfer across
  one cell, $0=I^-_d-[\mathcal B_i+(I^-_u-\mathcal B_i)e^{-\tau_i/\bar\mu}]$ and its
  upward and beam counterparts, with the exposed face a gray interface and the back a
  mirror or an open interface (8.5).
- **The cross-section rows** (`LateralShrinkage`, §10):
  $0=A-A_0\,\mathrm{law}(\bar\chi_c)$ and
  $0=\theta_A-\frac{d}{dt}\log\mathrm{law}(\bar\chi_c)$, with $\bar\chi_c$ the
  column's conversion smoothly clamped into a neighbourhood of $[0,1]$.
- **The multipliers** $\phi_i$ of a mesh of more dimensions that moves with the
  solid, one per cell under the column closure and the potential closure alike, each
  the volume balance of its cell,
  $0=\sum_f s_{i,f}\sum_q\mathbf s_{q,f}\cdot\mathbf w_q-(\theta_i-\theta_\perp)V_i$, at the
  node velocities $\mathbf w=W^{-1}D^{\mathsf T}\phi$ over the components the closure
  leaves free (§11.3.5), $\theta_\perp$ zero without a lateral shrinkage law (§11.3.3).

Each block is solvable for its own unknowns given the differential ones: the
balance rows by one sweep from the pinned node, the radiation rows by the
closed-form sweep of §8.7.2 (two passes for the affine coefficients, two for the
values), the cross-section rows
explicitly, the multipliers by one symmetric positive-definite solve. The
system is therefore a semi-explicit DAE of index one.

`consistent_state!(u, def, ws, t)` overwrites the algebraic unknowns of
$\boldsymbol u$ with the values that satisfy their rows at $t$, given its
differential unknowns: under a variable cross section, one residual pass for the
strain and history rates, the area and lateral rate from the column sums, and a
second pass at the consistent lateral rate; the radiative face fluxes by their sweep,
at that area; then the node velocities by one sweep (one pass is exact, since the
corrections read positions only) or the multipliers by one solve. A
closure row left above $10^{-10}$ of its scale is an error. `setup` calls it at
$t_0$, and the deactivation event calls its parts after every transfer
(§14.3.5); the integrator itself runs no initialization (`initializealg =
NoInit()`). `integrate` refuses an inadmissible initial state (§15.5.4) with an
`ArgumentError`.

The solve for the multipliers (`consistent_multipliers`) takes
$D\,W^{-1}D^{\mathsf T}\phi=\dot{\mathbf V}$ over the free components, $\dot{\mathbf V}$ the
volume rates $(\theta_i-\theta_\perp)V_i$ the velocities must sweep, less what the law's
lateral velocities sweep under a lateral shrinkage law; where the cells are weighted
(§11.3.5) it is posed for $\varpi_i^{1/2}\phi_i$ with each balance times
$\varpi_i^{1/2}$, which keeps the matrix symmetric. A singular system can factor through
round-off pivots, so the solution is accepted only where the velocities $\mathbf w$ it gives
satisfy the balances to round-off of the balances' own terms,
$$
\lVert D\,\mathbf w-\dot{\mathbf V}\rVert\le10^{-10}
\bigl(\lVert\dot{\mathbf V}\rVert+\bigl\lVert\,\lvert D\rvert\,\lvert\mathbf w\rvert\,\bigr\rVert\bigr) ,
$$
in the Euclidean norm, $\lvert\cdot\rvert$ entry by entry. The terms enter because on a mesh
of many columns they are far larger than $\dot{\mathbf V}$ where one column alone shrinks.
Otherwise, and where the factorization fails, the state is refused ("the potential
closure's balances do not determine the multipliers"), under either closure.

---

## 15.5 Time integration

### 15.5.1 The mass-matrix DAE and the integrator policies

The integrator advances

$$
\mathsf M\,\frac{d\boldsymbol u}{dt}=\boldsymbol f(\boldsymbol u,t),\qquad
\mathsf M=\mathrm{diag}(\text{1 on differential rows, 0 on algebraic rows}),
$$

handed to OrdinaryDiffEq as

```julia
f = ODEFunction{true,FullSpecialize}(ErasedRHS(rhs!);
    mass_matrix = M, jac = ErasedJacobian{typeof(J0)}(jac!), jac_prototype = J0)
```

with $\mathsf M$ the identity when every row is differential (a fixed mesh
without in-depth radiation, an ODE) and the diagonal `mass_matrix(layout)`
otherwise; `jac!` the colored Jacobian (§15.6) and `J0 = jac_prototype(cj)` a
zero matrix of its pattern (`integrate`, `src/Integration/solve.jl`). The
integrator is initialized with the per-row absolute tolerances, the relative
tolerance, `maxiters`, `dtmin`, `dtmax`, the first step `dt` (the fixed step
with `adaptive = false`), `saveat`, the callback set of §15.5.3, the domain test
of §15.5.4 as `isoutofdomain`, `initializealg = NoInit()` and `save_end = true`.

An **integrator policy** (`IntegratorPolicy`, `src/Integration/policy.jl`) is an
algorithm together with the two rules that are part of its contract: the
**restart** after an event that modifies the state, and the **observer flag**,
what a per-step observer does with the derivative-discontinuity flag that the
callback machinery raises before every discrete callback's `affect!`.

| Policy | Method | Restart after an event | Observer flag |
|---|---|---|---|
| `rodas5p_policy(ls)` (the default, `default_policy`) | `Rodas5P`, a Rosenbrock method: one linear solve per stage with the Jacobian evaluated at every step | `:heuristic` (keyword `restart`; also `:forced_dt`, `:solver_chosen`) | cleared |
| `kencarp4_policy(ls)` | `KenCarp4`, an ESDIRK method with Newton stage solves, the raw (unsmoothed) error estimate | `:solver_chosen` | kept |
| `fbdf_policy(ls)` | `FBDF`, variable-order backward differentiation | `:forced_dt` | cleared |

`ls` is the linear solver (§15.9). A policy built without one holds a marker as
its algorithm's `linsolve`, which `integrate` resolves to the default of the mesh and
of its state, `default_linear_solver(topology, layout)` (`StructuredKLU()` on a line;
on a mesh of two or three dimensions `SplitUMFPACK()` where the state holds the
closure's multipliers and `StructuredUMFPACK()` otherwise), where it first names
the policy, before the callbacks that close over it are built (`_resolved`,
`src/Integration/linear_solve.jl`): on a line the resolved policy is, in type
and in every field, the one built with `StructuredKLU()` named. A policy built
with `ls` keeps it on every mesh, and one whose algorithm solves no linear
system passes through. Every policy takes the Jacobian from the
colored one. The time derivative of the right-hand side, which a Rosenbrock method
reads on every step, is exactly zero for a residual that does not read the time:
no boundary-condition parameter is a function of the time or an `AtFace` of the
face position and time (a function of the surface temperature does not count;
`reads_time`), there is no external source and no prescribed mesh velocity. Any other residual takes the forward difference of step
$\max(\sqrt{\epsilon}\,|t|,\sqrt{\epsilon})$, backward within the state's
resolution of the end of the time span. The restarts:
`:solver_chosen` keeps the integrator's own proposal; `:forced_dt` proposes
`DT_AFTER_EVENT` $=10^{-6}$ s; `:heuristic` proposes the integrator's own initial
step at the state the event left. Where the state has algebraic rows (§15.4: a moving
mesh's, the radiation rows, the two of a variable cross section) the integrator's routine
returns the forced restart's step, $10^{-6}$ s (`dtmin` where that is larger), and
evaluates no right-hand side. Where every row is differential it estimates the step from
the right-hand side at that state, which the event has evaluated, and the one at the end
of an explicit Euler step from it, the one evaluation the estimate costs. This estimate is
longer than the step the error test accepts after an event: on two burnout decks of 30
cells on a fixed mesh 4 to 6 rejected steps followed each event. The flag rules: `:keep`
leaves the flag raised, so the integrator re-evaluates the derivative at the accepted
state; `:clear` clears it, so a read-only observer is numerically inert. `Rodas5P`
rebuilds its Jacobian every step and is indifferent to the flag; `FBDF` with the flag
raised restarts at order one on every step, and after an event it restarts at order one,
hence the forced small step. `solve` takes a policy through `integrator_policy`; without
one it uses `default_policy()`, whose linear solver is the mesh's (§15.9).

### 15.5.2 The W matrix and the stage solves

Each stage solves a linear system with the matrix

$$
W=J-\frac{\mathsf M}{\gamma_{\rm RK}\Delta t},
$$

OrdinaryDiffEq's sign convention (the negative of the textbook
$I/(\gamma_{\rm RK}\Delta t)-J$, with the mass matrix in place of the identity;
the sign changes neither the structure nor the solve). `Rodas5P` solves one
linear system per stage with $W$ at the step's Jacobian and no Newton iteration;
`KenCarp4` and `FBDF` solve each stage by a Newton iteration on $W$, reusing the
Jacobian across steps as the method decides. On an algebraic row
$\mathsf M_{rr}=0$, so the row of $W$ is the Jacobian's row: the constraint is
linearized exactly in every stage. On a dead row $W$ is a scaled identity row
(§14.3.1). Every row of the Jacobian's pattern stores its diagonal, so $W$'s
stored entries are a subset of the pattern's whatever $\Delta t$.

`FBDF` refreshes its Jacobian only after a Newton failure, and a chord iteration
that contracts converges and never fails. A gas row's stiffness goes as $h^{-2}$,
so where a cell thins the iteration slows as the Jacobian ages: on a stiff row the
contraction rate is $\theta=|J_{\rm true}/J_{\rm held}-1|$. After $n$ iterations
$\theta^n$ of the predictor's error remains in the row, and the order-$k$
predictor amplifies an alternating error by $2^{k+1}-1$. At
$(2^{k+1}-1)\,\theta^n\approx1$ a period-two mode in one row sustains itself, the
error estimate stays near one whatever $\Delta t$ while $\lambda\Delta t\gg1$, and
the step stops growing. Newton's stopping test does not see the mode, since its
root mean square over $N$ rows dilutes one row by $\sqrt N$. `fbdf_policy`
therefore stops Newton at $\kappa=10^{-4}$ against the method's $10^{-2}$.

### 15.5.3 Output times, callbacks and observers

States are saved at `saveat` (default `problem.output_times`); the state a solve
ends on is always saved. On a mesh of more dimensions the integrator saves that
state only, and the accepted-state recorder records the series at the `saveat`
times and keeps the states at the `snapshots` times (§12.9.1), adding no stop time,
so the step sequence is that of a solve without outputs. A solve its controller stopped saves its last
proposal, which it rejected, at the last accepted time; `integrate` reports the
accepted state there instead. Every callback reaches the problem through a
fixed-signature function wrapper (§15.5.7) and is assembled into one
`CallbackSet` (`integrate`):

| Callback | Kind | Role |
|---|---|---|
| step observer | discrete, every accepted step | records the largest constraint residual of the accepted states; ends the solve with `ReturnCode.Failure` and a warning once the domain test gave up (§15.5.4) or a fixed step left the domain; applies the Newton-failure step cap (§15.5.5); applies the flag rule |
| located deactivation | continuous, on the threshold margin (`deactivation`) | §14.3.5 |
| deactivation safety net | discrete, every accepted step (`deactivation`) | §14.3.5 |
| layer times | continuous, on the activation margin (every moving mesh) | sets the layers' equidistribution times (§14.2.2) |
| thickness stop | continuous, on the live thickness minus `min_thickness` (moving mesh; on more dimensions the length of the shortest line of nodes along the columns the mesh declares, or the smallest extent of a live cell where it declares none, read at the steps' ends) | ends the solve with outcome `:min_thickness`, on more dimensions with a warning naming the line of nodes or the cell (§14.6) |
| corner-fraction stop | continuous, on the smallest corner fraction of a live cell minus `CORNER_FRACTION_LIMIT`, $\min_i\varsigma_i-0.05$ (moving mesh of more dimensions; read at the steps' ends) | ends the solve at the crossing, on its inside, with outcome `:invalid_cell` and a warning naming the cell (§11.8, §14.6) |
| transport domain's end | continuous, on the margin $\mu$ of §9.3.3 (every solve; infinite without gas transport) | ends the solve at the crossing, on its inside, with outcome `:matrix_exhausted` or `:unsupported_endpoint_occupancy` and a warning naming the cell |
| K-orthogonality end | discrete, every accepted step (every solve but those of the next row; it reads the defect only on a fixed mesh of more dimensions whose gas flux direction changes with the state, `steady_direction` false) | ends the solve at the step's end where the gas transport's K-orthogonality defect exceeds 1°, with outcome `:misaligned` and a warning naming the face and the angle (§13.6.1) |
| tilted rows' end | discrete, every accepted step (moving mesh of two dimensions with gas transport) | ends the solve at the step's end where the dropped share $\eta_{\text{dr}}$ of a face exceeds `DROPPED_CONDUCTANCE_LIMIT`, or the rows' alternation from one column to the next exceeds `ROW_ALTERNATION_LIMIT`, with outcome `:misaligned` and a warning naming the face and the share with its row's tilt, or the face and the alternation (§13.6.1) |
| conservation recorders | continuous, never firing (one per `ConservationRecorder` in `callback`) | read each step's end before its events (§16) |
| progress bar | discrete (`progress = true`) | a read-only observer |
| the caller's `callback` | as given | a read-only observer: the flag rule follows each discrete callback's `affect!` |
| accepted-state recorder | discrete, every accepted step, last | records the accepted state and commits the recorders' step integrals; on a mesh of more dimensions records the outputs of the step's output and snapshot times (§12.9.1); applies the flag rule |

Continuous callbacks are located inside the step on the integrator's
interpolant, and the earliest crossing ends the step there; the discrete ones
run at each accepted step's end in the order listed. A deactivation threshold
crossed before the transport domain's end in the same step goes first, and the
cell leaves before its matrix runs out. The step observer is
always installed, so a further read-only observer leaves the trajectory
unchanged under every policy: a probe callback, alone or in a `CallbackSet`,
leaves the saved times, the states, the accepted steps and the right-hand-side
evaluations bit-identical (`test/integration/test_policies.jl`). A continuous
callback of the caller's raises the flag at its event as any event does.

The transport domain's margin depends on the state alone and is read at the
ends of each step only, as the domain test reads its proposals: a crossing
and return inside one step goes unseen by both. The end of a step is the
state the domain test has just evaluated, whose residual evaluation stores the
margin, and its start is the end of the step before, so neither read costs an
evaluation. A state the solve reaches otherwise (the initial one, one an event
moved, every state of a fixed-step solve) is mapped into derived-state buffers
of the event's own, whose caloric inversion starts from temperatures of its
own: the residual's workspace is untouched, and with no crossing the
trajectory is bit-identical to one without the event. A cell exactly at the
domain's end reads the smallest positive margin: it is inside the domain, and
the event sees a crossing only from a positive margin. The conservation
recorders bisect the same margin to close a step the event cuts (§16).

### 15.5.4 The domain test

`DomainCheck(cp)` (`src/Integration/checks.jl`) is the integrator's
`isoutofdomain` test. A proposed state is rejected, and the step cut by the
controller's smallest factor, when

- it is **inadmissible** (`inadmissible`): a live component mass more negative
  than its absolute tolerance (a gas in the pores has a rule of its own below); a
  live cell at or below absolute zero (its
  energy state at or below the value of zero kelvin at its masses,
  `below_absolute_zero`); on a moving mesh a live cell that is not valid, the
  Jacobian determinant of its map not positive at one of its corners
  (`invalid_corner`; on a line, crossed nodes; §11.8); on a moving meridian
  section a node whose radius lies below minus its radial position tolerance; or a
  non-positive cross-section area. The test reads
  the raw state, never through a guard: the trial clamp keeps such a state
  evaluable, and this test keeps it from being accepted;
- a gas-bearing live cell lacks resolved physical pore volume above twice the
  trial divisor floor plus its mass/thermal/geometry uncertainty, or a
  reconstructed boundary pressure is negative (a cell whose region holds no gas,
  §12.8.4, has no pore state and is not tested);
- in such a cell the mass of a gas $j$ lies below $-\min(\delta_j,\mathrm{atol}_j)$, its
  share of the pressure budget at the proposed state or at the initial one, **and**
  the gas's deficit over the mesh $N_j$ (§9.10.2) exceeds

  $$
  \min\Big(\big(1+\max(\mathrm{rtol},10^{-2})\big)\,N_j^{\text{last}},\ \sum_i\mathrm{atol}_{j,i}\Big),
  $$

  with $N_j^{\text{last}}$ that of the state the step starts from;
- an algebraic row's scaled residual exceeds one (`constraint_residual`):

  $$
  \max_{r\ \text{algebraic, live}}\frac{|f_r|}{\mathrm{rtol}\,s_r+\mathrm{atol}_r}>1,
  $$

  with $s_r$ the row's own equation scale and $\mathrm{atol}_r$ the absolute tolerance of
  its unknown in the residual's units:

  | Row | Scale $s_r$ | $\mathrm{atol}_r$ |
  |---|---|---|
  | balance row of cell $k$ on a line | $(\lvert\theta_k\rvert+\lvert\theta_A\rvert)V_k+\sum_f A_f\lvert w_f\rvert+\sum_f A_f\lvert c_f\rvert$ | the node's velocity tolerance times its face area |
  | the pinned node's velocity on a line, a prescribed velocity (each component on more dimensions), and a component held at zero under one (an axis node's radial, a symmetry tag's normal) | $\lvert w_n\rvert$ | the node's velocity tolerance |
  | multiplier row of cell $i$ on more dimensions, under the column closure or the potential closure | $(\lvert\theta_i\rvert+\lvert\theta_A\rvert)V_i+\sum_f\sum_q\lvert\mathbf s_{q,f}\cdot\mathbf w_q\rvert$ | the multiplier's tolerance $a_{\phi,i}$ times the row's derivative in its own multiplier, $\sum_{n\in i,\,W_n>0}W_n^{-1}\big\lvert\boldsymbol\Pi_n\sum_{f\in i}s_{i,f}\,\mathbf s_{q(n),f}\big\rvert^2$ over the cell's nodes of positive lumped volume, $\boldsymbol\Pi_n$ the projection on the directions the node may move in (§11.3.5), times $\varpi_i$ where the cells are weighted; where that is not positive and finite, $a_{\phi,i}/h_i$ (the velocity tolerance of the cell's smallest extent $h_i$) times the sum of its face areas |
  | radiation row | $\lvert I\rvert$, the row's own flux | its tolerance |
  | area | $\lvert A\rvert$ | its tolerance |
  | lateral rate | $\lvert\theta_A\rvert$ plus the volume-weighted mean $\lvert\theta\rvert$ | its tolerance |

The algebraic rows are also in the integrator's error norm through their
absolute tolerances; the constraint test is a separate check of the
constraint's accuracy in its own equation's units, which the state tolerance of
a velocity, in length per time, does not provide.

The test reads only the proposals the integrator's error test accepts: it is
bound to the integrator's step controller (`bind_error_test!`) and returns
"inside the domain" for a proposal the error test rejects, which that test and
its controller's own cut then handle. The residual is evaluated once per tested
state. After more than `MAX_CONSTRAINT_REJECTIONS` $=50$ consecutive constraint
rejections the state is accepted and the monitor marked failed, and the step
observer ends the solve with `ReturnCode.Failure` and a warning. A proposal
rejected for a cell at or below absolute zero is recorded, and a solve that
stops there warns naming the cell and the time. On a moving mesh of more
dimensions a proposal rejected for a cell that is not valid records the first such
live cell and its corner node, outcome `:invalid_cell`, which the next passing
proposal clears; on a meridian section a proposal rejected with no invalid cell
records instead the first node beyond its radial tolerance, the message naming the
node and its radius, with the same outcome. A solve that stops while those
rejections last ends with that outcome and a warning naming them (§14.6). The
radius is tested against a tolerance because the row of an axis node holds it at
$r=0$ while the linear solve, depending on its pivoting, may return a radius a
rounding below zero, which must not end a solve. A line's crossed nodes record no
outcome.

The end of the declared transport domain is not among the rejections. Those
above guard trial states that the solve may cross transiently and recover
from with a smaller step; the transport domain ends once, at a boundary no
tolerance moves, and the solve ends there in an event (§9.3.3, §15.5.3). A
rejected crossing would only bring the accepted steps ever closer to it until
the step fell below `dtmin`.

A fixed-step solve (`adaptive = false`) never reaches the domain test; the step
observer holds each accepted state to admissibility and ends the solve with
`ReturnCode.Failure` at the first inadmissible one. A fixed step whose linear solve
or Newton iteration fails is not accepted, and with no shorter step to take the
integrator ends the solve with `ReturnCode.ConvergenceFailure` at the state before it.
The counts are in `sol.statistics`: `domain_rejections` and
`largest_constraint_residual` (one or below passes; zero for a fixed-step solve),
beside the accepted and rejected steps, right-hand-side evaluations, Jacobians, linear
solves and nonlinear failures, and the two counts of the split linear solve (§15.9), zero
under any other: `linear_products`, its products with $W$, and
`whole_factorizations`, the matrices it factored whole. Every step attempted is counted
once, in one of three: `accepted`; `nonlinear_failures`, the steps refused because their
Newton iteration failed, a failed linear solve within it included; and `rejected`, every
other step refused, by the error test, by the domain test, or under a method without a
Newton iteration because a linear solve failed. The integrator's own `nreject` leaves the
last out, so the package takes the number of steps the integrator attempted less those it
accepted and those whose Newton iteration failed.

### 15.5.5 The Newton-failure step cap

After an accepted step whose nonlinear solves needed retries, the proposed step
is held at or below $1.25\,\Delta t_{\rm acc}$ (`FAILURE_MEMORY_GROWTH`), with
$\Delta t_{\rm acc}$ the step just accepted, for
the next $20$ accepted steps (`FAILURE_MEMORY_STEPS`); a further failure
restarts the memory from that step (`cap_step!`). The error controller alone
regrows the step to its accuracy limit after a failure, and on a strongly
nonlinear front that limit can lie beyond the range in which the stage Newton
converges, which sets up a fail–halve–regrow rhythm. A run without nonlinear
failures never engages the cap and keeps its trajectory exactly. Rosenbrock
methods have no nonlinear solve, so under the default policy the cap never
engages.

### 15.5.6 Per-row absolute tolerances

`abstol_vector` (`src/States/tolerances.jl`) gives every row its own absolute
tolerance, from the cell's initial condensed mass $m^{\rm s}_i(0)$ (for a cell
that starts with none, its total initial mass, or 1 kg m⁻³ times its volume),
the deactivation threshold $\varepsilon_m$ (`threshold`), `reltol` and `abstol`:

| Row | Absolute tolerance |
|---|---|
| condensed component mass in cell $i$ | $\mathrm{rtol}\,\varepsilon_m\,m^{\rm s}_i(0)$, never a per-species inventory, which is zero for a product |
| gas component mass in cell $i$ | $p_{tol}M_j\varphi_i(0)V_i(0)/(N_gRT_i(0))$; supplemented by the proposed-state pressure norm |
| temperature | `abstol` [K] |
| enthalpy inventory | $\varepsilon_m\,m^{\rm s}_i(0)\,c_{p,\rm ref}\,$`abstol`, $c_{p,\rm ref}$ the cell's mass-weighted heat capacity at its initial temperature, so a cell at the threshold resolves its temperature to `abstol` as the temperature form does |
| radiation row | $\mathrm{rtol}\,q_{\rm scale}$, $q_{\rm scale}$ the largest radiation arriving from outside over the solve window or $\sigma T_{\rm rad}^4$, whichever is larger, and at least 1 W m⁻² (§8.7.3) |
| node position, coordinate $k$ | $\mathrm{rtol}\,\varepsilon_m\,h_{n,k}$ on a line and under a prescribed mesh velocity, $\mathrm{rtol}\,h_{n,k}$ where the column or the potential closure moves the mesh; $h_{n,k}$ the smallest initial extent $e_{i,k}=\lvert\Omega_i\rvert/P_{i,k}$ along axis $k$ of the cells around node $n$: $\lvert\Omega_i\rvert$ the cell's measure and $P_{i,k}=\tfrac12\sum_f\lvert\mathbf S_f\cdot\mathbf e_k\rvert$ its projected area normal to $\mathbf e_k$, both in the planar metric of unit cross-section measure, so $e_{i,k}$ is the cell's mean chord along $\mathbf e_k$ and on a line its node distance; on a meridian section both are the section's, not weighted by the radius, so the extents are $(\Delta r,\Delta z)$ on a rectangle, an axis cell's included, and on a polar mesh the chords along $x$ and $y$ of a turned cell |
| node velocity, coordinate $k$ (a line, a prescribed mesh velocity) | $\mathrm{rtol}\,\varepsilon_m\,h_{n,k}/\Delta t_0$, $\Delta t_0$ the first step `dt` |
| multiplier (more dimensions) | $\mathrm{rtol}\,h_i^2/\Delta t_0$, $h_i=\min_k e_{i,k}$ the cell's smallest initial extent |
| history pair | the cell's mass tolerance |
| deformation gradient | $\mathrm{rtol}$ |
| area | $\mathrm{rtol}\,A_0$ |
| lateral rate | the smallest $\mathrm{rtol}\,\varepsilon_m\,h_{n,k}/\Delta t_0$ of the mesh, whether or not its state holds node velocities, over the initial length the rate stretches: a line's thickness, a planar section's extent along its lateral axis, a meridian section's largest radius |

The defaults are `reltol` $=10^{-6}$ and `abstol` $=10^{-8}$ K.

On a line and under a prescribed mesh velocity the factor $\varepsilon_m$ makes a position
error within its tolerance move a cell's concentrations by the relative amount
$\mathrm{rtol}\,\varepsilon_m$ that the cell's mass tolerance allows. Where a closure's
multipliers move a mesh of more dimensions the factor is absent (`_mesh_threshold`): a
position error within its tolerance moves the concentrations by the relative amount
$\mathrm{rtol}$ that the integrator's relative share allows a mass present in quantity. Held
$1/\varepsilon_m$ times tighter than those masses, the $D$ coordinates of every node and the
multiplier of every cell would set the step. Without it a moving mesh takes about as many
steps as a fixed one: on the Douglas fir section with its grain
(`examples/douglas_fir_deck.jl`) over 600 s, at `reltol` $=10^{-7}$ and a pressure tolerance
of 10 Pa, the moving mesh attempts 1,308 steps on 20 × 10 cells and 1,448 on 40 × 20, the
fixed one 1,294 and 1,427.

The cross-section measure enters no extent, and every
inventory, so every mass and enthalpy tolerance, is that of the measure. On a
meridian section the inventories carry the radius: a cell on the axis of a uniform
mesh of rectangles holds a third of the mass of its outer neighbour (the rings
$[0,h]$ and $[h,2h]$ have volumes in the ratio 1 : 3), and of a material of uniform
composition its mass rows have the smallest tolerances of the mesh. A multiplier is
a velocity times a length in every metric, so its tolerance holds on a meridian
section as written. Condensed caloric regularization uses its reference-mass scale. Gas transport
guards instead use current pore volume and temperature. The pressure norm
propagates mass, thermal and geometric error through the proposed-state EOS;
initial gas-row tolerances alone do not control evolving pressure (§13.10.5).

### 15.5.7 Problem-independent integrator types

OrdinaryDiffEq compiles its stepper, nonlinear solver and factorization for the
types of the functions it is handed. A closure over a problem's definition and
buffers carries the material, boundary-condition and kernel types, so every
problem would compile that whole stack again. The right-hand side and the
Jacobian therefore reach the integrator behind fixed-signature
`FunctionWrapper`s (`src/Integration/erased.jl`):

- `ErasedRHS(rhs!)`: calls with `Vector{Float64}` state and `Float64` time go
  through the wrapper; any other argument types go to `rhs!` by dynamic
  dispatch;
- `ErasedJacobian{M}(jac!)`: for the matrix type `M` the integrator allocates
  from the prototype (`SparseMatrixCSC{Float64,Int}`); a call with any other
  matrix type is a `MethodError`, since a converted copy would hand the
  integrator a matrix it never sees.

The domain test and every callback reach the problem through wrappers in the
same way; only the actions on the integrator itself (`terminate!`,
`set_proposed_dt!`, `auto_dt_reset!`, `derivative_discontinuity!`, the reads of
its counters) stay in the callbacks. `solve` converts the tolerances, step
bounds and `saveat` to `Float64`, since they enter the integrator's type. The
integrator's type then depends on the solver configuration only: whether the
mesh moves, whether in-depth radiation adds algebraic rows on a fixed mesh (a
mass matrix), whether cells are deactivated, the policy and its linear solver,
and the optional callbacks installed. A policy built without a linear solver
takes the mesh's (§15.5.1), so under the default policy a line and a mesh of two
or three dimensions have integrators of different types. Two decks that differ in component count,
property types, reactions, boundary conditions, radiation model and gas
transport share one integrator type and one solution type in each such
configuration (`test/integration/test_policies.jl`). A problem with other
material or boundary-condition types compiles only the Pyrolysis kernels, the
state mapping, the colored Jacobian and the solution's reconstruction. The
precompile workloads (`src/precompile.jl`) cache the integrator for lines, fixed
and moving, under surface absorption and radiative transfer, a moving line
under a collimated heater, lumped wall and gas transport, with and without
deactivation, and the enthalpy form once; no integrator of a mesh of two or
three dimensions is cached.

---

## 15.6 The colored Jacobian

The Jacobian $J=\partial\boldsymbol f/\partial\boldsymbol u$ is the forward-mode
derivative of the whole residual, evaluated on a sparsity pattern built from
the mesh connectivity (§15.10) with its columns colored. There is one
Jacobian and no option that selects another: every solve uses it, and the dense
forward-mode Jacobian of §15.12 is the reference it is tested against.

`ColoredJacobianCache(def, ws)` (`src/ColoredJacobian/colored.jl`), built once
by `setup`, holds

- the residual as `f!(du, u, t)` (`ResidualFunction(def, ws)`), with the time a
  constant of the differentiation;
- the colored passes (`ColoredPass`), one per batch of colors (below): the
  state seeded once with its batch's colors, the dual-number residual, the
  columns the batch reaches in increasing order and the slot of each column's
  color in the batch; the passes share one residual vector, since an evaluation
  writes each of its rows and a pass reads its partials before the next one evaluates;
- the full pattern, the dense-row assembler (`LateralRows`, or `nothing`),
  which holds the colored pattern (the dense rows reduced to their diagonal,
  §15.8), the colored result and its scatter into the full pattern, the
  color count, and the places of the stored entries whose column no pass seeds.

**The colors.** On a fixed mesh two columns share a row of the pattern exactly when
their cells lie within reach $r$ of a common cell, that is within $2r$ faces of each
other, $r$ the number of faces a cell's rows reach (§15.10). On a fixed mesh of two or
three dimensions whose cells form a lattice, numbered first index fastest, the
cells are colored by a periodic tiling in which any two cells within $2r$ of each
other differ, and column $p$ of a cell's block of $b$ rows takes the color
$k_{\rm cell}\,b+p$, $p=1,\dots,b$. With zero-based lattice indices $(i,j)$ or
$(i,j,k)$ the cell colors are

$$
k_{\rm cell}=(i+2j)\bmod 5,\qquad (i+5j)\bmod 13,\qquad (i+2j+3k)\bmod 7
$$

at $r=1$ and $r=2$ on quadrilaterals and at $r=1$ on hexahedra, in that order. Each is a
perfect tiling of the unbounded lattice by the stencil of the cells within $r$ of
a cell, whose $K$ cells take the $K$ colors, so two cells of one color are more
than $2r$ apart, and the column colors number $5b$, $13b$ and $7b$; a cell
holding its $N_C$ component masses and its energy has $b=N_C+1$.

On a mesh of quadrilaterals that a closure's multipliers move (§11.3.5) a cell's rows
reach two faces, $r=2$, and read the positions of the nodes of the cells within that
reach. Let $b$ count the rows of a cell's block before its multiplier's: $b=N_C+1$, and
$N_C+3$ with the history pair. The cells keep the colors $k_{\rm cell}=(i+5j)\bmod13$ and
their columns $k_{\rm cell}\,b+p$, and the nodes take a tiling of their own. The cells
within two faces of a cell have 24 nodes, in rows of 2, 4, 6, 6, 4 and 2, which tile the
plane; the node of zero-based lattice indices $(i,j)$ takes, for its coordinate along the
$a$-th of the $n_{\rm ax}$ axes that some node moves along, the color

$$
13\,b+24\,(a-1)+1+\bigl[(3i+4j)\bmod 24\bigr].
$$

A multiplier is read by the position rows of its cell's nodes and by the multiplier rows
of the $3\times3$ cells about its own, and the only masses and energies those rows read
are those cells' own. The colors of those cells lie 0, 1, 4 to 9 and 12 on from its own
cell's, so a multiplier costs no color: it takes the first of a cell whose color lies 2 on,
$\bigl[(k_{\rm cell}+2)\bmod13\bigr]\,b+1$. Under a variable cross section the area takes
one color more, and its lateral rate the color of the first cell's first history unknown:
the rows that read the rate, those of the positions, the multipliers and the deformation
gradients, read no history unknown, and the two dense rows, which read both, are out of
the coloring (§15.8). The columns therefore number

$$
n_c=13\,b+24\,n_{\rm ax}+\delta_\chi ,
$$

the pattern's largest row. Under the column closure with the columns along a coordinate
axis one axis moves, $n_{\rm ax}=1$ and $n_c=13(N_C+1)+24$; under the potential closure,
on columns that are rays and under a lateral shrinkage law both do, $n_{\rm ax}=2$. A
coordinate that the closure never moves takes the color 0 (`held_positions`; §15.10): no
pass seeds it, and its one stored entry, its diagonal, is written as zero. The residual
reads that coordinate all the same, so in a color of others its partials would add to
theirs, and the validity check refuses such a coloring.

The lattice is read from the face neighbours alone: the candidate dimensions from the first
cell's neighbours, each checked against every cell's neighbours, a direction
periodic where it wraps. A tiling is kept where it is valid on the colored
pattern itself (every column colored but those of the coordinates the closure never
moves, which have no color, and no two columns of one color stamping
one row) and its count equals the pattern's largest row, the lower bound of any
coloring. Elsewhere SparseMatrixColorings colors the columns greedily, keeping
the best of the vertex orders `COLORING_ORDERS`: on a line, on hexahedra at $r=2$,
those of every moving mesh among them, under a prescribed mesh velocity, on a moving mesh
that carries the deformation gradient, whose rows read the multipliers beside all that
their cell's other rows read and are wider than the tiling has colors, on a mesh that is
not a lattice, and on a lattice where the tiling fails its check (a ring whose
cell count is no multiple of the period, a lattice too thin for the stencil).
`color_count(def)` is the count of the coloring the cache uses. On the Douglas
fir section ($N_C=14$, $b=15$) the tiling takes 75 colors, four batches, on the fixed
mesh at every mesh size, where the greedy coloring takes 90. On the section moving under
the column closure it takes $13\cdot15+24=219$ colors, ten batches, at $20\times10$,
$100\times50$ and $200\times100$ cells; on the pattern of a slab of $20\times10$ cells
with as many components the greedy coloring takes 256. Each stored entry is the same
partial of the same expression under either coloring, so the Jacobian is the same in every bit
where the batch width is the same, and to round-off where it differs, the
compiler contracting a multiply–add differently at another dual-number width.

**Batching.** One dual-number evaluation carries at most `MAX_CHUNK` $=24$
partials. The colors are split into the fewest batches of at most 24, of equal
width $\lceil n_c/\lceil n_c/24\rceil\rceil$, so up to 24 colors cost one
evaluation of the residual at a dual type of that width; the dense reference
(§15.12) uses the same width, so both evaluate the residual at one dual-number
type at every mesh size.

**Reading the Jacobian.** An evaluation writes the state's values into the seeded
state of each pass and evaluates the residual; the pass then walks the stored
range of each of its columns, the entry of row $r$ in a column of slot $s$ reading
element $(r-1)(w+1)+1+s$ of the residual read as a flat array of floats, $w$ the
batch width. Without dense rows that matrix is the Jacobian. With them, the colored result is
scattered into the full pattern through a precomputed index map and the two dense
rows are then written by `LateralRows` (§15.8).

---

## 15.7 What the Jacobian differentiates

The colored Jacobian is the derivative of the residual as executed: every
kernel, every guard and every iteration inside one evaluation is differentiated
by the dual numbers that pass through it. No derivative is written by hand, and
a term added to a kernel enters the Jacobian with it. Three kinds of code inside
the residual need care to keep that derivative correct and finite.

- **Smooth guards.** Every trial-state guard is $C^1$ and exactly the identity
  on the states the tolerances can distinguish (`src/Materials/guards.jl`): the
  trial temperature, the cell temperature smoothly clamped into the property
  bracket $[200,3000]$ K with 1 K transitions, which keeps $\exp(-E/RT)$ finite
  with a finite derivative at zero and negative trial temperatures; the
  one-sided positive part of the masses, exactly zero at and below zero and the
  mass itself above the cell's mass tolerance; the smooth floors of the volume,
  the heat-capacity sum, the conductivity and the porosity; the activation
  switch of the correction. The derivatives are therefore finite at every real
  state, and they are the physical ones on every physical state.
- **The surface energy balance.** Each boundary face solves
  $q_{\rm BC}(T_s)=k(T_s-T_{\rm cell})/d$ (on a mesh of more dimensions $k$ the
  normal conductivity and $T_{\rm cell}$ the cell temperature less the share of the
  cross part, §12.2.1) by a Newton iteration on the plain
  values (`solve_boundary_temperature!`, §12.2; a face that exchanges gas solves its
  coupled balance, §12.2.2); one Newton correction at the
  root, evaluated with the dual numbers, carries the implicit-function
  derivative of $T_s$ with respect to the cell state and the face's outward
  mass fluxes. The blowing models are evaluated in that correction from those
  fluxes, so their derivatives enter exactly.
- **The caloric inversion** (enthalpy form). The temperature of a cell is the
  root of its extended caloric relation (§13). For dual inputs the primal root
  is found by the bracketed Newton iteration on the values, then corrected by
  one Newton step per level of dual nesting, which carries the implicit
  derivatives exactly (`invert_caloric`).

The lateral-rate row differentiates the log-area along the history rates by a
nested `ForwardDiff.derivative` inside the residual; its Jacobian row is
assembled separately (§15.8). Nothing else in the residual iterates: the
non-local recurrences of the physics are algebraic unknowns of the state
(§15.4).

The dense reference equals central differences of the residual over every
column, per entry against each row's largest entry to $10^{-6}$, at the
containment states of §15.12 (`test/jacobian/test_containment.jl`), so the
derivative of the code is also the derivative of the function it computes.

---

## 15.8 Non-local dependence: algebraic rows and the two dense rows

Figure 15 in §15.1 compares the actual sparsity patterns with and without correction and variable cross section. Its purple outlines identify the two global algebraic rows; pale entries separate structural dependencies from the derivatives that are nonzero at the initial state.

A moving mesh's node velocity is the swept integral of the strain rates of every
cell between it and the pinned node, and the radiation reaching a cell is what
every other cell emits and transmits toward it. Eliminated, either would couple
every node or cell to every other one, filling the Jacobian. Both are instead
algebraic unknowns of the state whose rows are local (§15.4): a balance row
reads one cell and its two nodes, besides what the corrections of those nodes
read, and a radiation row reads one cell, its own face and the next face along its
direction (§8.7.4). On a mesh of more dimensions whose closure moves it, the
multipliers stand for the velocities, and a multiplier's row reads the cells around
the nodes of its own cell. The pattern stays
banded on a line, and the coloring stays bounded independently of the cell
count.

What remains dense are the two rows of a variable cross section: the area row
and the lateral-rate row read every cell's history pair, the lateral one also
their rates. One dense row would make every pair of columns conflict, so the
coloring sees them reduced to their diagonal (`dense_rows`, `_colored_pattern`)
and `LateralRows` (`src/ColoredJacobian/colored.jl`) writes them after the
colored pass. Every dependence of the two rows on the state passes through six
column sums

$$
\boldsymbol s=\Bigl(\textstyle\sum_i G_i,\ \sum_i m_{{\rm dry},i},\ \sum_i\dot G_i,\ \sum_i\dot m_{{\rm dry},i},\ \theta_A,\ A\Bigr)
$$

over the live cells, with $(G_i,m_{{\rm dry},i})$ cell $i$'s history pair and
$(\dot G_i,\dot m_{{\rm dry},i})$ its rates (`lateral_rows`), so each entry is

$$
\frac{\partial f_\ell}{\partial u_c}=\sum_{q=1}^{6}\frac{\partial f_\ell}{\partial s_q}\,\frac{\partial s_q}{\partial u_c},
\qquad \ell\in\{A,\theta_A\},
$$

with $f_\ell$ the residual of row $\ell$, $\partial f_\ell/\partial s_q$ by forward
differentiation of the six-number function, $\partial(\sum\dot G)/\partial u_c$ and
$\partial(\sum\dot m_{\rm dry})/\partial u_c$ the column sums of the live history rows of
the colored Jacobian, which the colored pass gets exactly, and the remaining
$\partial s_q/\partial u_c$ unit vectors. On a mesh of quadrilaterals the sums run
over every cell of the mesh and the two rows are written alike.

To the other rows the area and the lateral rate are ordinary columns of the
pattern. The cell rows and the radiation rows read the area, through the volumes
and the face areas, and a line's balance rows both. On a mesh of quadrilaterals the
rows of the node positions, of the multipliers and of the deformation gradients
read both: every node's velocity reads $\theta_A$ through the law's stretch
(§11.3.3), and the metrics of a planar section read the area through its depth. The
metrics of a meridian section do not, and every entry of the area but that of its own
row is zero there.

Where a tiling colors the columns of a moving mesh (§15.6), the area takes one color
of its own and the lateral rate the color of the first cell's first history unknown,
the pair's $G$: no row that reads the rate reads a history unknown, but for the two
dense rows, which the coloring does not see. On a slab and on a meridian section of
$20\times10$ cells of three components the tiling has 127 colors, the pattern's
largest row, where the greedy coloring takes 141.

---

## 15.9 The linear solve of W: the union, KLU, UMFPACK and the split

The linear solve of $W$ is the default of the mesh and of its state,
`default_linear_solver(topology, layout)` (`src/Integration/linear_solve.jl`):
`StructuredKLU()` on a line; on a mesh of two or three dimensions `SplitUMFPACK()` where
the mesh moves and its state holds the closure's multipliers (§11.3.5), under the column
closure and the potential closure alike, and `StructuredUMFPACK()` on a fixed mesh and
under a prescribed mesh velocity. The first and the last are factorizations applied to
$W$ on the entries of $W$ that have counted at some step of the solve; the split factors
two blocks of the matrix on those entries and iterates on the whole of it. A policy
built with any of the three keeps it on every mesh (§15.5.1).

$W$ has the structure of the Jacobian's prototype, which holds every entry the
connectivity allows, most of which are zero at any one step, and a sparse
factorization factors a stored zero like any other entry, so factoring $W$ on that
structure carries the fill of entries that never matter. A mass matrix that is not
a multiple of the identity is a `Diagonal` of a `LumpedMass`, which forms $W$ in
place: the Jacobian's stored values, with $1/(\gamma\Delta t)$ taken from the
diagonal of the rows with a time derivative.

The cache keeps the union of the prototype's entries that have counted in this
solve, with the diagonal, and copies each fresh $W$ into a matrix of that
structure. An entry outside the union that counts grows it. The union only grows,
so its size alone tells the factorization that the structure changed, and the
growths stop once every entry that counts has appeared. A $W$ that stores part of the
prototype's entries, as one formed by a sparse broadcast stores only those that compute
to nonzero, is taken as it is by a filter that keeps its copy of the structure; an entry
outside the prototype is an error, and so is a $W$ with another number of stored entries
under the default split solve, whose filter reads $W$'s own structure (below).

**`StructuredKLU`.** The inner KLU refactors a $W$ within the union numerically,
and the grown structure is factored afresh, pivots included, on the solve's one
ordering: AMD of the prototype's pattern, taken once when the cache is built, with
KLU's block triangular form of each union. The ordering is a symmetric
permutation and the union holds the diagonal, so the diagonal is a transversal of
every union. A row of a nonsingular $W$ with a zero on the diagonal then never
stands in a block of one: a transversal of its nonzeros moves that row along a
cycle, and the cycle lies in one block. The inner KLU reduces no stored zeros of
its own, which would break the union's signal. KLU calls no BLAS.

**`StructuredUMFPACK`.** The factorization is UMFPACK's multifrontal LU, from
SuiteSparse as SparseArrays bundles it. Each grown union is analysed and factored
afresh: UMFPACK orders its columns by AMD of the union's own pattern under its
symmetric strategy, set explicitly, which orders the rows as the columns and
prefers diagonal pivots, and which the union's diagonal allows. A $W$ within the
union is factored numerically on the union's analysis, its pivots chosen afresh.
The symbolic and numeric objects a growth or a factorization supersedes are freed
at once (`finalize`): the collector does not count the memory UMFPACK holds and
would leave them to a later pass. UMFPACK has no block triangular form, so on a
union that KLU splits into many blocks it factors the whole, and there KLU is the
faster: on the Douglas fir section's unions of the first seconds of exposure, its mesh
fixed (User Guide §11.4.2). The constructor takes no option.

**`SplitUMFPACK`.** The unknowns are the mesh's, $m$, or the physics', $p$
(`bind_mesh_unknowns!`): the mesh's are the node positions, the closure's multipliers
(the node velocities under a prescribed mesh velocity) and, where the state carries them,
the cells' deformation gradients; the physics' are every other. The union holds four
blocks of $W$,

$$
W=\begin{pmatrix}W_{pp}&W_{pm}\\ W_{mp}&W_{mm}\end{pmatrix}.
$$

$W_{pm}$ is what the physics' rows read of the mesh, the node positions above all. It is
weak, and factored with the rest it fills: on the Douglas fir section moving with its
grain at $20\times10$ cells the factors of the whole union hold 386,000 entries at 1 s and
559,000 at 60 s, where those of $W_{pp}$ hold 155,000 and 284,000 and those of $W_{mm}$
24,500 and 24,600 (User Guide §11.4.3). The
split factors $W_{pp}$ and $W_{mm}$ apart, by UMFPACK, keeps $W_{mp}$ as a matrix and
leaves $W_{pm}$ out of both factorizations. A coordinate that the closure never moves
stands in $W_{mm}$ by its diagonal alone (§15.10).

A solve is GMRES on the union, from zero and without restart, right-preconditioned by the
block triangular solve

$$
\boldsymbol x_p=W_{pp}^{-1}\boldsymbol b_p,\qquad
\boldsymbol x_m=W_{mm}^{-1}\bigl(\boldsymbol b_m-W_{mp}\,\boldsymbol x_p\bigr),
$$

$\boldsymbol b$ the right-hand side and $\boldsymbol x$ the solution, with the residual
measured in the norm

$$
\lVert\boldsymbol v\rVert_\tau=\Bigl[\sum_i\Bigl(\frac{v_i}{|w_{ii}|\,\tau_i}\Bigr)^{2}\Bigr]^{1/2},
$$

each row in units of its diagonal times its absolute tolerance $\tau_i$ (of the tolerance
alone where the diagonal is zero); under a right preconditioner the units of the unknowns
cancel. The iteration stops where its estimate of
$\lVert\boldsymbol b-W\boldsymbol x\rVert_\tau$ has fallen to `SPLIT_TOLERANCE` $=10^{-9}$
of $\lVert\boldsymbol b\rVert_\tau$, in at most `SPLIT_PRODUCTS` $=10$ products with the
union. The estimate is the residual in exact arithmetic alone: it holds neither the
round-off of the products and of the sum that forms the solution nor a basis that has
lost its orthogonality. The solve therefore forms the solution's own residual with one
product more and keeps the solution only where
$\lVert\boldsymbol b-W\boldsymbol x\rVert_\tau\le10^{-8}\,\lVert\boldsymbol b\rVert_\tau$
(`SPLIT_ACCEPT`). A solve that the iteration serves takes from two to eleven products, a
right-hand side of zeros none.

The preconditioner solves the mesh's rows exactly, so after any number of products the
residual in them is a multiple of the right-hand side's. A cell's deformation gradient,
whose rate follows its nodes' rates, therefore follows their positions to round-off
whatever the tolerance the iteration stops at.

A solve whose iteration has not converged in its products, whose solution the check
refuses, or whose blocks do not factor, factors the whole union, as `StructuredUMFPACK`
does, and takes its solution from those factors, and so do the other solves of the same
$W$, without a product. A solution that reaches the integrator thus either meets the bound
of the check or comes from a factorization of the whole union. `sol.statistics` counts the
products, the checks' among them (`linear_products`), and the matrices factored whole
(`whole_factorizations`). On the Douglas fir section with its grain, moving over 600 s at
`reltol = 1e-7` and a pressure tolerance of 10 Pa, a solve that the iteration serves takes
4.99 products on average at $20\times10$ cells and 5.02 at $40\times20$, 6 at most; one of
1,308 matrices is factored whole at $20\times10$ and none of 1,448 at $40\times20$; and the
largest $\lVert\boldsymbol b-W\boldsymbol x\rVert_\tau/\lVert\boldsymbol b\rVert_\tau$ of a
solve is $6.3\times10^{-9}$ and $1.0\times10^{-9}$. At $100\times50$ and $200\times100$ cells
a solve takes 5.04 and 4.97 products on average and 6 at most, none of 1,734 and 2,007
matrices is factored whole, and that largest ratio is $1.0\times10^{-9}$ at both, the
tolerance the iteration stops at; in the Euclidean norm it is $3.5\times10^{-9}$ and
$4.4\times10^{-9}$.

At a growth of the union both blocks are analysed and factored afresh under the symmetric
strategy, their former factors freed first. $W_{mm}$ is ordered by AMD. $W_{pp}$ is
analysed under AMD and under METIS, the analysis that counts fewer entries of $L$ and $U$
is kept, and the other is freed before the numerical factorization; the whole union, where
a solve factors it, is ordered the same way. The count compared is that of the symmetric
strategy's analysis (`UMFPACK_SYMMETRIC_LUNZ`). UMFPACK's estimates of the factors' entries
bound any pivot sequence: on the physics' block of a moving mesh they are loose by an order
of magnitude and rank the two orderings the wrong way. Which ordering has the fewer entries
changes with the union, and by how much: on the section moving without its grain at
$100\times50$ cells, $W_{pp}$ takes 42.4 million entries under AMD and 10.2 million under
METIS at the start of the exposure (a step of 0.02 s), and 20.8 and 16.2 million at 10 s
(0.08 s). A $W$ within the union is
factored on the analyses at hand, its pivots chosen afresh.

Named on a mesh at rest, and in a direct `OrdinaryDiffEq` solve, where nothing tells the
solver which unknowns are the mesh's, every unknown is the physics' and $W_{pp}$ is the
whole union: a solve whose first product converges takes two, the iteration's and the
check's.

**What the filter keeps.** $J$ and $W$ are two arrays on the prototype's structure, 16 B a
stored entry each. The union filter keeps a copy of that structure, 16 B an entry more, a
bit an entry that marks the union, and at most three numbers an unknown: 90.8 MB for the
5.56 million entries of the Douglas fir section on a fixed mesh of $100\times50$ cells. The
filter of the solve that `default_linear_solver` gives a mesh whose solve splits keeps no
copy. It reads the structure of the integrator's own $W$, which under the mass matrix of a
state's layout holds the prototype's stored entries at every solve, and takes the same
steps and values as one with a copy: on the section moving at $20\times10$ it holds 0.13 MB
beside a $W$ of 9.5 MB.

Where the factorization is singular (the whole union's, under the split), or the
right-hand side is not finite, each of the three structured solvers fills the solution
with NaN and returns `Infeasible` (UMFPACK's singular factor is not
back-solved). The integrator reads that code. `Rodas5P` refuses the step at the first
linear solve that fails, without an error estimate. Under `KenCarp4` and `FBDF` the Newton
iteration fails: it starts again on a fresh Jacobian where the one it held was of an
earlier step, and otherwise the step is refused. A refused step is taken again, shorter;
at a fixed step the solve ends (§15.5.4).

On a reacting deck most of the entries that reach $W$ are products of a rate and a
mass far below anything the solve resolves, and a union of every nonzero would
carry their fill to the end of the solve. A solve therefore binds its per-row
absolute tolerances $\tau$ to the cache, and an entry $w_{ij}$ outside the union
counts unless

$$|w_{ij}|\,\tau_j\le\varepsilon\,|w_{ii}|\,\tau_i,$$

with $\varepsilon$ the machine epsilon. To first order, with the pivots on the
diagonal, such an entry moves unknown $i$ by $|w_{ij}x_j/w_{ii}|$, which is at most
$\varepsilon|x_j|/\tau_j$ of that unknown's tolerance. The row's scale cancels and
the tolerances carry the unknowns' units, so the test depends on the units of
neither. An entry of a row with a zero diagonal, and a value that does not compare,
counts. A growth takes in every entry above a thousandth of the bar, so that an entry
on its way up does not grow the union at every step. Nothing else about $W$ changes:
an entry in the union stays there whatever its size, and a direct `OrdinaryDiffEq`
solve, which binds no tolerances, factors every nonzero. The accuracy this leaves
is that of the exact $W$ to within the scatter of a 0.1 % change of the tolerances,
measured against a reference with both tolerances 100 times tighter on the Douglas
fir deck in both energy forms.

**BLAS threads.** UMFPACK's dense kernels, like those of CHOLMOD's supernodal
factorization and solve and of SPQR, run on the process's BLAS, and the last bits
of their results follow its thread count. Every sparse factorization the package
makes on a mesh of two or three dimensions runs inside one guard that holds the
count at one thread (`_on_one_blas_thread`, `src/Closures/potential.jl`):
the analyses and numerical factorizations of `StructuredUMFPACK` and of `SplitUMFPACK`,
both blocks' and the whole union's, and the closure's factorization and solve of
$D\,W^{-1}D^{\mathsf T}$ and its rank check
(§11.3.5). The first factorization to enter reads the count and sets one thread
unless it is one already; the last to leave sets the count it found back, after a
throw as well. The count is the process's, so concurrent solves on threads share
the guard, and while a factorization runs the process's other BLAS calls run on one
thread too. UMFPACK's back-solve calls no BLAS, and neither do the products and the sums
of the split's iteration. A result on a mesh of two or three
dimensions therefore does not depend on the BLAS thread count or on the process's
pinning, and repeated solves are bit-identical.

The tests check that the union is smaller than the prototype, that each growth makes
one factorization on the one ordering, that every $W$ on the union is factored as it
stands, that the test on an entry changes with neither a row's scale nor an unknown's
units, and that repeated solves are bit-identical under `StructuredKLU()`,
LinearSolve's `KLUFactorization()` and `UMFPACKFactorization()`, on fixed and moving
meshes and under in-depth radiation, and under `StructuredUMFPACK()` on a moving
mesh; that `StructuredUMFPACK` analyses every union under the symmetric strategy
with AMD and frees the factors it supersedes; that the three structured solvers fill the
solution with NaN on a singular $W$ and on a right-hand side that is not finite and
refuse an entry outside the prototype; that a factorization inside the guard sees
one BLAS thread and leaves the count it found, after a throw as well; and that a
solve under `StructuredUMFPACK` at four BLAS threads gives the bits of the same solve
at one, on a matrix whose factorization outside the guard differs between the two
(`test/integration/test_policies.jl`).

On small matrices the same file checks of the split that its two factored blocks and
$W_{mp}$ are the union's own and that the preconditioner is their block triangular solve;
that a row's scale is its diagonal times its tolerance; that a solution whose iteration
converged is kept after one product more; that an iteration that does not converge in its
products, a solution whose own residual is above `SPLIT_ACCEPT` though the estimate has
passed `SPLIT_TOLERANCE`, and a block that does not factor each lead to the whole
factorization, which serves the other solves of the same $W$ without a product; that the
physics' block takes the ordering whose analysis counts fewer entries and the mesh's AMD;
that a direct `OrdinaryDiffEq` solve takes two products a solve; and that a filter
without a copy of the structure gives the union, the solutions and the counts of one with a
copy in every bit. In the full tier `test/multid/test_split_solve.jl` holds whole solves of
moving meshes over 20 s to `StructuredUMFPACK()`'s: three slabs of up to $40\times20$
cells, one of them heated over half its width, a meridian section, a sector, a slab between
slip walls under the potential closure, a box of hexahedra, and a slab and a meridian
section that carry the deformation gradient. Every field of the end state agrees within a
hundred times the relative tolerance of its largest value, the step counts within the
larger of 20 and 3 %, every solution's own residual is within $10^{-8}$ and no matrix is
factored whole; the slab of $20\times10$ cells is solved once more with every matrix
factored whole, to the same end state.

Another LinearSolve factorization is selected by passing a policy built with it
(`integrator_policy = default_policy(UMFPACKFactorization())`,
`integrator_policy = fbdf_policy(KLUFactorization())`). It factors $W$ as the
integrator forms it, on the prototype's structure, with no union and outside the
guard: under `UMFPACKFactorization()` the last bits follow the process's BLAS
thread count.

---

## 15.10 The sparsity pattern from connectivity

`jacobian_pattern(def)` (`src/ColoredJacobian/pattern.jl`) builds the
structural pattern of $J$ from the connectivity alone: the cells within a reach
of each cell, their nodes, and the nodes' cells. It is not traced from the code;
§15.12 tests that it contains the dense reference. The reach of a cell row is two
faces where a kernel reads a neighbour's neighbour (the inventory fluxes relative
to the mesh, whose face states are reconstructed from two cells upwind; the
cross-diffusion part of conduction in more dimensions, which reads the
neighbours' least-squares gradients and, through their transmission images, the
conductivities of the neighbours' neighbours), one otherwise. The gas transport reads
the two cells of each face alone, on every mesh, and adds no reach. On a fixed mesh of
more dimensions on the two-point path of §13.7.1 conduction has no cross part, and the
cell rows reach their face neighbours alone, with gas or without it; off that path,
where conduction keeps its cross part, they reach the cells within two faces.
`setup`'s choice of the conduction's form decides it (`jacobian_pattern` reads the
kernel's type). The material's frames
change no reach. On a fixed mesh a frame is a function of the reference position, evaluated
once per face. On a moving mesh it reads the positions of its face's own nodes and of the
nodes of its two cells, and under a lateral shrinkage law the area, all of which the rows
of every cell that reads the face reach without it: a planar and a meridian section of
4 × 4 cells that move under the column closure, one side at a prescribed temperature, have
the same pattern of 3,540 entries and the same 66 colors with the conductivity given per
axis as with one value. The quadratic fit of a cell beside a held face reads the cells its fit over
the neighbours reads, the prescribed temperatures being data, not state (§13.6.4).
`test/multid/test_gas.jl` asserts the pattern of reach 1 and 25 colours, the tiling's
$5b$ with $b=5$ (§15.6), on an open-sided box of quadrilaterals that moves gas, under
each transport law and in both energy forms, and of reach 2 and 60 colours, the
greedy coloring's, on the same box sheared by 0.5°.

- **A cell row** (a mass, the energy state, the history pair) reaches the
  masses, energy states and history pairs of the cells within the reach and, on
  a moving mesh, the positions of their nodes: conduction reads the neighbouring
  cell centres, the concentrations the neighbours' volumes, the relative fluxes
  everything the corrections of the cell's nodes read; under a prescribed mesh
  velocity with relative fluxes, also the velocities of its nodes. On a moving mesh of
  more dimensions conduction keeps its cross part and the reach is two faces. On a line
  a cell row reads every radiation row of its two faces, and under a variable cross
  section, on a line and on a section, the area.
- **A radiation row** of face $f$ reaches its own family at $f$ and at the next face
  upstream along its direction (toward the exposed face for $I^-$ and the beams,
  toward the back for $I^+$), the other thermal family at $f$, and at the back face,
  for $I^+$, every beam arriving there (`radiation_reach`, §8.7.4); the unknowns of
  the cells on either side of its face (their temperatures and masses, through the
  emissive power, the absorption coefficient, the exposed cell's emissivity and the
  absorptivity a beam enters at); on a moving mesh the positions of nodes $f-1$ to
  $f+1$; and the area.
- **A node-position row** reaches its node's velocity, or, when the closure's
  unknowns are the cells' multipliers, the multipliers of the cells around the
  node and the positions of their nodes, and under a variable cross section the area,
  which every metric reads, and the lateral rate, which every node's velocity reads.
- **A velocity row** reaches its node's velocity and position; on a line a
  balance row also reaches the velocity and position of its cell's other node,
  its cell's masses and energy state (through the strain rate), the area and the
  lateral rate, and under an equidistribution correction what the corrections
  of its cell's two nodes read: the positions of the nodes of the cells beside
  it.
- **A multiplier row** reaches the multipliers of the cells that share a node
  with its cell, the positions of their nodes, and its cell's masses and energy
  state; a **deformation-gradient row** also reaches the velocities of its
  cell's nodes, or the multipliers and node positions those velocities read. Under a
  variable cross section either also reaches the area and the lateral rate.
- **The cross-section rows**: the area row reaches every cell's history pair and
  the area, the lateral-rate row everything the history rows reach, the history
  pair, the area and the lateral rate.

Every row holds its diagonal. The pattern is fixed for a solve: dead rows keep
their entries and take zero values (§15.11). The mass row and the mass column of a
component a cell does not hold (§12.8.4) keep their diagonal only: the state mapping
reads that mass as exactly zero, so no row depends on its column, and its row is an
identity row (§15.3.2). The connectivity pattern is built first and these entries are
then removed from it, which also removes them from the coloring: an inert substrate
that holds one component of a sample's several carries one coupled mass row per cell.

The row and the column of a node's coordinate that the closure of a mesh of more
dimensions never moves keep their diagonal only as well (`held_positions`): both
coordinates of a pinned node, the one across columns that lie along a coordinate axis, and
the one a slip wall, a symmetry plane or the axis of revolution holds. Under a lateral
shrinkage law every node moves along the lateral axis, and no coordinate along it is left
out; where a held direction lies along no coordinate axis, as on columns that are rays,
none is left out at all. The coordinate's row is zero at every state, so its increment is
zero in every stage of a step and its column multiplies nothing. The residual reads the
coordinate, so its partials are not zero: the dense reference of §15.12 holds them, and
the tests that compare the two on a moving mesh of more dimensions set those columns
aside, after asserting that the coordinate's row of the reference is zero
(`test/helpers/containment.jl`). `test/multid/test_held_positions.jl` solves the system of
one step with those columns and without them, and the two increments agree to $10^{-8}$ of
the step's tolerance.

Radial meshes (cylindrical and
spherical coordinates) share the planar mesh's pattern, colors and bandwidth, and
a meridian section shares those of the planar mesh of quadrilaterals on the same
topology whose closure holds the same coordinates: its metric reads the same nodes, and
the mirror datum reads the normal of the cell's own face, which adds no entry.
For two components on 12 cells the half-bandwidth is 5 on a fixed mesh, 7 under
radiative transfer with a diffuse heater, 9 on a moving mesh, 13 on a moving mesh
under radiative transfer and 14 with the equidistribution correction (measured with
the script of §15.12); it is constant in the cell count.

---

## 15.11 The Jacobian through deactivation

Deactivation (§14.3) and element death (§14.5) mask rows of the layout and leave
the state length and the pattern unchanged. The Jacobian of a dead differential
row is a zero row and that of a dead algebraic row the unit row $e_r^{\mathsf
T}$; the entries of live rows in dead columns are zero, since the kernels skip
every face beyond the live cells and the boundary conditions act on the live
faces. The preparation, the coloring, the integrator's matrices and the linear
solver's union structure all carry through every event, and $W$ splits into the
live block and scaled identity rows.

The tests apply `deactivate!` to the state and compare the colored Jacobian
with the dense reference afterwards: a single transfer on fixed and moving
meshes, a run merging into the cell beneath, a run through a layer's innermost
cell into the substrate, a merge under a variable cross section, and an exposed
cell deactivated under in-depth radiation, where the exposed face becomes the
receiver's far face. In every case the pattern contains the dense Jacobian and
the two agree per entry to $10^{-12}$ (`test/deactivation/test_deactivation.jl`,
`test/jacobian/test_containment.jl`). Element death on a 3 × 3 mesh leaves the
pattern unchanged and containing the Jacobian (`test/multid/test_element_death.jl`).

---

## 15.12 The dense reference and the containment tests

`dense_jacobian(def, ws, u, t)` (`src/ColoredJacobian/oracle.jl`) differentiates
every column of the residual by forward mode, without the pattern or the
coloring, in batches of the colored Jacobian's width. It is the reference: it
differentiates the same `residual!` the integrator integrates.

- `missing_entries(J_ref, pattern)` lists the nonzero entries of the reference
  that the pattern does not contain, empty when the pattern contains it.
- `compare_entries(J, J_ref; rtol = 1e-12, atol = 0.0)` compares each entry (row $r$,
  column $c$) with a row-magnitude floor,

  $$
  |J_{rc}-J^{\rm ref}_{rc}|\le \mathrm{atol}+\mathrm{rtol}\,\max\bigl(|J^{\rm ref}_{rc}|,\ \max_{c'}|J^{\rm ref}_{rc'}|\bigr),
  $$

  and returns `(passed, max_abs_dev, worst_ratio, worst_index)`. An entry of
  either matrix that is not finite fails the comparison: `worst_ratio` is then
  `Inf` and `worst_index` the first such entry, row by row. The rows of a
  pyrolysis Jacobian span many orders of magnitude (an Arrhenius mass row above
  a velocity row), so a single global normalization would let a wholly missing
  small-magnitude row pass behind the matrix maximum; with the row floor a
  missing entry cannot hide in its own row, while round-off at a true zero of a
  stiff row stays within $\mathrm{rtol}$ times the row's maximum.

The containment tests (`test/jacobian/test_containment.jl`) require, at every
state they visit, a finite residual and reference, a pattern that contains the
reference, a colored Jacobian with the pattern's structure, and per-entry
agreement to $10^{-12}$. They cover fixed and moving columns of a PMMA-like and a
permeable wood-like material without radiation, with surface absorption and with
radiative transfer, in both energy forms, at uniform hot, hot and gas-heavy,
partially decomposed and mixed reacting states and at trial states outside the
physical domain; the chain-rule regimes of the smooth reaction gates and of
permeability mixing; the cross section's back-reaction; radial meshes and a
prescribed mesh velocity; the states after a deactivation; the boundary mass
flux on the energy row; and a surface absorptivity and an emissivity that depend
on temperature. `test/multid/test_gas.jl` adds the gas on fixed meshes of more
dimensions: an open-sided box of quadrilaterals, the same box sheared by 0.5°, a meridian
section from the axis, a box of hexahedra, the open-sided box of a wood with its
conductivity, permeability and gas transfer coefficient per material axis, and an annulus
of that wood under rings about its centre, under the lumped law, the lumped law with
Darcy flow and the dusty-gas law, in both energy forms, at the start, mixed, hot,
negative-mass, near-vacuum and emptied-cell states, with the colored Jacobian equal to
the reference to $10^{-10}$ per entry, and five decks that move gas on a mesh the column
closure moves, to $10^{-12}$; `test/multid/test_checks.jl`, `test_convected_frames.jl`,
`test_lateral.jl` and `test_moving_tiling.jl` compare the two to $10^{-12}$ on other meshes
that move, under convected frames and under a lateral shrinkage law among them. Where a
closure moves the mesh these comparisons set aside the columns of the coordinates it never
moves, which the pattern leaves out (§15.10).
`test/jacobian/test_radiative_containment.jl` adds the radiation
rows with diffuse, collimated and cone heaters, mirror and open backs, on fixed and
moving meshes, and their allocations. The interfaces of a problem are covered beside
their kernels: a finite contact conductance and a seal at physical and trial states
(`test/kernels/test_contact.jl`), regions that hold different components, whose masked
pattern still contains the reference (`test/integration/test_component_masks.jl`), face
parameters of position and time along a moving face (`test/boundary_conditions/test_at_face.jl`),
and a radiative-transfer column entering at the line's first face, whose residual and
Jacobian mirror those of one entering at its last (`test/integration/test_both_ends.jl`).
The dense reference itself equals central differences (§15.7). The pattern tests (`test/jacobian/test_pattern.jl`) check the color
counts and the per-entry comparison's behaviour on a stiff row above a small
one.

The same checks run from a script through `Pyrolysis.Internal`:

```julia
using Pyrolysis
using Pyrolysis.Internal: jac_prototype, jacobian!, dense_jacobian, missing_entries,
    compare_entries, state_length, is_differential
using SparseArrays

solid = SolidComponent(:solid, ρ = 1190.0, φ=.3, c = 1420.0, k = 0.21, ε = 0.86, α = 2.0, λ = 1e-6)
gas = GaseousComponent(:gas, M = 0.1, c = 1500.0, k = 0.02,)
material = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),

    name = :slab,
    components = (solid, gas),
    reactions = (Reaction(:pyrolysis, 1 => 2, A = 8.5e12, E = 188e3, h = 870e3),),
)
problem = PyrolysisProblem(
    mesh = uniform_mesh(1e-3, 12),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(100e3) + RadiativeBC(T_inf = 300.0),
            bottom = AdiabaticBC(),
        ),
        mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
    ),
    T_initial = z -> 600.0 + 2e5 * z,
    tspan = (0.0, 10.0),
)

for (name, kw) in (
    ("fixed", (;)),
    ("fixed, transfer", (radiation_model = RADIATIVE_TRANSFER,)),
    ("moving", (use_ale = true,)),
    ("moving, transfer", (use_ale = true, radiation_model = RADIATIVE_TRANSFER)),
    ("moving, deactivation", (use_ale = true, deactivation = true)),
)
    cp = setup(problem; kw...)
    J = jac_prototype(cp.jacobian)
    jacobian!(J, cp.jacobian, cp.u0, 0.0)
    Jd = dense_jacobian(cp.def, cp.ws, cp.u0, 0.0)
    rows = rowvals(J)
    bandwidth = maximum(abs(rows[k] - c) for c in axes(J, 2) for k in nzrange(J, c))
    println(rpad(name, 22), state_length(cp.def.layout), " rows (",
            count(!, is_differential(cp.def.layout)), " algebraic), half-bandwidth ",
            bandwidth, ", ", cp.jacobian.n_colors, " colors, ",
            length(missing_entries(Jd, cp.jacobian.pattern)), " missing, passed = ",
            compare_entries(Matrix(J), Jd; rtol = 1e-12).passed)
end
```

It prints

```
fixed                 36 rows (0 algebraic), half-bandwidth 5, 9 colors, 0 missing, passed = true
fixed, transfer       62 rows (26 algebraic), half-bandwidth 7, 13 colors, 0 missing, passed = true
moving                62 rows (13 algebraic), half-bandwidth 9, 13 colors, 0 missing, passed = true
moving, transfer      88 rows (39 algebraic), half-bandwidth 13, 17 colors, 0 missing, passed = true
moving, deactivation  62 rows (13 algebraic), half-bandwidth 14, 21 colors, 0 missing, passed = true
```

---

## 15.13 Comparison with reference solvers

Time-integration choices control how reaction, transport and changing
geometry interact within a step. The 1D comparisons in §1.6.5 concern those
updates and their error controls. Computational cost is meaningful only
after the physical problem, output workload and required accuracy agree.

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Thermal update | adaptive stiff mass-matrix integration | Crank–Nicolson in primary direction | directional semi-implicit enthalpy solve | Crank–Nicolson wall conduction |
| Reaction/geometry coupling | states in the coupled system | component and element updates | direct mass update with corrections; iterative equation coupling | reaction, grid and thermal substeps |
| Match before comparing | tolerances and step limits | time step and element sizes | time step, convergence controls and sweep direction | wall substeps and external-flow coupling |

### 15.13.1 ThermaKin2Ds

TK §3 specifies Crank–Nicolson in the primary direction and explicit
transverse integration, and states timestep criteria and element-size
adjustment. This differs from our adaptive mass-matrix integration with
geometry in the coupled state. Compare time-step refinement and element-size
changes together: the formal properties of the time scheme alone do not
determine error or cost for a reacting, deforming sample.

### 15.13.2 Gpyro V2

V2's [driver](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_pyro.f90#L19-L151) iterates condensed-species,
gas-pressure, gas-species and condensed-enthalpy updates according to the
enabled physics and convergence flags. Condensed masses are updated directly;
when a reaction would make a species mass negative, the
[correction routine](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_mass.f90#L495-L742) adjusts the
relevant reaction rates (GP §6.5). Mesh volume follows mass and bulk density
when deformation is enabled (§11.9).

The thermal unknown is condensed sensible enthalpy, inverted to temperature
after the directional tridiagonal solve (GP §6.8;
[`SOLID_ENTHALPY_SOLVER`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_thermal.f90#L15-L117)).
The selected direction is implicit and transverse contributions are explicit;
their stability restriction remains relevant in multiple dimensions (V2
user guide §6.2; §13.11.2 here). Parallel loops use OpenMP in these source
paths. This describes the implementation, without establishing a speedup
for a particular workload.

### 15.13.3 FDS

The FDS mathematical model's one-dimensional heat-transfer appendix
describes Crank–Nicolson conduction. FDS 6.11.0 `wall.f90` includes solid
substeps, reaction evaluation, coordinate updates and layer remeshing, coupled
to the CFD calculation. Our standalone condensed-phase system instead
integrates the supported mass, energy and geometric unknowns together.
Different coupling, tolerances, outputs and timing boundaries must be
accounted for before comparing computational cost (§18.1.3).

### 15.13.4 Sources and numerical evidence

TK §3 specifies its integration and size-adjustment procedure. GP §§6.5,
6.8 and V2 user guide §6.2 are checked against the linked V2 driver and
solvers. The FDS heat-transfer discretization is checked against its
[Crank–Nicolson coefficients and tridiagonal solve](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90#L2849-L2917).
Our default policy is in `src/Integration/policy.jl`; the state Jacobian
uses colored forward-mode automatic differentiation (§15.5).

The verification studies retain independent temporal refinements while each
solver uses its native integrator (§18.1.3). Their cost comparisons pair each
external run with each code's cheapest configuration at least as accurate.
User Guide §§8.3 and 12.6 covers tolerance and step-size studies.

---

## 15.14 Worked summary of the discrete system

The integrator advances, for each live cell $i$, component $j$ and node $n$,

$$
\frac{dm_{j,i}}{dt}=\omega_{j,i}\tilde V_i+\dot M_{j,i},\qquad
\frac{dT_i}{dt}=\frac{E_i-\sum_j h_j(T_i)\,\dot M_{j,i}}{C_i}
\quad\Bigl(\text{or }\ \frac{dH_i}{dt}=E_i+\sum_j \omega_{j,i}\tilde V_i\,h_j(T_i)\Bigr),
$$

$$
\frac{dz_n}{dt}=w_n,\qquad
0=A_{i+1}(w-c)_{i+1}-A_i(w-c)_i-(\theta_i-\theta_A)V_i,\qquad
0=I^-_d-\big[\mathcal B_i+(I^-_u-\mathcal B_i)\,e^{-\tau_i/\bar\mu}\big],
$$

with, under radiative transfer, the upward and beam counterparts of that radiation row
and its boundary rows (8.5), the cross-section rows under a variable cross section and
identity rows on the dead rows, as $\mathsf M\,d\boldsymbol u/dt=\boldsymbol f(\boldsymbol u,t)$.
The velocity rows above are a line's. A mesh of two or three dimensions that a closure
moves has in their place one multiplier $\phi_i$ per cell, whose row is the cell's volume
balance

$$
0=\sum_f s_{i,f}\sum_q\mathbf s_{q,f}\cdot\mathbf w_q-(\theta_i-\theta_\perp)V_i,
$$

$\mathbf w_q$ the velocity of the face's $q$-th node, a function of the multipliers of the
cells around it (§11.3.5), and $\theta_\perp$ zero without a lateral-shrinkage law; under a
prescribed mesh velocity the node velocities are the unknowns and their rows hold them at
the velocity given (§11.7.7, §15.4). The Jacobian
$J=\partial\boldsymbol f/\partial\boldsymbol u$ of the system is the colored
forward-mode derivative of the whole residual on the connectivity pattern, with
the two dense rows of a variable cross section assembled from six column sums;
each stage solves a linear system in
$W=J-\mathsf M/(\gamma_{\rm RK}\Delta t)$ on the union of the entries that count, by
default factored whole by KLU on a line and by UMFPACK on a fixed mesh of two or three
dimensions and under a prescribed mesh velocity, and split where a closure's multipliers
move the mesh, the physics' and the mesh's blocks factored apart by UMFPACK within an
iteration on the whole (§15.9); accepted states pass the domain test; and the whole
construction is checked against the dense forward-mode reference.

---

## 15.15 Limitations and open issues

- **Meshes of more dimensions.** The layout, the pattern,
  the coloring, the residual and the integration handle `Mesh{2}` and `Mesh{3}`
  meshes, planar and, on quadrilaterals, meridian sections, fixed or moving in the
  ways of §1.2.2, but in-depth radiation, the
  equidistribution correction and deactivation are a line's; on a moving mesh of more
  dimensions gas transport, the material's frames and the variable cross section run on
  quadrilaterals under the column closure alone, and a pooling film does not run; the
  gas flux is two-point and refused on a mesh that starts skewed by more than 1° against
  the transport's tensors, and a solve on a moving mesh ends where the rows tilt or
  alternate too far, limits that do not bound the flux's error (§13.6.1); and one
  verification case covers hexahedral meshes, fixed (V-HC-13).
- **The time derivative.** No policy differentiates the residual in time
  alone by dual numbers; where the residual reads the time, its time derivative
  is a finite difference.
- **Jacobian cost.** One Jacobian costs one dual-number residual per batch of up
  to 24 colors. The color count grows with the number of components and with
  the relative fluxes of a correction ($5N_C$ against $3N_C$), and on meshes of
  more dimensions off the two-point path the second-neighbour terms of conduction's
  cross part make it larger (60 colours against 25 on the open-sided gas box of
  §15.10 sheared by 0.5°); on a fixed lattice of two or three dimensions the tiling
  holds it at $5b$, $13b$ or $7b$ at every mesh size, and on a lattice of quadrilaterals
  that a closure moves a second tiling, of the nodes, holds it constant as well (§15.6).
  Elsewhere, on moving hexahedra and with the deformation gradient's rows among them, it is
  measured, not assumed.
- **The union structure only grows.** Every structured solver (`StructuredKLU`, the
  default on a line; `SplitUMFPACK`, the default on a moving mesh of two or three
  dimensions whose state holds the closure's multipliers; `StructuredUMFPACK`, the default
  on a fixed mesh and under a prescribed mesh velocity) factors afresh at
  each growth of its union, so the first steps of a solve, and any step at which
  a fresh entry comes to count, carry a fresh analysis and factorization, and an
  entry that counted once stays in the factorization. Under `StructuredUMFPACK`
  every fresh $W$ is factored in full as well, and under `SplitUMFPACK` the blocks of the
  physics and of the mesh are; an early union that KLU's block
  triangular form splits into many blocks costs UMFPACK more than KLU (§15.9).
- **The split solve is iterative.** It keeps a solution only where the solution's own
  residual, in the rows' scaled units, is within `SPLIT_ACCEPT` of the right-hand side's,
  and otherwise factors the whole union, whose memory and time that $W$ then costs
  (§15.9).
- **The enthalpy form's history dependence.** Its residual depends on the
  evaluation history at the caloric inversion's round-off (§15.2).
- **Fixed-step solves** bypass the domain test; only the admissibility of each
  accepted state is checked.
- **No derivative through the solve.** Sensitivities are finite differences of
  whole solves (§17); the Jacobian serves the integrator only.
