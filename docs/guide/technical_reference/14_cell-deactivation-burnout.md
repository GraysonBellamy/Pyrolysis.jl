# 14. Cell Deactivation and Burnout

This chapter derives how Pyrolysis.jl takes a cell out of the system when its
condensed mass is nearly gone. We treat the reason a cell has to leave, the
correction and the near-threshold band that let a vanishing layer leave in one
event, the mass-fraction threshold, the masks that turn a dead cell's rows into
identity rows, the conservative transfer of its inventories to the live cell
beneath (with the pore rule on a moving mesh and the venting of its gas on a
fixed one), the block-and-band rule that decides which cells go together, the
event that locates the crossing inside a step, the outcomes a solve can end
with, the interior void, and element death on meshes of more than one
dimension. Every rule below is grounded in the implementing function
(`src/Deactivation/`, `src/Integration/setup.jl`, `src/Integration/solve.jl`);
where the code makes a choice that differs from an idealized form, we say so
and trust the code.

Conventions used in this chapter (binding, from §2, Nomenclature):

- The spatial coordinate is $z$ (axial, through-thickness). **$z=0$ is the
  bottom/substrate** (tag `:bottom` by default); **$z=L$ is the top/exposed
  surface** (tag `:top` by default). Heat enters from the top. On a line, cell
  $i$ lies between nodes $i$ and $i+1$, which are also its faces; the pinned
  node of a moving mesh is node 1, the back face.
- $i$ is a cell index, $j$ a component index, $n$ a node index. The receiver of
  a merge is cell $k$, and $\mathcal{D}$ is the set of cells that go into it,
  ordered outermost first.
- The **condensed** components are the solid and liquid ones (every component
  that is not a gas). $m_{j,i}$ [kg] is the mass of component $j$ in cell $i$,
  a state of the integrator; $m^s_i=\sum_{j\ \rm condensed}m_{j,i}$ is the
  cell's condensed mass and $m^s_i(0)$ its initial value.
- $h_j(T)=\int_{T_{\rm ref}}^{T}c_{p,j}\,dT'$ is the sensible enthalpy of
  component $j$ (§2), $T_{\rm ref}=298.15$ K, and
  $H_i=\sum_j m_{j,i}\,h_j(T_i)$ is the sensible-enthalpy inventory of
  cell $i$.
- $\varepsilon_m$ is the deactivation threshold and $\varepsilon_{\rm band}$ the
  near-threshold band, both fractions of a cell's own initial condensed mass.
  The subscripts distinguish them from the emissivity $\varepsilon$.

---

## 14.1 Why a cell leaves the system

The integrator carries per-cell component masses and an energy state (§3,
§13). Because the masses are the states, mass is conserved exactly and a
gasifying cell's condensed mass falls smoothly toward zero; nothing in the
residual stops it there. What happens to the cell on the way depends on the
mesh:

- **Moving mesh** (`use_ale = true`). The balance rows hold the node velocities
  to every cell's volume balance (§11), so a cell whose solid gasifies into a
  gas, which takes no matrix volume (§10), shrinks with its condensed volume:
  $\Delta z_i\to 0$.
- **Fixed mesh.** The cell keeps its volume and empties; its concentrations
  fall instead of its thickness.

Either way the cell's heat capacity $C_i=\sum_j m_{j,i}c_{p,j}(T_i)$ falls
toward that of its remaining gas. Its temperature row divides the net energy
rate by $C_i$, and its exchange with the neighbouring cells runs through
conductances of order $kA/\Delta z_i$, so the row's time scale is of order
$C_i\Delta z_i/(kA)$. On a moving mesh $C_i\propto\Delta z_i$ and the time
scale falls as $\Delta z_i^2$; on a fixed mesh it falls with $C_i$. Long before
the cell is empty it carries the fastest time scale of the system while its
contents no longer matter to the rest of the column.

The residual stays finite at every such state through its guards (§13): the
volume a concentration divides by is smoothly floored at $10^{-8}$ of the cell's
initial volume, the heat-capacity sum at $C_{{\rm floor},i}=\rho c_{p,{\rm floor}}V_i(0)$ with
`RHO_CP_FLOOR` $=\rho c_{p,{\rm floor}}=10^{3}$ J m⁻³ K⁻¹, and the masses enter the
property laws through a one-sided positive part below the cell's mass
tolerance. These guards keep a trial state evaluable; they are not physics. At the
default threshold of order one a cell deactivates before it reaches them. The default
at an order other than one lies below the capacity floor's switch, so the last of such
a cell runs on the floor (§14.10).

**Deactivation** takes a cell out of the system once its reactive inventory, the
mass of every reaction's condensed reactant, falls below the fraction
$\varepsilon_m$ of its reference (the last live cell once its condensed mass
does): its inventories go to the live cell beside it,
on a moving mesh the live cells above it move down a slot, the outermost slot's
rows become identity rows, and the boundary conditions move to the face of the
outermost live cell. The state length and the Jacobian's sparsity pattern never
change, so the integrator continues on the same vector and the same matrices.
Deactivation is off by default and is turned on by
`solve(problem; deactivation = true)`, with the keywords `threshold`
($\varepsilon_m$, default $10^{-2}$, at an order other than one a tenth of the
limiter's `conversion_threshold`) and `band` ($\varepsilon_{\rm band}$). Without
it a vanishing cell runs on the guards above, which carry the continuum's
vanishing element without removing it. On the PMMA cone of `examples/06` run to
burnout, the guarded path and the deactivation paths, with and without the
correction, agree in mass, thickness, mass loss rate and surface and back-face
temperatures to three digits at every saved time and end on the same 11.6 µm of
char, the guarded path in the fewest accepted steps. What deactivation buys is
the end state, one live cell of char instead of a column of guarded cells, and
the event ledger of §14.6; a thermally thin deck (a TGA or MCC sample of one or
a few cells) is better run without it, since its last cell would go at
$1-\varepsilon_m$ conversion with its residue written off (§14.3.4, step 3).

---

## 14.2 The correction and the band: one invocation per layer

Under surface heating the cells of a layer reach any mass threshold one after
another, the exposed cell first. Deactivating them one at a time means one
event per cell, each a discrete rewrite of the state followed by a restart of
the integrator. Two mechanisms let a layer that burns out leave in as few
events as possible:

1. **The equidistribution correction** (`EquidistributionCorrection`, §11)
   moves the nodes of a vanishing layer relative to the solid, $w=v_s+c$, so
   that once its first cell activates the layer's cells thin together. The
   inventories cross the moving faces at the relative velocity $-c$ (the
   relative-flux kernel, §11), and the balance rows hold the solid velocity
   $w-c$ to the volume balance.
2. **The near-threshold band** $\varepsilon_{\rm band}$: when a cell crosses
   $\varepsilon_m$, the contiguous cells around it that hold less than
   $\varepsilon_{\rm band}$ of their reference go with it, in one merge
   (§14.3.4).

A callback invocation that deactivates cells is counted once
(`sol.statistics.invocations`, and each event's `invocation` field), however
many cells it takes.

### 14.2.1 Where the correction is installed

When `solve` (through `setup`) is given no `correction`, it installs
`EquidistributionCorrection()` if and only if the mesh moves, cells are
deactivated, and deactivation can remove some cell; otherwise it uses
`NoCorrection()` (`_installed_correction`, `src/Integration/setup.jl`). A
correction passed explicitly is used as given; `correction = NoCorrection()`
keeps the mesh with the solid.

Whether a cell can be removed follows from the material's **residues**
(`residues(material)`, `src/Closures/correction.jl`): for each condensed
component, the condensed mass it leaves, as a fraction of its own mass, once
its reactions have converted it completely. A reaction that consumes component
$j$ leaves the condensed yields of its products, each weighted by that
product's own residue, renormalized when the reaction yields part of $j$ back;
competing reactions are bounded by the least gasifying one, so the residue is
the largest over the reactions that consume $j$:

$$
\mathrm{res}_j=\max_{\text{reactions consuming } j}\;
\frac{\sum_{p\neq j}y_p\,\mathrm{res}_p}{1-y_j},
$$

with $y_p$ the reaction's yield of product $p$ ($\mathrm{res}_p=0$ for a gas)
and $y_j$ the share it returns to $j$. The residues are the greatest fixed
point of this relation reached from $\mathrm{res}=1$: exact along a chain of
reactions, geometric around a cycle that loses mass to the gas. A component
that every consuming reaction gasifies has residue zero; an inert component, or
one no reaction consumes, has residue one. A cell **vanishes** when it starts
with condensed mass and

$$
\sum_{j\ \rm condensed}\mathrm{res}_j\,m_{j,i}(0)<\varepsilon_m\,m^s_i(0)
$$

(`vanishes`). A charring material whose char yield exceeds $\varepsilon_m$
therefore never gets the correction, and its cells never reach the threshold.

The correction acts on **layers**, bounded by the pinned node, the Lagrangian
nodes and the end nodes. Under an equidistribution correction the Lagrangian
nodes default to the interior nodes between cells that start with different
condensed components (the layer interfaces), together with the mesh's own;
the `lagrangian` keyword names others, and `setup` refuses an equidistribution
correction that would move the mesh across a layer interface not among them.
With `layers = :vanishing` (the default) only the layers deactivation can
remove move; a substrate keeps its mesh with the solid, its correction
velocity exactly zero (V-BO-08).

### 14.2.2 The layer time

The correction relaxes a layer over its equidistribution time $\tau_{\rm eq}$.
By default each layer estimates it twice (`ActivationTime()`): when a cell of
the layer first falls below the activation threshold $r_{\rm hi}$ of its initial
thickness, and again when a cell first falls below $r_{\rm lo}$, each time from the
layer's thickness $L_{\rm layer}$ and thinning rate $\dot L_{\rm layer}$,

$$
\tau_{{\rm eq},k}=\lambda_\tau\,\frac{L_{\rm layer}}{|\dot L_{\rm layer}|},\qquad \lambda_\tau=1.8
\ (\texttt{ACTIVATION\_TIME\_FACTOR}),
$$

where $\lambda_\tau$ is the $\lambda$ keyword of `ActivationTime`. The first
estimate sets the layer's gain; the second enters through each cell's second
switch, which rises from zero at $r_{\rm lo}$ to one at $r_{\rm lo}^2/r_{\rm hi}$ of its
initial thickness, so the correction runs at $\tau_{{\rm eq},1}$ until the layer's
cells pass $r_{\rm lo}$ and at $\tau_{{\rm eq},2}$ below $r_{\rm lo}^2/r_{\rm hi}$ (§11.7.5).
Since $\dot L_{\rm layer}$ scales with the physical rates and $\lambda_\tau$ is a pure
number, a deck whose rates are all multiplied by $s$ gets both times divided by $s$.
Before its first estimate a layer has no gain; a layer not thinning at its first
estimate has no correction until its second, and one not thinning at its second keeps
its first. The activation thresholds default to
$(r_{\rm hi},r_{\rm lo})=(0.3,0.1)$.

The estimates are taken by an event of their own: a continuous callback on the
smallest margin $\Delta z_i/(r\,\Delta z_i(0))-1$ over the live cells of the layers still
waiting ($r=r_{\rm hi}$ before a layer's first estimate, $r_{\rm lo}$ before its
second), located inside the step and widened by the relative tolerance as the
deactivation event is (§14.3.5). It does not modify the state, and each estimate
enters where its switch leaves zero with zero slope, so the event changes the
right-hand side only where a switch has just begun to rise. The
callback is present on every moving mesh, with an infinite margin when no
layer waits, so the integrator's type does not depend on the correction
(§15.5.7). The correction's node formula and its smooth activation switch are
derived in §11.

### 14.2.3 The band

The band defaults to $\max(\varepsilon_m,\,0.1)$ (`CORRECTION_BAND` $=0.1$) when
the bound correction moves some layer and on a fixed mesh, and to $\varepsilon_m$
otherwise, in
which case only the cells below the threshold go. A given `band` must satisfy
$\varepsilon_m\le\varepsilon_{\rm band}<1$, or `setup` throws an
`ArgumentError`. On a fixed mesh the band is read for the spent cells above a
crossing alone (§14.4).

The band should exceed what the slowest cell of a layer still holds when the
first reaches $\varepsilon_m$. A narrower band (or none) stops the run at a cell
above it: the layer then leaves a few cells at a time, and a crossing cell below
the threshold may lie inward of a live one and leave from under it (§14.3.4). On
the five burnout decks
of the supported envelope the largest fraction a band of 0.1 merges is 0.3 to 9.9 % at
$\varepsilon_m=3\times10^{-3}$ and 1.0 to 10 % at $\varepsilon_m=10^{-2}$; where a layer
leaves in more than one invocation (the uniform layer and the graded mesh at the default
threshold, the convective-loss deck at both), its slowest cells still held more than
the band when the first crossed. On the mixed-composition layer of V-BO-07 the other
cells hold up to 3.9 % of their initial mass when the first crosses
$\varepsilon_m=10^{-2}$.

### 14.2.4 The supported envelope

The burnout path (the equidistribution correction with its layer time estimated
twice, the near-threshold band, located deactivation events) is verified
under joint refinement of the mesh and the tolerance on five decks built on
the 5.9 mm PMMA layer on Kaowool under 50 kW/m² of V-BO-01: a uniform mesh, a
mesh graded threefold toward the surface (V-BO-06), a layer with a second,
slower solid mixed in (V-BO-07), a 1 mm layer (V-BO-08), and a layer with a
convective loss in place of re-radiation and an adiabatic back. The numerical
parameters are $\varepsilon_m$, $\varepsilon_{\rm band}$, $(r_{\rm hi},r_{\rm
lo})$, the layer time, the tolerance and the cells across the layer; the
material parameters are those of the decks. Inside the envelope every quantity
of interest of its deck (complete burnout, the mass lost, the mass ledger and, with a
radiative face, a converged surface balance at every accepted step) is within tolerance at every resolution and the
burst at the end of a layer converges under refinement: $\varepsilon_m=10^{-2}$ with $\varepsilon_{\rm band}=0.1$, the default, on all five decks
from 30 cells across the layer (10 on the 1 mm layer) under the default activation, and
from 60 cells on the mixed layer and the convective-loss deck under $(0.7,0.3)$; and
$\varepsilon_m=3\times10^{-3}$ with $\varepsilon_{\rm band}=0.1$ on the uniform and 1 mm
layers and the convective-loss deck from 30 cells (60 under $(0.7,0.3)$ on the last), on
the graded mesh from 60, and on the mixed layer from 60 under the default activation
only, since under $(0.7,0.3)$ it does not burn out at 30 and 60 cells. The
number of invocations is reported, not a criterion: at the default threshold two on
the uniform layer and the graded mesh, one on the mixed and 1 mm layers and three or
four on the convective-loss deck; at $3\times10^{-3}$ one on every deck but the
convective-loss deck, which takes two or three. The full statement, with its limits,
is User Guide chapter 10.

---

## 14.3 Deactivation

![Surface-connected burnout transfers inventory to an inward receiver while retaining inactive state slots; insets show fixed-mesh gas venting and interior-void termination.](../../assets/figures/05_deactivation.svg)

**Figure 5. Burnout and retained state (schematic).** Here $r_i$ is the remaining condensed-mass ratio. A threshold crossing selects a surface-connected band; on a moving mesh its inventories and volume transfer to the inward receiver, and a band beneath live cells goes the same way with those cells moving down into its slots. Dead nodes coincide at the merged face, while state slots and topology remain allocated. The insets show fixed-mesh gas venting and an interior void blocked by live material. A callback can re-test the receiver and emit multiple per-cell records; gas venting and a final cell without a receiver enter the loss ledger.

The deactivation state of a solve is a `CellDeactivation{NC,E}`
(`src/Deactivation/events.jl`), built by `setup` when `deactivation = true`:
the threshold $\varepsilon_m$, the band
$\varepsilon_{\rm band}$, the reference masses $m^s_i(0)$, the condensed
flags, the caloric extension that merged temperatures are found with, the
events so far, the outcome, the `SlotTables` of the solve and, at an order other
than one, what the threshold reads there (§14.3.2). `integrate` resets it at the
start of every integration (`reset_cells!`: every row live, every cell in its
initial slot with the tables as set up, no events, outcome `:none`), so repeated
integrations of one set-up problem are bit-identical.

Cells leave a line at its last face: the live cells are always the slots
$1,\dots,\texttt{top}$, and the condition of the line's last face applies at the face of
the outermost live cell (§13.1.2). `setup` therefore refuses, with deactivation, a
radiative-transfer column whose radiation enters at the line's first face (§8.4.4).
It also refuses deactivation with an interface of finite contact conductance or a seal
and with regions that hold different components (§12.8.4): a merge moves a dead
cell's inventories into its receiver and the live cells between slots, which would carry
a component into a cell that does not hold it or move cells across such a face. Regions
that hold every component and meet in perfect, open contact change nothing in the
burnout path.

Every table a solve reads by cell, node, face or row is held in two forms
(`SlotTables`, `src/Deactivation/slots.jl`): its copy as set up, indexed by the
cell of the initial mesh, and the live array, indexed by slot, with `origin[s]`
the initial cell in slot $s$. `permute_slots!` is the one writer of the live
arrays: an event moves cells between slots (§14.3.4), `reset_cells!` restores the
identity, and `replay_events!` writes the arrangement of a saved time, so outputs
re-evaluated at that state read the tables it had. Each event records the
permutation after it. The tables are `CellReference` (volume, masses, floors,
thickness, positions; the caloric extension reads the same arrays), the tolerance
vector, the distance floors of the kernels, the reaction references, and under a
correction the relative-flux tables and the gains; a test
against a fresh setup of the mesh without the cell guards the list
(`test/deactivation/test_slots.jl`).

### 14.3.1 Live rows and dead rows: the mask

The state layout carries a mask over its rows, `layout.mask::BitVector`
(§15.1): `true` on a live row, `false` on a dead one. A cell is live while its
energy row is; the state mapping copies that into `ds.active` at every residual
evaluation (`derive!`). Deactivating cell $i$ masks every row of its cell block
(masses, energy state, history pair) and every row of its far node, the node
away from the receiver (position, velocity and, under `RADIATIVE_TRANSFER`, the
radiative fluxes of the face at that node).

The row assembly writes a dead row as (`_dead_rows!`,
`src/Assembly/residual.jl`)

$$
\frac{du_r}{dt}=0\ \ \text{(differential row)},\qquad
0=u_r\ \ \text{(algebraic row)} .
$$

In the integrator's matrix $W=J-\mathsf{M}/(\gamma_{\rm RK}\Delta t)$ (§15.5.2)
the first is the row $-e_r^{\mathsf T}/(\gamma_{\rm RK}\Delta t)$ and the
second the row $e_r^{\mathsf T}$: each is a scaled identity row. A dead
differential unknown keeps its value and contributes no error; a dead algebraic
unknown is held at zero. The kernels read no dead cell either: an interior face
contributes only when both of its cells are live, every boundary condition
applies on the face that bounds the live cells on its side (`live_face`,
`src/Meshes/topology.jl`), the radiation rows take the upstream face of the first
live cell as the exposed face, the balance row of a dead cell carries no velocity, the
correction is zero at every node beside a dead cell, and the cross-section rows
sum the live cells' history pairs only. The live rows therefore do not depend on
the dead unknowns, and the system splits into the live problem and a block of
identity rows.

What the dead rows hold after an event is set by the transfer (§14.3.3): zero
masses; the merged temperature in the temperature form, zero in the enthalpy
form; on a moving mesh node positions collapsed onto the receiver's far face
with zero velocities; radiative face fluxes of zero, written by the consistent
sweep that follows every event. The outputs read the mask of each saved time:
`sol.T`, `sol.ξ` and `sol.cell_centers` are `NaN` in a dead cell, `sol.m` is
zero there, and node positions beyond the outermost live node are `NaN`
(§14.6).

### 14.3.2 The threshold

A live cell is **below the threshold** when its **reactive inventory**, the mass
of every reaction's condensed reactant, is less than the fraction
$\varepsilon_m$ of its reactive reference:

$$
\sum_r m_{a(r),i}<\varepsilon_m\,R_i\,(1+s),\qquad R_i=\sum_r M_{\mathrm{ref},r,i},
$$

over the reactions $r$ with a condensed reactant $a(r)$, $M_{\mathrm{ref},r,i}$ the
reactant's initial mass in the cell for a first-order reaction and the reaction's
lineage reference (§6.5.5) at any other order (`reactive_mass`,
`CellDeactivation.reactive`), with the slack $s=0$ except at a located event
(§14.3.5) (`below_threshold`). A phase change (§6.7) adds nothing to the reactive
inventory, which reads the reactions' reactants alone: water that can condense back
neither holds a spent cell live nor empties a live one by drying. The measure is the
same at every order: the order shapes the tail of a cell's conversion, not what spent
means. A residue
therefore never holds a spent cell live, and what a receiver took from the
residues of the cells above it does not count against it. Under a test on the
condensed mass a receiver of $\varepsilon_m/y$ tails of char at yield $y$ could
not cross and stayed as a sub-micron skin, the cells beneath it leaving from
under it (47 of the 50 crossings of `examples/06` on Lagrangian cells), and a
threshold below the yield could never fire. The last live cell has no receiver
and is tested on its condensed mass, so a column that leaves a residue ends with
that residue; a material without reactions is read on its condensed mass as
well.

Only a cell that **vanishes** is tested. Its reference $R_i$ is zero when the cell would
keep $V^{\rm kept}_i/V_i(0)\ge10^{-2}$ of its volume once fully converted
(`VANISHING_VOLUME`, `retained_volumes`), the volume each component leaves following the
reactions to the products no reaction consumes, at the densities of the initial
temperature; the liquid of a phase change leaves none. Such a cell is a layer the front burns beneath. Merged into its
neighbour it stops being resolved: the receiver grows to the thickness of the layer, its
temperature is the temperature of the middle of the layer, and the reactant it then
takes burns there, so the top of the reaction zone moves inward cell by cell. The test is
on volume because that is what acts: on `examples/06` with a 20 % or 1 % char that keeps
the volume the rate moves by 20–22 % integrated either way, and with the volume kept by
the char at 0.2, 0.05 and 0.02 of the cell by 2.0, 0.04 and 0.01 % at $n=0.5$ and 7.8,
6.1 and 4.0 % at $n=0$. Every no-deactivation run of those decks finishes, so a cell
that stays costs nothing, and a deck of such cells runs as it does without deactivation
(V-BO-12b).

The reference $R_i$ is the
cell's as set up, so a cell that started with none, an inert layer, is never tested,
even after it received a tail. The default threshold at an order other than one is a tenth of the limiter's
`conversion_threshold`, $10^{-4}$ with the default limiter: below order one the rate
dies only where the onset acts, so a cell should leave once its conversion is a
decade inside it. It applies with deactivation only; a deck without it keeps
$10^{-2}$, which scales its mass tolerances. Above order one the cells decay
algebraically and at this default may never reach it: V-BO-10c's column reaches its
thickness floor with no event, and at $\varepsilon_m=10^{-2}$ with 37. The default is a
numerical choice, not a physical one: a fitted rate law says nothing about the last
fraction of a percent of a reactant, and any $\varepsilon_m \le 10^{-2}$ keeps the mass a
merge moves below one percent of a cell where no band widens the run, and below
$\varepsilon_{\rm band}$ of each cell of a run under the band (§14.2.3): on
`examples/06` the default path's first invocation moves 1.75 % of the slab's mass,
46 cells holding 1–9 % of their reference, into one receiver, and the mass loss rate
answers by 0.3 % (`displaced_residue`, §14.6). A cell that persists at an order
above one carries the fitted law's own tail: the bare law needs $kt = 10^{4}$ to bring
$x$ to $10^{-4}$ at $n = 2$, about a day at a PMMA surface, and removing the cell
earlier is a choice the threshold makes, not one the law makes. Three
properties of these criteria are deliberate.

- **Mass, not thickness.** Masses are the states, the criterion reads them
  directly, and it applies unchanged on a fixed mesh, where a cell does not
  thin. With the correction active, the thickness of a vanishing layer's cells
  is controlled relative to the layer, not absolutely.
- **Each cell against its own reference.** The reference $R_i$ is built from
  the cell's own initial masses. On a graded mesh a single column-wide
  reference fails: with cell sizes spanning a ratio above $1/\varepsilon_m$, the
  fine cells would start below it or the coarse ones never reach it (the test
  uses a ratio of 27 against $1/\varepsilon_m=20$). A receiver keeps its own
  reference, so a merged cell deactivates once its whole merged inventory is
  below $\varepsilon_m$ of what the receiver started with.
- **A cell that starts with no condensed mass is never tested.** A gas-only cell
  has $R_i=0$ and stays live whatever its contents.

The **threshold margin** is the smallest relative excess over the threshold, in
the cell's measure ($m_i$ the inventory the test reads, $R_i$ its reference; the
last live cell's condensed mass against its initial condensed mass),

$$
g(u)=\min_{i\ \text{live},\ R_i>0}
\frac{m_i-\varepsilon_m R_i}{\varepsilon_m R_i},
$$

`Inf` when no live cell is tested (`threshold_margin`). It is
zero exactly when some cell holds exactly its threshold and negative exactly
when one is below it; its first root in a step is the located event's time.

The threshold also sets the mass rows' absolute tolerances: every component
mass of cell $i$ carries $\mathrm{atol}=\mathrm{rtol}\,\varepsilon_m\,m^{\rm
c}_{i,0}$ (§15.5.6; for a cell that starts with no condensed mass its total
initial mass, or 1 kg m⁻³ times its volume, stands in for $m^s_i(0)$),
so a cell at its threshold still resolves its own condensed mass to the
relative tolerance.

### 14.3.3 The conservative transfer

The merge moves the inventories of the dead cells $\mathcal{D}$ to
the receiver $k$, the live cell inward of them, or for a run from the innermost
cell under live cells the live cell outward of it (`_merge!`, one transfer for both
directions). It conserves mass and sensible enthalpy and finds the merged
temperature from them; on a moving mesh the receiver also absorbs the dead cells'
volume, and on a fixed mesh the dead cells' gas is vented.

**Masses.** On a moving mesh every component is transferred:

$$
\hat m_{j,k}=m_{j,k}+\sum_{d\in\mathcal D}m_{j,d}\qquad(\text{every }j).
$$

On a fixed mesh the receiver keeps its volume, and its pores could hold the
dead cells' gas only at a higher pressure, so only the condensed components are
transferred and the gas is vented:

$$
\hat m_{j,k}=m_{j,k}+\sum_{d\in\mathcal D}m_{j,d}\ \ (j\ \text{condensed}),\qquad
\hat m_{j,k}=m_{j,k},\quad m^{\rm lost}_{j,e}=\sum_{d\in\mathcal D}m_{j,d}\ \ (j\ \text{gas}),
$$

the vented masses $m^{\rm lost}_{j,e}$ written to the event as lost.

**Sensible enthalpy and the merged temperature.** The receiver takes the summed
sensible enthalpy of what it receives, each cell's share at its own temperature,

$$
H_m=\sum_j m_{j,k}\,h_j(T_k)+\sum_{d\in\mathcal D}\sum_j (m_{j,d}-m^{\rm vent}_{j,d})\,h_j(T_d),
\qquad
H^{\rm lost}_e=\sum_{d\in\mathcal D}\sum_{j\ \rm gas}m^{\rm vent}_{j,d}\,h_j(T_d),
$$

with $m^{\rm vent}_{j,d}=0$ on a moving mesh, and the merged temperature $T_m$ is the root
of the physical relation at the merged masses, between the temperatures merged,

$$
\sum_j \hat m_{j,k}\,h_j(T_m)=H_m,
$$

solved by `merged_temperature`. The relation the integrator reads in the enthalpy form
is the extended one,

$$
\mathcal{E}_k(T;m)=\sum_j (m_j)^{+}\,h_j(T)+C_{{\rm reg},k}(m)\,(T-T_{\rm ref}),
$$

with $(m_j)^{+}$ the one-sided positive part of $m_j$ below the cell's mass tolerance and
$C_{{\rm reg},k}$ the capacity switch of the caloric extension, zero while the cell's
guaranteed heat capacity is at least twice its floor $C_{{\rm floor},k}$. On every state
the tolerances resolve (each component absent or above its mass tolerance, the receiver
above twice its floor) the two agree, and `invert_caloric` (§13) gives the root. Below
the floor they do not, and only the physical relation carries the sensible enthalpy of
what merged: two cells at 600 K stay at 600 K. Masses with no heat capacity leave the
receiver's temperature. The receiver's energy state becomes $T_m$ in the temperature
form and $\mathcal{E}_k(T_m;\hat m)$ in the enthalpy form.

Two choices matter. First, the enthalpy is the integral $\int c_p\,dT$, not the
product $c_p(T)\,T$, which for a temperature-dependent heat capacity is not an
enthalpy; the integral is in closed form for constant, linear, polynomial and
tabulated heat-capacity laws, and from a cubic Hermite interpolant of its values
on a 1 K grid for any other law (`sensible_enthalpy`). Second, every component
the receiver takes is in the balance, gas included, the same heat capacity the
energy row stores (§5, §7). For constant heat capacities the merged
temperature reduces to the heat-capacity-weighted mean,
$T_m=\sum m c_p T/\sum m c_p$ over what the receiver holds: merging a cell
holding 2000 kJ K⁻¹ at 800 K with one holding 500 kJ K⁻¹ at 400 K gives 720 K,
where the volume-weighted mean would give 600 K.

**The caloric regularization.** The extended energies the cells held before the
event may exceed their sensible enthalpies by the regularization
$C_{\rm reg}(T-T_{\rm ref})$, which only a cell far below its heat-capacity
floor carries. It is not transferred; the merge writes to the event

$$
H^{\rm reg}_e=\sum_{c\in\{k\}\cup\mathcal D}\mathcal{E}_c^{\rm before}-\mathcal{E}_k(T_m;\hat m)-H^{\rm lost}_e,
$$

which is zero to round-off unless a cell sat below its floor. In the
temperature form $\mathcal{E}_c^{\rm before}$ is the extended energy of the
cell's masses at its temperature; in the enthalpy form it is the stored
inventory.

**The history pair.** Under a variable cross section each cell carries the
conversion-history pair (the cumulative dry gas it produced and its initial dry
solid mass, §10). Both are extensive and are summed into the receiver; the dead
cells' pairs are zeroed. The column's conversion, the ratio of the two sums, is
unchanged by the event, and so is the cross section. This column conversion is a
different quantity from the reactant conversion of §6.4: the pair is summed into the
receiver, the lineage reference is not (below).

**Volume and the pore rule (moving mesh).** The receiver encloses the dead
cells' volume. Inward, its far node moves out to the position that bounds the merged
volume $\hat V_k$ from its inner node (`_enclose!`; on a planar mesh
$z_{\rm far}=z_{\rm inner}+\hat V_k/A$, on a radial mesh the corresponding shell),
and every far node of the dead cells is placed on it with zero velocity, the
moving-boundary collapse. Outward, the merged volume is what lies between the
innermost node and the receiver's far node, and no node moves unless the merge
creates volume. Created volume moves the receiver's far node and every live node
beyond it, each live cell keeping its volume, so the column grows by what the event
records and the cell above keeps its pores. A merge never destroys pore space. With
$V_{\rm s}(m,T)=\sum_{j\ \rm condensed}m_j/\rho_{i,j}(T)$ the skeletal volume of
the masses $m$ (intrinsic densities, §4; a component without one falls back to
its bulk density and contributes no pore volume),

$$
\hat V_k=\max\Bigl(V_k+\sum_{d\in\mathcal D}V_d,\;
V_{\rm s}(\hat m_{\cdot,k},T_m)+\sum_{c\in\{k\}\cup\mathcal D}\bigl[V_c-V_{\rm s}(m_{\cdot,c},T_c)\bigr]\Bigr),
$$

the larger of the summed volumes and the merged skeletal volume plus the summed
pre-merge pore volumes. The excess over the summed volumes,
$\hat V_k-V_k-\sum_d V_d\ge 0$, is written to the event as created volume. The
rule exists because the summed volume alone can be inadmissible: two unit cells
of a planar column with unit area, one holding 1 kg of a solid whose intrinsic
density is $300/T$ kg m⁻³ at 300 K, the other 1 kg of a solid of intrinsic
density 1 kg m⁻³ at 500 K, merge at equal heat capacities to 400 K, where their
skeletal volume is $4/3+1=7/3$ m³ against the summed 2 m³: a porosity of
$-1/6$. The rule gives $\hat V_k=7/3$ m³ and a created volume of $1/3$ m³, the
skeletal thermal expansion at the merged temperature. When the cells hold gas,
the retained gas keeps at least the pore volume it had, at a finite pressure
that Darcy transport then relaxes. On a fixed mesh the receiver keeps its
volume and no volume is created.

**The zero-reference receiver.** A receiver that holds no lineage of a reaction whose
lineage the dead cells hold takes the sum of their references: the reactant it
received then keeps the dead cells' conversion, and its rate does not vanish. This is
exact for dead cells at one conversion under one rate constant; cells at different
conversions leave only their weighted mean, since $(R_1+R_2)F(\bar x)\ne
R_1F(x_1)+R_2F(x_2)$. The update
goes to the initial reference table of the receiver's cell and to the event
(`reference_updates`), so a replay reproduces it and a reset removes it. Any other
receiver keeps its reference: the dead cell's leaves with it, and the tail burns at
the receiver's conversion. The extensive rule, under which the receiver's reference
would grow by the dead cells' and its conversion become the mass-weighted mean, is
not used. The tail therefore burns at the receiver's specific rate
$k\,n\,x_r^{\,n-1}$ instead of its own $k\,x_d^{\,n-1}$, a ratio that is large in either
direction but acts on a mass of at most $\varepsilon_m$ of a cell's reference, so the
receiver's rate changes by at most $n\,\varepsilon_m$ of itself: $10^{-4}$ at the default,
one percent at $\varepsilon_m = 10^{-2}$. The rule is admissible because
$\varepsilon_m \ll 1$; a threshold above a few percent would need the extensive rule.

**Conservation.** Mass is conserved to round-off with the vented mass, and
sensible enthalpy with the vented enthalpy and the regularization; the tests
check $\sum m+\text{lost}$ to $10^{-14}$ and the energy ledger to $10^{-12}$ in
both energy forms, on both meshes, for single merges, runs of cells, a run
through the innermost cell and a run through a layer's innermost cell into the
substrate (`test/deactivation/test_deactivation.jl`).

### 14.3.4 The deactivation pass: runs anywhere, the block-and-band rule

`deactivate!(u, d, def, t; slack)` deactivates, in one pass, the cells below the
threshold, in place on the state $u$. Every event of one call shares one invocation
number. The pass repeats:

1. Let `top` be the outermost live cell (`top_live_cell`); if none is left, stop.
2. Let $c$ be the outermost live cell below $\varepsilon_m(1+s)$; if there is none,
   stop. **Moving mesh.** The run `lo:hi` is the contiguous live cells around $c$
   below $\varepsilon_{\rm band}(1+s)$ of their reference (`_band_run`); if live
   cells lie outward of the run and the gas it holds beyond its skeleton's own
   pores is `VOID_VOLUME` or more of its initial volume, it is a **cavity**: stop. **Fixed mesh.** The
   geometry stays with the slots, so a run leaves from the exposed side only: the
   run is $c$ with the contiguous cells outward of it below
   $\varepsilon_{\rm band}(1+s)$ (`_spent_outward`); if it does not reach `top`,
   a cell that holds its material roofs it: stop.
3. If `top` is the innermost cell (cell 1), it goes with no receiver (`_lose!`): its
   masses, its sensible enthalpy and its regularization are written to the event
   as lost, its rows are masked, and the pass returns `:burned_out`.
4. A run of the whole column leaves the innermost cell, holding the run's
   inventories, as the survivor (`lo = 2`). The receiver is the live cell beneath
   the run, or above it for a run from the innermost cell, and the run merges into
   it in one transfer (§14.3.3).
5. If live cells lay above the run they move down into its slots (`_compact!`): cell
   blocks and node blocks alike, every table with them (§14.3), the dead slots
   zeroed with their nodes on the new top node. The events of the merge take the
   rows of the dead top slots and the permutation after the move.
6. Return to step 1: the receiver, holding the run's inventories against its own
   reference, is tested in turn. On a fixed mesh it is re-tested with the dead cell's
   condensed inventories added.

After the loop the pass looks for any live cell still below the threshold. One that
is left lies beneath live cells it cannot leave through, a cavity: the pass sets the
outcome `:interior` and returns it. Otherwise it returns
`:transferred` (`:burned_out` from step 3).

An event's `cell` and `receiver` are cells of the initial mesh, not slots, and the
live cells stay a contiguous range $1,\dots,\texttt{top}$ ordered from the back, the
receiver a neighbour of every dead cell it takes and the exposed face the far face
of the outermost live cell. For a run that reaches the top this is the block-and-band
rule: the same cells as the run from the exposed side, the same transfer, no cell
moved, so a deck that meets no interior crossing follows the same arithmetic to the
bit. A positive `slack` widens both tests to $1+s$ times $\varepsilon_m$ and
$\varepsilon_{\rm band}$ (§14.3.5).

A crossing under live cells asks what the merge would close. The cells above the
run move down onto the receiver, so the merge closes the gap the run's gas makes;
the condensed residue it holds, with its skeleton's own pores (the skeletal volume
times the pore ratio $\varphi_0/(1-\varphi_0)$ the cell started with), is material
the receiver keeps. A gas gap of width $\delta$ conducts $k_g/\delta$ against a
cell's own $k_s/\Delta z$, so it takes a tenth of one cell's resistance at
$\delta/\Delta z=0.1\,k_g/k_s$: 0.02–0.03 for a polymer ($k_g\approx0.05$,
$k_s\approx0.15$–$0.2$ W m⁻¹ K⁻¹) and 0.02–0.06 for a char. The pass therefore
closes a run whose gas beyond its own pores is below `VOID_VOLUME` $=0.02$ of its
initial volume, whatever the cells above it hold, and stops at or above it. A cell
whose volume follows its mass at its own porosity holds no gas beyond its pores,
however little of it is left, so every such crossing closes: the tail a receiver takes delays it past its inward
neighbour, which crosses first (at order one this is V-BO-11), and the near-surface
stack of a polymer under radiative transfer, whose temperature maximum lies inside
the solid, depletes together and leaves from under its outermost cells (31 of 33
crossings on `examples/06` on Lagrangian cells under radiative transfer). Each such
event is marked `interior` (`interior_events`). A pocket that forms in a bubbling
melt, physical in PMMA, is not represented by this merge or by the stop: the model
carries no gap, and the cells it closes hold their residue, not a cavity (§14.10).
A fixed-mesh cell keeps its volume, so an emptied cell there is a cavity of a full
cell of gas; it leaves only with the spent cells above it, each below
$\varepsilon_{\rm band}$, when they reach the exposed face (§14.4).

### 14.3.5 The event in the integrator: location and the safety net

`integrate` installs the deactivation as two callbacks
(`_deactivation_callback`, `src/Integration/solve.jl`):

- **The located event.** A continuous
  callback on the threshold margin $g(u)$, tested for downward crossings only
  (`affect_neg!`), with the root found inside the step on the integrator's
  interpolant and the state taken just past it (`RightRootFind`). At the root
  the crossing cell holds exactly its threshold, so the event runs
  `deactivate!` with the slack $s=\mathrm{rtol}$, the mass rows' relative error
  scale there: the crossing cell goes, and with it the cells of its run within
  the tolerance of their thresholds, whose crossing the solve does not resolve
  from the located one.
- **The safety net.** A discrete callback at the end of every accepted step
  whose condition is that some live cell is below the threshold (`any_below`),
  running `deactivate!` with $s=0$. It catches a crossing the location does
  not see. Location takes a cell at its first crossing, so a cell under a correction that would
  have recovered by the step's end goes there; only the safety net, which sees
  the step's end alone, misses a dip and recovery inside one step.

After a pass that transferred inventories, the event restores the algebraic
rows and checks the result:

1. under a variable cross section the area and its lateral rate, in two
   passes, since the history rates the lateral rate reads depend on the
   concentrations at the area;
2. the radiative face fluxes by the closed-form sweep from the new exposed face
   (`consistent_radiation!`, §8.7.2), at that area, which writes zero on the faces
   upstream of the first live cell;
3. the node velocities by one sweep of the balance rows from the pinned node
   (`_consistent_algebraic!`, §15.4); a velocity row left above round-off
   returns `:inconsistent`;
4. admissibility (`inadmissible`, §15.5.4) with every live cell, the receiver
   included, held to its own mass tolerances, which are those the domain test
   applies to every later proposal, the gases in the pores apart, whose deficit over
   the mesh a transfer does not raise (§9.10.2), and under gas transport a porosity in
   $[0,1]$ within the skeletal volume of the mass tolerances and every cell
   inside its transport domain (§9.3.3), whose event sees only a crossing; a
   failure returns `:inadmissible`.

Each status has one consequence:

| Status | Integrator | Warning |
|---|---|---|
| `:transferred` | continues, with the policy's restart step | — |
| `:burned_out` | `terminate!` (`:Terminated`) | — |
| `:interior` | `terminate!` (`:Terminated`) | names the cell below its threshold beneath live cells it cannot leave through: a cavity |
| `:inconsistent` | `terminate!(…, ReturnCode.Failure)` | no consistent node velocities after deactivating cells |
| `:inadmissible` | `terminate!(…, ReturnCode.Failure)` | the state after deactivating cells is inadmissible |

The restart after a transfer is the integrator policy's (§15.5.1): the default
`:heuristic` restart proposes the integrator's own initial step at the state the
event left (`auto_dt_reset!`), $10^{-6}$ s where the state has algebraic rows and an
estimate elsewhere; `:forced_dt` proposes `DT_AFTER_EVENT` $=10^{-6}$ s;
`:solver_chosen` keeps the integrator's proposal. A transfer moves the receiver off
the quasi-steady profiles of its neighbours, so a restart from the step the
integrator was taking before the event would start far from the solution.

The located event writes no extra saved state (`save_positions = (false,
false)`); the integrator applies an event before it saves the state of the step
that triggered it, so a state saved at an event's own time is the one after the
event.

### 14.3.6 The Jacobian through deactivation

The sparsity pattern is built once, from the connectivity, for every row
(§15.10); deactivation masks rows without changing it. A dead differential row
of the Jacobian is zero, a dead algebraic row is the unit row $e_r^{\mathsf T}$,
and the entries coupling live rows to dead unknowns are zero because the
kernels read no dead cell. The coloring, the prepared differentiation and the
linear solver's structure therefore stay valid through every event. After
`deactivate!` the pattern contains the dense reference Jacobian and the colored
Jacobian equals it per entry to $10^{-12}$ (§15.11, §15.12).

---

## 14.4 Fixed-mesh deactivation: venting and the interior void

On a fixed mesh cells leave from the exposed face alone (§14.3.4): the outermost
live cell merges into the cell beneath it, which keeps its volume, takes the condensed
inventories and
none of the dead cell's gas, and becomes the surface. The vent keeps the
receiver's pore gas where its own transport left it: in the test that pins
this, the receiver would hold three times its gas without the vent, and with it
its pressure moves only with the condensed volume and the temperature. The
vented masses and their sensible enthalpy are written to the event and enter
the conservation audit as losses (§16).

A fixed mesh therefore burns a layer **top down**, which requires the exposed
cell to empty first. Under surface absorption it does, since the exposed cell
is the hottest: on the PMMA burnout deck of V-BO-02 (the V-BO-01 deck on a
fixed mesh with the incident flux absorbed at the surface, 60 PMMA cells) every
PMMA cell deactivates as the top live cell, the run loses exactly the layer's
mass and ends on the bare substrate, and the maximum live-cell temperature over
every accepted step is 915 K.

Under radiative transfer the temperature maximum of a regressing
non-charring polymer lies below the surface, since the exposed cell loses its
emission and convection at the face, so the exposed cell reacts slowest.
On a fixed mesh it keeps its volume and loses concentration: it persists as a
low-density cell while the cells beneath it empty, and the layer gasifies from
within. The first cell below its threshold then lies beneath a live cell. A fixed
cell keeps its volume, so an emptied cell is a full cell of gas, a cavity the
model does not represent: its faces are not the gray surfaces of a gap, and the
nearly empty cell, whose concentrations keep falling, is what the threshold
exists to remove. The pass of §14.3.4 therefore takes it only with the cells
above it, when each of those holds less than $\varepsilon_{\rm band}$ (the
default is `CORRECTION_BAND` $=0.1$ on a fixed mesh) and the run reaches the
exposed face: the run leaves top down into the cell beneath the crossing, its
gas vented. Roofed by a cell that still holds its material, the crossing cell
has no way out, and the solve ends with return code `:Terminated`, outcome
`:interior` and a warning naming the cell. On the deck of V-BO-05 (the V-BO-01
deck under radiative transfer, on a fixed mesh, 60 PMMA cells) the PMMA near the
surface empties nearly uniformly, the exposed cell slowest; the cell beneath it
crosses $\varepsilon_m$ first, at 157.5 s, while the exposed cell holds 1.2
thresholds, the two leave in one invocation, and the layer is gone by 372 s in
23 invocations of one or two cells, on the bare substrate with the layer's mass
lost and the ledger closed, the same end mass as the moving mesh reaches on
Lagrangian cells (60 invocations, 45 of them from under live cells) and under
the correction (two invocations). On a moving mesh an emptying cell collapses
instead, so the gap it leaves is thin and the pass closes it (§14.3.4).

---

## 14.5 Element death on meshes of more dimensions

On a conforming mesh of more than one dimension (`box_mesh`, `cell_mesh`) a
cell cannot collapse onto a neighbour without distorting the cells of the
neighbouring column, so it leaves by **element death** instead
(`element_death!(layout, topology, cells)`, `src/Deactivation/element_death.jl`):

- the cells keep their geometry and leave the system: their rows are masked, as
  are the rows of every node that no live cell keeps; a node a dead cell shares
  with a live one stays live and moves with it;
- a face between a live cell and a dead one becomes a boundary face of the live
  cell, its normal turned out of it, carrying the condition of the exposed tag
  (the thermal boundary kernel's `exposed` condition, that of `:top` where the mesh
  has the tag; without it, as on a polar mesh, such a face is insulated);
- the mesh closure balances the live cells alone, and its rank
  check takes the live cells (`rank_check(…; active)`);
- no node moves and no inventory is transferred: the dead cells' inventories
  leave the system;
- the state length and the Jacobian's pattern never change.

Element death is a building block of the residual. `setup` refuses
`deactivation = true` on a mesh of more than one dimension (deactivation, like
in-depth radiation and the equidistribution correction,
is a line's), so `solve` never calls it on such meshes. The test applies it to a
3 × 3 mesh, a corner cell and then an edge cell sharing its nodes, in both
energy forms: the live rows equal those of the mesh without the dead cells to
$10^{-12}$, with the faces it exposes under the exposed condition, and the unchanged
pattern contains the Jacobian (`test/multid/test_element_death.jl`).

---

## 14.6 Outcomes and event records

Every deactivated cell writes one `DeactivationEvent`:

| Field | Meaning |
|---|---|
| `t` | the event's time [s] |
| `invocation` | the callback invocation it belongs to, numbered from one over the solve, shared by every cell one invocation deactivates |
| `cell` | the dead cell |
| `receiver` | the receiver; zero when none was left (the cell's inventories are then lost) |
| `fraction` | the dead cell's condensed mass as a fraction of its reference when it went |
| `rows` | the rows masked |
| `created_volume` | the volume the merge created [m³] (§14.3.3) |
| `lost_mass` | the masses lost, per component [kg] (vented gas; a last cell's inventories) |
| `lost_enthalpy` | the sensible enthalpy lost [J] |
| `regularization` | the caloric regularization the cells held that the receiver does not [J] |
| `interior` | whether live cells lay outward of the dead cell, a void of the tail's making closed (§14.3.4) |

A merge of several cells into one receiver records one event per dead cell, the
outermost first; the merge's created volume, losses and regularization are
written to that first event and the others carry zeros, so the sums over the
events are the merges'. The solution carries them as `sol.events` and their
times as `sol.extras.deactivation_times`; `sol.extras.live_cells` counts the live
cells at each saved time and `sol.statistics.invocations` the invocations.
`interior_events(sol)` lists the events whose cell left from under live cells,
and `displaced_residue(sol)` gives, per invocation, the condensed mass its
events moved into their receivers, $\sum_e f_e\,m^s_{e}(0)$ over the events with
a receiver, and that mass as a fraction of the column's initial condensed mass:
what the band moves in one invocation, which on `examples/06` is 1.75 % of the
slab at the corrected default's first invocation (§14.3.2).

`replay_events!(d, layout, t)` reconstructs the mask of a state saved at $t$
from the events at or before $t$; the solution's reconstruction of every saved
state and `sol(t)` use it. Since the interpolant between
two saved states that an event separates is not the trajectory, `sol(t)` refuses
a time strictly inside such an interval, naming the event.

A solve ends in one of these ways:

| End | `sol.retcode` | `sol.outcome` | `succeeded(sol)` |
|---|---|---|---|
| the time span reached | `:Success` | `:none` | `true` |
| the last live cell went (§14.3.4, step 3) | `:Terminated` | `:burned_out` | `true` |
| on a moving mesh, the thickness fell to `min_thickness`: a line's live thickness; on more dimensions the length of the shortest line of nodes along the columns the mesh declares, or the smallest extent of a live cell where it declares none | `:Terminated` | `:min_thickness` | `true` |
| on a moving mesh of more dimensions, a live cell is about to fold, its corner fraction $\varsigma_i$ having fallen to `CORNER_FRACTION_LIMIT` $=0.05$ (§11.8) | `:Terminated` | `:invalid_cell` | `false` |
| on a moving mesh of more dimensions, the domain test was rejecting a cell that is not valid, or on a meridian section a node at negative radius beyond its tolerance, when the integrator stopped (§11.8) | the integrator's, as a rule `:DtLessThanMin` | `:invalid_cell` | `false` |
| a cell below the threshold beneath live cells it cannot leave through, a cavity (§14.3.4) | `:Terminated` | `:interior` | `false` |
| a cell reached the end of its transport domain (§9.3.3) | `:Terminated` | `:matrix_exhausted`, `:unsupported_endpoint_occupancy` | `false` |
| on a fixed mesh of more dimensions, the K-orthogonality defect of the gas transport, where its direction changes with the state, exceeded 1° at an accepted step (§13.6.1) | `:Terminated` | `:misaligned` | `false` |
| on a moving mesh of two dimensions with gas transport, the largest dropped share $\eta_{\text{dr}}$ of a face exceeded `DROPPED_CONDUCTANCE_LIMIT` $=0.3$, or the alternation of the rows from one column to the next `ROW_ALTERNATION_LIMIT` $=0.2$, at an accepted step (§13.6.1) | `:Terminated` | `:misaligned` | `false` |
| no consistent node velocities after an event, or an inadmissible state after it | `:Failure` | `:none` | `false` |
| a fixed step left the physical domain, the state it was accepted at inadmissible (§15.5.4) | `:Failure` | `:none` | `false` |
| the linear solve or the Newton iteration of a fixed step failed; the solve ends at the state before the step (§15.5.4) | `:ConvergenceFailure` | `:none` | `false` |
| any other integrator failure | its return code | `:none` | `false` |

The two ends with outcome `:invalid_cell` are told apart by the return code. The stop at the
corner fraction is an event, located inside the step where the smallest fraction crosses its
limit, and the state it leaves is valid; it warns "solve(): the solve ends at t = …, where
cell … is about to fold: the Jacobian of its map at a corner is … of its mean over the
corners (:invalid_cell)". The domain test's outcome is that of a solve whose integrator
stopped while proposals with a cell that is not valid, or a node at negative radius, were
being rejected (§15.5.4). The ends with outcome `:misaligned` are told apart by their
warnings: on a fixed mesh that of §13.6.1, on a moving one "solve(): the solve ends at t = …,
where the two-point flux leaves out … of the gas conductance along the grain at the face …
(its row tilted by …°): :misaligned" or "solve(): the solve ends at t = …, where the mesh's
rows alternate from one column to the next by a slope of … at the face … (at most 0.2 is
accepted): :misaligned", the first where an accepted state passes both limits. The end at
the transport domain is the same on a fixed and on a moving mesh.

`completed(sol)` is the strict test, `:Success` only. On a line the thickness stop
is a continuous callback on the distance from the first node to the outermost live
one, $z_{\rm top\,live}-z_1-h_{\min}$ with $h_{\min}=$ `min_thickness` (default
$10^{-6}$ m), so it ends the solve at the located crossing. On a mesh of more
dimensions that declares its columns (§13.9.6) its margin is the length of the
shortest line of nodes along them less $h_{\min}$,
$$
\min_{\text{lines}}\;(\mathbf x_b-\mathbf x_a)\cdot\frac{\mathbf x_b(0)-\mathbf x_a(0)}
{\lvert\mathbf x_b(0)-\mathbf x_a(0)\rvert}\;-\;h_{\min},
$$
with $\mathbf x_a$ and $\mathbf x_b$ the positions of the line's two end nodes. On a mesh
that declares none it is the smallest extent of a live cell less $h_{\min}$,
$\min_i\min_k e_{i,k}-h_{\min}$ with $e_{i,k}$ the cell's mean chord along axis $k$
at the current positions (§15.5.6), on a meridian section the chord of its section,
not weighted by the radius. Either is read at the steps' ends only, the event
fires at its first root from above, a warning names the line by its end nodes and their
tags or the cell (`thinnest_cell`, the
lowest index among the cells within an ulp of the least extent), "solve(): the solve
ends at t = …, where the line of nodes from node … (:bottom) to node … (:top) is … m
long, at min_thickness = … m (:min_thickness)", and `integrate`
refuses a start whose margin is not positive, so the stop is always a crossing from
above. A margin that dips below zero inside a step and recovers by its end is not a
stop on such a mesh. The stop at the corner fraction (§11.8) is located in the same way
on its own margin. The conservation recorders read both margins (§16.5.3).

**Example.** A 1 mm slab of a solid that gasifies completely ($\rho=1190$
kg m⁻³, $c_p=1420$ J kg⁻¹ K⁻¹, $k=0.21$ W m⁻¹ K⁻¹, one first-order reaction
$A=8.5\times10^{12}$ s⁻¹, $E=188$ kJ mol⁻¹, $h=870$ kJ kg⁻¹) on 20 uniform cells,
under 100 kW/m² of incident radiation absorbed at the surface, with re-radiation
and convection at the top and an adiabatic back:

```julia
using Pyrolysis

solid = SolidComponent(:solid, ρ = 1190.0, φ=.3, c = 1420.0, k = 0.21, ε = 0.86, λ = 1e-6)
gas = GaseousComponent(:gas, M = 0.1, c = 1500.0, k = 0.02,)
material = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),

    name = :slab,
    components = (solid, gas),
    reactions = (Reaction(:pyrolysis, 1 => 2, A = 8.5e12, E = 188e3, h = 870e3),),
)
problem = PyrolysisProblem(
    mesh = uniform_mesh(1e-3, 20),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = RadiativeFluxBC(100e3) + RadiativeBC(T_inf = 300.0) +
                  ConvectiveBC(h = 10.0, T_inf = 300.0),
            bottom = AdiabaticBC(),
        ),
        mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
    ),
    tspan = (0.0, 80.0),
    output_times = collect(0.0:10.0:80.0),
)

moving = solve(problem; use_ale = true, deactivation = true,
               radiation_model = SURFACE_ABSORPTION)
fixed = solve(problem; deactivation = true, radiation_model = SURFACE_ABSORPTION)
for sol in (moving, fixed)
    println((sol.retcode, sol.outcome, sol.statistics.invocations, length(sol.events)))
end
```

The script prints

```
(:Terminated, :min_thickness, 1, 19)
(:Terminated, :burned_out, 20, 20)
```

On the moving mesh `setup` installs the equidistribution correction (the solid
leaves no residue) with the band 0.1, and the whole layer goes in one
invocation at $t=25.12$ s: cells 20 to 2 merge into cell 1, the survivor, their
`fraction` rising from 0.0100 for the crossing cell 20 to 0.0483 for cell 2.
The survivor burns on until the live thickness reaches `min_thickness`. On the
fixed mesh every cell crosses as the outermost live one, so the cells go one per
invocation from the top, and the last one goes with no receiver.

---

## 14.7 Interaction with the solver

The deactivation is coupled to the time integration only through its callbacks
(§15.5.3) and the read-only residual; the points where the two meet are these.

1. **The state is rewritten in place, then made consistent.** A transfer changes
   the differential unknowns of the receiver and the dead cells; the event then
   recomputes the algebraic unknowns (§15.4) and checks admissibility before the
   integrator continues, with no initialization of its own (`NoInit()`).
2. **The receiver is held to its own tolerances.** After a merge the receiver
   holds the merged cells' masses against its own absolute tolerance, which is
   what the domain test holds every later proposal to (§15.5.4); the event's
   admissibility check uses the same tolerances, so a state the event accepts is
   one the integrator can continue from. A gas in the pores is held to its deficit
   over the mesh (§9.10.2), which the merge leaves as it was or lowers.
3. **The restart is the policy's** (§14.3.5, §15.5.1).
4. **Events and saved states.** A saved state is reconstructed under the mask of
   its time (§14.6); a solve that ends at an event saves its last state.
5. **Conservation.** The conservation recorder integrates the boundary fluxes
   over each accepted step up to the time an event ends the step early (the
   threshold margin, the layer-time margin and the thickness margin are the
   conditions it watches), and the audit closes mass and energy with the events'
   losses and regularization (§16).
6. **Sensitivities.** Sensitivities are finite differences of whole solves. A
   located event's time is the first root of the threshold margin, a smooth
   function of the parameters, so the derivative exists through an event; an
   objective sampled at fixed times sees the event's burst move across its
   sample times, which the step choice of §17.2.2 accounts for.
7. **Types.** The deactivation callbacks reach the problem through
   fixed-signature function wrappers, so whether cells are deactivated is part
   of the solver configuration the integrator compiles for, while the
   material, the boundary conditions and the deck are not (§15.5.7).

---

## 14.8 Comparison with reference solvers

Near depletion, the numerical treatment of a vanishing cell affects the
reported residual mass, final thickness and escaped energy. Compare what
triggers the change and where the remaining inventory goes. The versions
in §1.6.5 do not share a common cell-removal or inventory-transfer algorithm.

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Small-cell treatment | located mass-threshold deactivation | element splitting and partial combination | consumed-cell flag and inert residual | thin-cell/layer checks and remeshing |
| Inventory consequence | receiver transfer and recorded vent losses | species and energy conserved during mixing | residual retained when reactions stop | wall inventories remapped; disappearance handled |
| Burnout criterion | specified mass threshold and event outcome | no documented threshold | remaining condensed-mass ratio `EPS` | wall/layer disappearance criteria |
| Match before comparing | threshold; deactivation versus thickness stop | observable and termination criterion | cutoff basis and retained residual | stopping criterion and residual inventory |

### 14.8.1 ThermaKin2Ds

TK §3 describes splitting large elements and combining part of a neighboring
element into small elements, conserving species and energy. Its reference
plane remains stationary while the element sizes change.

The manual's remeshing description does not establish a threshold or vent
ledger equivalent to ours. A burnout comparison must state its observable
and termination criterion rather than infer them from shrinking elements.

### 14.8.2 Gpyro V2

GP §6.5 describes retaining a thin inert residual layer when
a cell is nearly consumed. It states a current-to-initial **volume** ratio,
but the active [`NEW_UPDATE_SOLUTION`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_pyro.f90#L450-L468)
marks a reacting cell `CONSUMED` when its current-to-initial **condensed
mass** ratio is at most `EPS`. These criteria differ when bulk density
changes. The [reaction-rate evaluation](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_mass.f90#L68-L125)
then skips consumed cells. This retains a residual inventory instead of
performing our located deactivation event and receiver/vent transfers.

### 14.8.3 FDS

The [wall update](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90#L2440-L2700) checks vanishing
thickness, remeshes layers and handles a wall whose thickness reaches zero.
Pyrolysis.jl keeps a fixed state length and locates a condensed-mass event.
Match the stopping criterion and residual inventory before comparing their
reported burnout times.

### 14.8.4 Sources and numerical evidence

TK §3 documents element adjustment. GP §6.5 is checked against the linked
consumption and reaction-rate routines; the mass-versus-volume discrepancy
is identified above. The FDS solid-phase deformation description is checked
against its wall update. Our located events, receiver transfers and loss
records are implemented in `src/Deactivation/events.jl` (§14.3).

The V-BO cases test specified deactivation and ledger behavior. The retained
V-BO-01 V2 curve lacks a source revision (§18.1.3), so it does not demonstrate
agreement with the pinned implementation. User Guide §§10.2–10.4 explains
how to choose a threshold and distinguish deactivation from a thickness stop.

---

## 14.9 Worked summary of the key relations

**Threshold and margin** (`src/Deactivation/events.jl`):

$$
m^s_i<\varepsilon_m\,m^s_i(0)(1+s),\qquad
g(u)=\min_i\frac{m^s_i-\varepsilon_m m^s_i(0)}{\varepsilon_m m^s_i(0)},
\qquad \varepsilon_m=10^{-2}\ \text{by default},\quad s=\mathrm{rtol}\ \text{at a located event},
$$

with the reactive inventory and its reference in place of the condensed masses at an
order other than one, where the default is `conversion_threshold`/10.

**Band** (`src/Integration/setup.jl`): $\varepsilon_{\rm band}=\max(\varepsilon_m,0.1)$
when the bound correction moves some layer, $\varepsilon_m$ otherwise;
$\varepsilon_m\le\varepsilon_{\rm band}<1$.

**Installation of the correction**: `use_ale`, `deactivation` and some cell with
$\sum_j\mathrm{res}_j m_{j,i}(0)<\varepsilon_m m^s_i(0)$.

**Layer time**: $\tau_{{\rm eq},k}=\lambda_\tau L_{\rm layer}/|\dot L_{\rm layer}|$, $\lambda_\tau=1.8$, at the
layer's first activation ($\Delta z_i<0.3\,\Delta z_i(0)$, $k=1$) and again at
$\Delta z_i<0.1\,\Delta z_i(0)$ ($k=2$), the second blended in over the second switch
(11.24).

**Transfer** (`_merge!`):

$$
\hat m_{j,k}=m_{j,k}+\sum_{d\in\mathcal D}(m_{j,d}-m^{\rm vent}_{j,d}),\qquad
\mathcal{E}_k(T_m;\hat m)=\sum_j m_{j,k}h_j(T_k)+\sum_{d\in\mathcal D}\sum_j(m_{j,d}-m^{\rm vent}_{j,d})h_j(T_d),
$$

with $m^{\rm vent}_{j,d}$ the gas masses of the dead cells on a fixed mesh and zero on a
moving one; on a moving mesh

$$
\hat V_k=\max\Bigl(\sum_{c}V_c,\;V_{\rm s}(\hat m,T_m)+\sum_{c}\bigl[V_c-V_{\rm s}(m_c,T_c)\bigr]\Bigr),
\qquad c\in\{k\}\cup\mathcal D .
$$

**Dead rows** (`src/Assembly/residual.jl`): $du_r/dt=0$ on a differential row,
$0=u_r$ on an algebraic row; identity rows of $W$.

**Pass**: moving mesh, the run below $\varepsilon_{\rm band}$ around the outermost
cell below $\varepsilon_m$ into the live cell beneath it, a bottom run into the live
cell above it, the live cells above moving down into its slots, repeated, a run
beneath live cells whose gas beyond its own pores is `VOID_VOLUME` or more of its
initial volume ending the solve with `:interior`; fixed mesh, the outermost live cell while below
$\varepsilon_m$, or a crossing with the spent cells above it when they reach the
exposed face, a crossing roofed by a cell that holds its material ending the solve
with `:interior`; the last cell lost.

---

## 14.10 Limitations and open issues

1. **Interior voids.** The model carries no conduction or radiation model for a
   gas gap, and no pocket, froth or skin mechanics: a sub-surface crossing is merged
   when the gap it leaves is thermally thin (`VOID_VOLUME`, §14.3.4), and a bubbling
   melt's pocket is represented neither by that merge nor by the stop. A run whose
   gas beyond its own pores is a cavity ends the solve with outcome `:interior`: on
   a fixed mesh a cell emptied beneath one that holds its material (§14.4); on a
   moving mesh a cell that kept its volume while its mass went, which the volume
   law of a cell that vanishes never produces.
2. **One invocation per layer is not guaranteed.** The correction and the band
   bring a layer to the threshold together on the decks of the envelope
   (§14.2.4), but graded meshes, heterogeneous layers and non-uniform reaction
   work against it; the number of invocations is reported, and a band narrower
   than what the slowest cell keeps takes the layer a few cells at a time.
3. **The burst after a layer's deactivation.** Inside the envelope the largest
   per-step rate just after a layer's deactivation stays below the main peak on
   every deck but the graded mesh at 30 cells, where it exceeds it by up to 9.5 %;
   outside it the burst need not converge (§18.8.2).
4. **The envelope's extent.** Materials outside the five decks (other materials,
   thicker or charring layers, higher heating) are not inside the envelope by
   that study. The V-BO-01 ladder at 25 and 100 kW/m², at half and twice its
   pre-exponential factor and with its flux halved or raised by half at 150 s, at
   30 to 120 cells, passes the same QoIs in one or two invocations; its burst
   converges on all but the 100 kW/m² deck and the raised flux (§18.8.2).
5. **Element death is residual-level.** Deactivation on a mesh of more than one
   dimension is refused by `setup`; element death is tested at the residual and
   Jacobian level only (§14.5).
6. **Fixed-mesh losses.** On a fixed mesh the dead cells' gas is vented to the
   event, not to the boundary flux; the conservation audit closes with it as a
   loss (§16). By the boundary's kinematics it is an outflow across the moved
   exposed face, 0.4–18 mg m⁻² per event on our decks; the ledger's word for it is
   bookkeeping, not physics.
7. **The energy forms near the capacity floor.** The temperature form divides by a
   smoothly floored capacity and the enthalpy form inverts the extended relation, and
   the two differ in a cell near emptying. On the gasifier without a residue at order
   0.5 they part when the top cell nears 0.3 % of its mass and end about 1 % of the
   peak, 0.2 % integrated and $10^{-3}$ of the initial mass apart, at 40 and 80 cells,
   with or without events; scaling the floor by $10^{-6}$ removes the difference.
   Neither form is the reference there. V-BO-10b bounds the difference.
8. **Sensitivities across events.** An objective sampled at fixed times is rough
   on the scale of one sample interval in the event time; the finite-difference
   step must exclude such steps (§17.2.2).
