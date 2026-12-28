# 13. Finite-Volume Spatial Discretization

This chapter derives the cell-centered finite-volume discretization that turns the
continuum balances of §3 (Governing Equations) into the semi-discrete mass-matrix
system integrated in §15 (Temporal Integration, the DAE, and the Colored Jacobian). It
describes the face-based mesh (nodes, faces, cells and boundary tags,
`src/Meshes`), the metrics computed from the node positions, the scatter of face
fluxes into extensive cell rows, the kernels that compute the fluxes and the cell
sources (`src/Kernels`), the order in which the residual runs them
(`src/Assembly`), the face values and gradients the fluxes use, mesh generation,
and the mapping from the state vector to the quantities the kernels read
(`src/States`). Every formula below is the one the code evaluates; where the
implementation adds a guard, a floor or a sign choice, it is stated.

The organising principle is that **every transport process is a flux through a
face, and every cell row is extensive**. The integrated unknowns are the
component masses of every cell, $m_{j,i}$ [kg], and an energy state per cell. A
kernel writes a flux per unit area along each face normal; the assembler adds
$-F_fA_f$ to the face's owner and $+F_fA_f$ to its neighbour. Interior faces
therefore cancel in any sum over cells, mass is conserved exactly by the
semi-discrete system, and the energy ledger closes against the boundary fluxes,
the sources and the deactivation events (§16). The coupling of every row to its
neighbours is local, which gives the banded sparsity the colored Jacobian of §15
exploits.

Conventions (binding, from §2, Nomenclature):

- The spatial coordinate is $z$; $z=0$ is the back (tag `:bottom` by default) and
  $z=L$ the exposed surface (tag `:top` by default). Heat enters from the top and the
  material recedes downward.
- $i$ is a cell index, $j$ a component index, $f$ a face index, $n$ a node index
  (and, where it is a count, the number of cells), $r$ a reaction index (overload
  I1). $N_C$ is the number of components.
- A face's normal points from its **owner** cell to its **neighbour** cell, out of
  the domain on a boundary face. $s_{i,f}=+1$ when cell $i$ owns face $f$ and $-1$
  when it is the neighbour. On a face quantity the subscripts $o$ and $n$ denote
  the face's owner and neighbour cells ($d_o$, $T_n$, …).
- A face flux $F_f$ (energy, W m⁻²) or $F_{j,f}$ (mass of component $j$,
  kg m⁻² s⁻¹) is the transport per unit face area along the normal: along $+z$ on
  every interior face and on the last face, along $-z$ (outward) on the first
  face.
- Heat of reaction: $h>0$ endothermic, $Q_\mathrm{rxn}=-\sum_r h_r r_r$.
  $h_j(T)$ is the sensible enthalpy of component $j$ on the $T_\mathrm{ref}$ datum.
- A tilde marks a guarded trial-state quantity (§13.10.3): $\tilde T_i$ the trial
  temperature, $\tilde V_i$ the floored cell volume.

---

## 13.1 Cell-Centered Finite-Volume Layout in 1D

![Nonuniform column with cell centres, node faces, outward boundary normals and equal-and-opposite owner/neighbour flux contributions.](../../assets/figures/01_mesh_anatomy.svg)

**Figure 1. Finite-volume mesh anatomy (schematic).** The pinned back is at `z = 0`; heat enters at the exposed face `z = L(t)`. In one dimension each node is a face. An interior flux is oriented from owner to neighbour and contributes equal and opposite extensive rates, so it cancels from the global balance. Widths are deliberately nonuniform. See Technical Reference §13.1 for the face convention and Figure 2 in §13.4 for the framework.

### 13.1.1 Topology: nodes, faces, cells

Pyrolysis.jl stores its primary unknowns, the component masses and the energy
state, per **cell**: the classic cell-centered (collocated) finite-volume
arrangement. A line of $n$ cells has

$$
n_\text{nodes}=n_\text{faces}=n+1 .
$$

- **Node** $n$ sits at position $z_n$. Node 1 ($z=0$) is pinned. On a moving mesh
  (`use_ale = true`) the node positions are differential unknowns and the node
  velocities algebraic ones (§11.4, §13.10); on a fixed mesh every node is pinned
  and the geometry is computed once.
- **Face** $f$ (`Face{1,1}`) sits at node $f$ and carries its nodes, its two cells
  `cells = (owner, neighbour)`, the neighbour `0` on a boundary face, and a tag:
  face 1 has cells `(1, 0)` and the tag `bottom` (`:bottom` by default); interior
  face $f$ ($2\le f\le n$) has cells `(f − 1, f)` and the tag `:interior`, or the name
  of the interface between two regions it lies on (§13.1.2); face $n+1$ has cells
  `(n, 0)` and the tag `top` (`:top` by default).
- **Cell** $i$ (`Cell{1,2,2}`) lies between nodes $i$ and $i+1$ and is bounded by
  faces $i$ and $i+1$.

Every interior face's owner is the cell below it and its neighbour the cell above,
so its normal points along $+z$; the boundary faces' normals point out of the
domain, $-z$ at face 1 and $+z$ at face $n+1$. A positive interior flux therefore
carries its quantity upward, toward the exposed surface; a positive flux on either
boundary face carries it out of the domain.

> **Implementation note.** `Face`, `Cell`, `MeshTopology` and `Mesh`
> (`src/Meshes/topology.jl`). `MeshTopology{D,C,FT,CT}` holds the coordinate
> system, the faces, the cells, the node count, the boundary tags (tag → face
> ids), the pinned nodes, the Lagrangian nodes (layer interfaces that always move
> with the solid, §11.7.4), the cross-section measure $A_0$, the reference length
> $L_{\text{ref}}$ (`reference_length`, §13.2.4), on a line the
> material axis it runs along (`material_axis`, 1, 2 or 3, or `nothing`; §4.4.11) and
> on a mesh of more dimensions the columns it declares (`columns`: a coordinate axis,
> one unit vector per node, or `nothing`; §13.9.6), both
> kept through a moving mesh's setup and through interface retagging. `Mesh{D}` is the
> topology plus the reference positions of the nodes, the positions at which
> `setup` evaluates the problem's `T_initial` and `ξ_initial` (at the cell
> centres, §12.8). The mesh carries no component count, no initial state and no
> per-cell inventory. Its topology never changes during a solve: deactivation
> (§14) changes which cells are live, recorded in the state layout's mask, and
> never resizes an array.

### 13.1.2 Boundary tags

Boundary conditions are keyed by tag; there are no numeric boundary
identifiers. `line_mesh` tags face 1 `:bottom` and face $n+1$ `:top` (other names
through its `bottom` and `top` keywords); `boundary_tags(topology)` returns the
sorted tags and `boundary_faces(topology, tag)` the face ids that carry one, an
unknown tag being an `ArgumentError`. No tag is required: the thermal boundary
kernel holds one patch per boundary tag of the mesh and, for a material with gas, one
gas binding per tag (§13.7.5), with the conditions the set names, adiabatic and
impermeable for a tag it does not name (§12.7), on every mesh, and `setup` refuses a
boundary-condition set that names a tag the mesh does not have.

On a mesh of two or three dimensions the generator names the sides: `box_mesh` tags
`:left` and `:right` along the first axis and `:bottom` and `:top` along the last (and
`:front` and `:back` along the second of three), the polar meshes their circles
`:inner` and `:outer` and a sector's rays `:start` and `:stop` (§13.9.6, §13.9.7), and
`cell_mesh` whatever its `tag` callback returns. On a meridian section `cell_mesh` tags
the boundary faces on $r=0$ `:axis` itself: their area is zero, the thermal boundary
kernel holds them adiabatic, and no condition may be named on them (§12.7.6). A tag the
condition set declares a symmetry tag is adiabatic and impermeable, its cells taking the
mirror datum in their gradient fits where the conduction fits gradients (§12.7.6).

An interior face carries the tag `:interior`, or the name of the interface it lies
on: a problem with interfaces between regions (§12.8.4) tags the interior faces
between two regions with the interface's name (`retag_interior`). `interior_tags`
lists the tags of interior faces other than `:interior`, sorted, and
`interior_faces(topology, tag)` the interior faces carrying one, in order. The
kernels read the interface properties by face, from tables `setup` builds from
these tags: the contact resistance of the conduction (§13.7.1) and the faces closed
to gas (§13.7.3). `setup` refuses a mesh whose interior faces carry a tag that
names no interface of the problem.

A patch is applied on the face that bounds the live cells on its side,
`live_face(topology, active, f)`: $f$ while its owner is live; otherwise, walking
inward across the block of dead cells, the first face whose owner is live; zero
when no live cell remains on that side. After cells are deactivated, the dead
slots are the outermost ones, so the condition of the line's last face (`:top` by
default) applies at the upper face of the outermost live cell, an interior face
whose $+z$ normal points out of the live region (§14.3.1).

### 13.1.3 What a cell-centered scheme means for accuracy

The unknowns are cell inventories, but fluxes are needed at faces, so every flux
needs a reconstruction from cell values to the face. Diffusion uses a face
coefficient (the distance-weighted harmonic mean) and the two-point difference
along the normal (§13.6, §13.7): for smooth fields on a mesh whose non-uniformity
is smooth, the face gradient is second-order. The resistance-in-series mean keeps
the flux continuous across a material interface that lies on a face; V-HC-04
reproduces the steady piecewise-linear profile of a two-layer slab to integrator
precision for conductivity ratios 10:1 and 100:1 (§18). Because the initial
conditions are sampled at the cell centres, a composition interface that does not
lie on a face is moved to the nearest face (there are no mixed cells); a node
placed on each interface (`line_mesh`, §13.9.4) avoids that
quantization.

Two places are first-order by construction. A **boundary face** is reached from
its cell centre by a one-sided difference over the centre-to-face distance
(§13.2.3), so a face value the condition fixes (a prescribed temperature, the
solved surface temperature) enters with a first-order error at the face; this is
the surface-temperature closure error the coarse-mesh verification cases measure
(§13.12). **Darcy advection** takes its composition upwind, first order in a
composition gradient; its flux, each half cell at its mean pressure, is second order in
the pressure (§13.7.3). The fluxes relative
to a corrected moving mesh are second-order upwind with a smooth slope (§11.6).

---

## 13.2 Geometric Quantities

Every metric is computed from the node positions and the cross-section measure by
`geometry!` (`src/Meshes/geometry.jl`), the only writer of a `MeshGeometry`. The
element type of the metrics follows the positions, so a dual-number state carries
geometry sensitivities and automatic differentiation passes through the geometry.

### 13.2.1 Face areas and cell volumes

With $r$ the node coordinate (the position $z$ in planar geometry, the radius in
cylindrical and spherical geometry) and $A$ the mesh's cross-section measure (the
planar face area [m²], the axial length of a cylinder [m], the solid angle of a
sphere), the coordinate system fixes the face areas and the cell volumes:

| Coordinates | Face area at $r$ | Volume of cell $i$ | $d$ (`geometric_dimension`) | Default $A$ |
|---|---|---|---|---|
| `Planar()` | $A$ | $A\,(r_{i+1}-r_i)$ | 1 | 1 |
| `Cylindrical()` | $2\pi rA$ | $\pi\,(r_{i+1}^2-r_i^2)\,A$ | 2 | 1 |
| `Spherical()` | $Ar^2$ | $A\,(r_{i+1}^3-r_i^3)/3$ | 3 | $4\pi$ |

The cross-section measure $A$ completes the metric of every mesh, by its coordinate
system and its dimension:

| Mesh | `Planar()` | `Cylindrical()` | `Spherical()` |
|---|---|---|---|
| Line | face area [m²], default 1 | axial length [m], default 1 | solid angle [sr], default $4\pi$ |
| Quadrilaterals | depth [m], default 1 | wedge angle $\Theta$ [rad] in $(0,2\pi]$, default $2\pi$ (§13.2.6) | refused |
| Hexahedra | 1 (the cells hold their own areas and volumes) | refused | refused |

The measure must be finite and positive; on hexahedra any other than 1 is refused.
Every area, volume, inventory and flow of a mesh, and so every extensive output, is
that of its measure: per unit area, length or solid angle on a line, of the depth on a
planar mesh of quadrilaterals, of the wedge on a meridian section. `cross_section_area_history`
records the measure in force, in its own unit. A lateral shrinkage law moves it on a planar
line, whose area is $A_0\lambda_A^2$, and on a planar mesh of quadrilaterals, whose depth is
$A_0\lambda_A$ (§10.6.2). It leaves the wedge angle of a meridian section as it is: there no
series records the law's ratio, and $\lambda_A$ is the radius of a side, the mean of its
`sol.boundary_position`, over that of the start.

In every coordinate system $\partial V_i/\partial r_{i+1}=A_{i+1}$ and
$\partial V_i/\partial r_i=-A_i$: the volume changes by the volume its faces sweep,
which is the discrete Geometric Conservation Law (§11.5.2; `test/meshes/test_meshes.jl`,
"volume derivative by AD equals the face sweep operator"), and every cell satisfies
$V_i=\tfrac1d\sum_f A_f\,(x_f\cdot n_f)$. A cylindrical or spherical line that
starts at the axis or the centre has a zero face area there, so that face carries
no flux whatever its condition, as the `:axis` faces of a meridian section carry none
(§13.2.6). On a line from the axis to $r=1$ cm in four
cylindrical cells the face areas are $0$, $0.0157$, $0.0314$, $0.0471$ and
$0.0628$ m² per metre of axial length and the volumes sum to $\pi r^2$ exactly
(`geometry!` on `uniform_mesh(0.01, 4; coordinates = Cylindrical())`).

The volume is **signed**: an inverted trial mesh gives a non-positive volume,
which the state mapping floors for evaluation (§13.2.4) and the admissibility test
reads unfloored (§15.5.4). Under a variable cross section $A$ is an algebraic
unknown of the state (§11.3.3) and enters every area and volume.

### 13.2.2 Cell centres and distances along the normal

The centre of a cell is the midpoint of its two nodes,
$z_i^c=\tfrac12(z_i+z_{i+1})$, in every coordinate system (a radial cell's centre
is the midpoint of its radii, not its volume centroid). Distances are measured
along the face normal:

$$
d_{f,i}=\pm\,(x_f-x_i^c)\cdot n_f\quad(\text{positive out of cell }i),\qquad
d_o+d_n=(x_n^c-x_o^c)\cdot n_f ,
$$

`center_to_face_distance(g, topology, f, i)` and `cell_distance(g, topology, f)`.
On a mesh of more dimensions the centre of a cell is the centroid of its
quadrilateral or hexahedron and the centre of a face the centroid of its edge or
bilinear surface; on a meridian section a cell's centre is the centroid of its
section, not weighted by the radius, and a face's the midpoint of its edge (§13.2.6).
Neither a radial line nor a meridian section takes the volume centroid of the
revolved cell: on a rectangle of the section the centroid lies at the midpoint of the
radii, where the radial line's cell has its centre. On a collapsing face or cell the
centres are guarded (§13.2.4).
On an interior face of a line, $d_o=z_f-z_o^c$ and $d_n=z_n^c-z_f$ are the
half-widths of the two cells and $d_o+d_n$ is the centre-to-centre distance, the
denominator of every two-point gradient. On a uniform mesh $d_o=d_n=\Delta z/2$.
A gradient formed over the cell width instead of the centre distance would carry a
zeroth-order error wherever the mesh's non-uniformity does not vanish under
refinement.

On a mesh of more dimensions the line a two-point flux is taken along, between the two
cell centres of an interior face or between the cell centre and the face centre of a
boundary face, need not lie along the normal. The two-point flux over the distance
$d_o+d_n$ along the normal is the face's flux, exactly for a linear field, where the flux
direction $\mathbf K\hat{\mathbf n}$ of the tensor it reads (the conductivity's, or a gas
transport coefficient's, §13.6.1) lies along that line on both sides of the face: the face
is then **K-orthogonal**, and the angle between $\mathbf K\hat{\mathbf n}$ and the line is
its K-orthogonality defect (§13.6.1, §13.9.7).

### 13.2.3 Boundary distances

At a boundary face the neighbour is absent, and every boundary flux is formed over
the centre-to-face distance $d$ of the face's cell, its half-width
$\tfrac12\Delta z_i$ on a line: the surface energy balance
$q_\mathrm{bc}(T_s)=k\,(T_s-T_\mathrm{cell})/d$ (§12.2; on a mesh of more dimensions
$k$ the normal conductivity $\hat{\mathbf n}\cdot\mathbf K\hat{\mathbf n}$ of the cell's
tensor at the face and $T_\mathrm{cell}$ the cell temperature less the share of the cross
part, §12.2.1), the film-law mass conditions (§12.4) and the pressure conditions
(§12.5), whose half path reads the cell's transport coefficients along the normal
(§13.7.2). On the face that bounds
the live cells after a deactivation, $d$ is the distance from the outermost live
cell's centre to that face.

The interior kernels (conduction, gas transport) visit only interior faces between
two live cells; the boundary faces, and the face that bounds the live cells after
a deactivation, belong to the boundary kernels (§13.7.5). No flux is therefore
computed twice, and no distance other than $d$ enters a boundary flux.

### 13.2.4 Distance and volume floors

Each kernel holds, per face, floors of the two centre-to-face distances:
`DISTANCE_FLOOR_FRACTION = 1e-8` times their values on the reference mesh. Every
distance a flux divides by passes through `smooth_floor(d, d_floor)`, and the
volume used for the concentrations through `smooth_floor(V, V_floor)` with
$V_\mathrm{floor}=10^{-8}\,V_i(0)$ (`VOLUME_FLOOR_FRACTION`). The floors act only
on inverted or collapsed trial meshes: a cell is deactivated long before its
volume approaches $10^{-8}$ of its initial value, and `smooth_floor` is the
identity above twice the floor (§13.10.3), so on every admissible state the
floored value is the geometric one.

**Collapsed faces and cells.** On a mesh of more dimensions a trial state can collapse
a face, its area vector $\mathbf S$ going to zero, or a cell, its volume $V$ going to
zero, where the normal $\mathbf S/\lvert\mathbf S\rvert$ and the centroid $\mathbf m/V$
($\mathbf m$ the cell's first moment) have no value. `geometry!` guards both on lengths
of the mesh's own scale. Each mesh carries its reference length $L_{\text{ref}}$
(`reference_length`): its shortest edge at the positions it is built with, the square
root of its smallest face area on hexahedra, the smallest node distance on a line, where
nothing reads it. With $\ell=10^{-8}L_{\text{ref}}$ (`LENGTH_FLOOR_FRACTION`), and the
metrics taken per unit cross-section measure:

- a face whose area vector has $\mathbf S\cdot\mathbf S<2\ell^{2(D-1)}$ takes the area
  `sqrt(smooth_floor(S·S, ℓ^(2(D−1))))`, at least $\ell^{D-1}$, so its normal, the
  area vector over that area, shrinks smoothly to the zero vector, and its centre moves
  to the mean of its nodes by the weight $1-\mathbf S\cdot\mathbf S/a^2$, $a$ the floored
  area; on a meridian section the floor is on the edge's length, $\ell$, the area being
  $\Theta a(r_1+r_2)/2$ and the centre the edge's midpoint always;
- a cell whose volume (on a meridian section, its section's area) lies within
  $2\cdot10^{-8}L_{\text{ref}}^D$ of zero takes as its centre the mean of its corners
  $\bar{\mathbf x}$ plus $(\mathbf m-V\bar{\mathbf x})$ times the odd cubic in $V$ that
  equals $1/V$ in value and slope at the edge of that band, so the centre is the corners'
  mean at $V=0$; an inverted cell beyond the band keeps $\mathbf m/V$, finite;
- on a meridian section, where a face's area vanishes with its radius however long its
  edge, the relative fluxes floor each face's area at $10^{-8}$ of its reference area
  (`AREA_FLOOR_FRACTION`) and carry nothing through a face of no reference area, the
  axis faces (§11.6.5); on a planar mesh the guarded area suffices.

Above its floor each metric is the unguarded expression, operation for operation; at
and below it each is finite and continuously differentiable in the node positions. No
floor is put on a conductivity: a cell with no conducting mass still conducts nothing
through any face (§7.1.2). The tests evaluate the residual and the dense and colored
Jacobians at a collapsed face, a flattened, a collapsed, an inverted, a bow-tie and a
folded cell, a twisted hexahedral face, and on a meridian section a cell on the axis
whose outer edge lies on the axis and a node at negative radius, and find them finite
and the colored equal to the dense (`test/multid/test_checks.jl`). Every such state fails
the domain test (§11.8, §15.5.4): the guards make a proposal that will be rejected
evaluable, not admissible. Their entries there are finite, not small, and a Rosenbrock
method factors the Jacobian of an accepted state only.

### 13.2.5 Meshes of more than one dimension

`MeshGeometry` also stores the face normals and centres, the **sweep vectors**
`face_sweep[q, f]` $=\int_f N_q\,\mathbf n\,dA$ (the volume face $f$ sweeps per unit
velocity of its $q$-th node; they sum to the area vector $A_f\mathbf n_f$) and the
lumped corner volumes `cell_node_volume[a, i]` $=\int_i N_a\,dV$. On a line the
sweep vector of a face is its area vector and the corner volumes integrate the two
linear shape functions over the shell by two-point Gauss–Legendre quadrature.

On planar meshes of quadrilaterals and hexahedra (dimension $D=2$ or 3; `box_mesh`,
`cell_mesh` and the polar meshes, §13.9.6, §13.9.7) `geometry!` integrates the sweep
vectors exactly over straight or bilinear faces, takes each face's area vector as their
sum, its area as the vector's length and its normal as the vector over the area,
computes the volumes from the divergence identity
$V_i=\tfrac1d\sum_f s_{i,f}\sum_q\mathbf x_q\cdot\mathbf s_{q,f}$, with $d$ the
dimension of the body the mesh describes (`geometric_dimension(topology)`, the mesh's
dimension plus its revolved directions: $D$ on a planar mesh, 3 on a meridian section),
and the centroids and corner volumes by Gauss quadrature of the multilinear map;
`cell_volume_quadrature` is an independent path the tests compare against
(`test/multid/test_meshes.jl`). The metrics are computed per unit cross-section measure,
and the extensive ones (areas, sweep vectors, volumes, corner volumes) are multiplied by
the measure's plain value, a constant of the mesh where no lateral shrinkage law moves it:
the depth of a mesh of quadrilaterals, 1 m by default, and 1 for hexahedra (§13.2.1);
normals and centres do not depend on it. Under a law the depth of a planar mesh of
quadrilaterals is a state, $A_0\lambda_A$ (§10.6.2): `geometry!` takes it as a
`LateralMeasure` of the area unknown and multiplies the metrics by it at that unknown's
number type, so that they carry its derivatives.
On a planar mesh of two dimensions every area, volume, mass, energy and flow, and every
extensive output, is therefore that of the mesh's depth. `solve` runs on these meshes
and on meridian sections (§13.2.6) the reactions, conduction, isotropic or with a tensor
at each face from the frame of the material's axes there and the
cells' conductivities along them (§7.1.3, §13.6.4, §13.7.1), the thermal boundary, gas
transport, each cell's transport coefficients taken along the face normal
and the gas conditions on every tag (§12.4, §13.6.1, §13.7.2), and on a moving mesh the
closures of §11.3.5 or a prescribed mesh velocity. On a mesh that moves, gas transport,
the material's frames and the variable cross section are a mesh of quadrilaterals' under
the column closure: `setup` refuses them under the potential closure, under a prescribed
mesh velocity and on hexahedra. On a fixed mesh whose faces are
K-orthogonal whatever the state (§13.2.2) conduction takes its two-point form (§13.7.1).
In-depth radiation, deactivation and the equidistribution
correction are a line's: `setup` refuses them on a mesh of more dimensions, and element
death (§14.5) is a building block `solve` does not call. Fixed hexahedra run gas transport
as quadrilaterals do.

### 13.2.6 Meridian sections

A mesh of quadrilaterals in cylindrical coordinates (`box_mesh(r, z; coordinates =
Cylindrical())`, `cell_mesh(…; coordinates = Cylindrical())`) is the meridian section of
a body of revolution: node positions $(r,z)$ with $r\ge0$, the section revolved about the
axis $r=0$ over the wedge angle $\Theta$, its cross-section measure, in $(0,2\pi]$ and
$2\pi$ by default. `geometry!` has a method of its own for it, which takes $\Theta$ at its
plain value.

**Faces.** A face is the surface its straight edge sweeps. With $\mathbf E$ the edge's area
vector in the section (the edge from its first node to its second, crossed with the unit
vector out of the section), $L_f$ its length and $r_1$, $r_2$ its nodes' radii, the face's
normal is $\mathbf E/L_f$, its centre the edge's midpoint, and

$$
A_f=\Theta\,L_f\,\frac{r_1+r_2}{2},\qquad
\mathbf s_{1,f}=\Theta\Bigl(\frac{r_1}{3}+\frac{r_2}{6}\Bigr)\mathbf E,\qquad
\mathbf s_{2,f}=\Theta\Bigl(\frac{r_1}{6}+\frac{r_2}{3}\Bigr)\mathbf E ,
$$

the area by Pappus's theorem and the sweep vectors the integrals $\int_f N_q\hat{\mathbf n}\,dA$
with $dA=\Theta\,r\,ds$, which sum to $A_f\hat{\mathbf n}_f$. A face on the axis,
$r_1=r_2=0$, has area and sweep vectors exactly zero and the normal of its edge, $(-1,0)$;
the derivative of its area in either node's radius is $\Theta L_f/2$, finite (§12.7.6).

**Cells.** A cell's volume is the divergence identity in three dimensions,
$V_i=\tfrac13\sum_f s_{i,f}\sum_q\mathbf x_q\cdot\mathbf s_{q,f}=\Theta\int_{\Omega_i}r\,dA$
(the wedge's two planar sides have $\mathbf x\cdot\hat{\mathbf n}=0$ and do not enter), and its
derivative in the node positions is the sweep operator $\sum_f s_{i,f}\mathbf s_{q,f}$
exactly, so the geometric conservation law is an identity of the semi-discrete system on
a meridian section (§11.5.2). Summed over a cell's faces,
$\sum_f s_{i,f}A_f\hat{\mathbf n}_f=\Theta\,\lvert\Omega_i\rvert\,\mathbf e_r$, $\lvert\Omega_i\rvert$
the area of its section: the radial part is what the wedge's two planar sides, which carry
no flux, close. The corner volumes are $\Theta\int_{\Omega_i}N_a\,r\,dA$ by two-point Gauss
quadrature in each direction, exact for the integrand, so a node's lumped volume $W_n$ is
weighted by the radius. A cell's centre is the centroid of its section,
$\int_{\Omega_i}\mathbf x\,dA/\lvert\Omega_i\rvert$, not weighted by the radius. The tests hold
every one of these against closed forms and $12\times12$ Gauss quadrature on generic,
skewed and axis cells, and $\partial V_i/\partial\mathbf x_q$ by automatic differentiation
against the sweep operator, to $10^{-13}$ (`test/multid/test_meshes.jl`).

**A cell's value is its value at the centre.** Initial conditions and sources given as
functions of position are sampled at the cell centres, `AtFace` parameters and the
material's frame at the face centres, as on a radial line. For a field that varies with $r$ the value at the section's
centroid differs from the cell's volume mean at second order, $O(\Delta r^2/r)$, and the
initial inventories are those of the sampled values. The kernels' statements of exactness
for constant and affine fields are statements about these point values: the fluxes read
centres and normals, never a weight (§7.1.3). On a rectangle the section's centroid lies at
the midpoint of the radii, the centre a radial line's cell takes, so a row of rectangles of
one height is the cylindrical line on the same radii, cell for cell (V-HC-10a, §18.2.1).

**The measure and the guards.** The face areas, sweep vectors, volumes and corner volumes
are those of the wedge and scale with $\Theta$; every mass, energy and flow, and every
extensive output, is that of the wedge, of the body at the full turn. Under the guards of
§13.2.4 an edge shorter than $\sqrt2\,\ell$ takes the floored length, and a cell's centre is
guarded on its section's area, within $2\cdot10^{-8}L_{\text{ref}}^2$ of zero, the wedge
angle not entering either floor.

**Validity and the axis.** A cell is valid when its corner Jacobians in the section are
positive, as on a planar mesh (§11.8); a cell with an edge on the axis is an ordinary
quadrilateral of the section, its off-axis corners at positive radius exactly when its
corner Jacobians at the axis are positive. The corner fraction at which a solve on a moving
mesh ends is read from the same determinants, without the weight $r$ (§11.8).
A node at negative radius is refused by the
generators, by name, and on a moving mesh it makes a state inadmissible beyond its position
tolerance (§11.8). The axis faces take no condition and the cells on them the mirror datum
(§12.7.6).

**What a meridian section holds.** A body of revolution: a material or a load that varies
with the angle about the axis is outside it. A material conducting per axis under an
orientation has its frame's components in $(r,z,\theta)$ at each face, and `setup` requires
the azimuth to be a principal direction of every group of axes that share a conductivity
law and, where gas moves, of every group that shares its permeability and gas transfer
coefficient laws, at every face centre, within $10^{-8}$, and the radial direction one at
the axis faces (§7.1.3): the grain along the axis or along $r$ passes, and a body with its
grain across the axis, whose axes turn out of the section into the azimuth, is a planar
section and is refused by name, unless the axes that turn out share one law. What
§13.2.5 lists runs on it, fixed or moving (§11.3.5), and a lateral shrinkage law where the
columns run along the axis of revolution (§11.3.3). A moving section is verified against
manufactured solutions and its lines (V-MMS-07, V-CPL-07b, c and e), and gas
transport on a fixed one against exact solutions and its line (V-GT-11, V-GT-13d and
e); gas transport on a moving section, phase changes and regions that hold different
components run on the same code without a verification case.

---

## 13.3 The Divergence: Face Fluxes Scattered into Extensive Rows

### 13.3.1 The scatter

By the divergence theorem the rate of change of a cell inventory is its source
minus the net flux out through its faces. With $F_f$ the flux per unit area along
the normal of face $f$,

$$
-\oint_{\partial\Omega_i}\mathbf F\cdot\hat{\mathbf n}\,dS
\;\longrightarrow\;
-\sum_{f\in\partial i}s_{i,f}\,A_f\,F_f .
$$

The assembler loops over the faces once: with $(o,n)$ the face's cells it
subtracts $F_fA_f$ from the row of $o$ and, on an interior face, adds it to the
row of $n$. For cell $i$ of a line, face $i$ (below, cell $i$ its neighbour)
contributes $+A_iF_i$ and face $i+1$ (above, cell $i$ its owner) contributes
$-A_{i+1}F_{i+1}$: the inflow from below minus the outflow above. On the bottom face
cell 1 is the owner and the normal points out through the back, so a positive
$F_1$ removes $A_1F_1$ from cell 1.

The rows are **extensive** (kg s⁻¹ for masses, W for energy) and the code never
divides by a volume: $(1/V_i)\sum_f s_{i,f}A_fF_f$ is the discrete divergence of §2,
positive for net outflow, but the volume enters only through the concentrations
$\xi_{j,i}=m_{j,i}/\tilde V_i$ the kernels read.

> **Implementation note.** `assemble_rows!` (`src/Assembly/residual.jl`) is the
> only writer of `du`. It scatters `F_energy` into the energy rows and `F_mass`
> into the face-flux part of the mass rates (`M_flux`), writes the mass, energy,
> radiation, position, velocity, history, cross-section and deformation rows, and
> writes the dead rows last.

### 13.3.2 The mass rows

$$
\frac{dm_{j,i}}{dt}=\omega_{j,i}\tilde V_i+\dot M_{j,i},\qquad
\dot M_{j,i}=-\sum_{f\in\partial i}s_{i,f}\,A_f\,F_{j,f},
$$

with $\omega_{j,i}\tilde V_i$ [kg s⁻¹] the cell's reaction source (plus an external
mass source, §13.5.4). The face fluxes $F_{j,f}$ are those of the gas transport
(gas components only, §13.7) and, under a correction, the relative fluxes (every
component, §13.8). On a mesh that rides the skeleton, a condensed component has
no face flux and its row is its reaction source. Because the masses are the
states, a shrinking cell needs no dilation term: its concentrations rise as its
volume falls (§11.3.4).

### 13.3.3 Discrete conservation

Summing the face-flux parts over the cells, every interior face appears once with
$s_{i,f}=+1$ and once with $s_{i,f}=-1$ and the same $A_fF_{j,f}$, so

$$
\sum_{i}\dot M_{j,i}=-\sum_{f\ \text{boundary}}A_f\,F_{j,f},
$$

the discrete analogue of Gauss's theorem. The stoichiometry closes per reaction
(§6.5.3), so $\sum_j\omega_{j,i}=0$ and the column's total mass changes only by the
boundary outflow. The relation is linear in the state, so every step of a
Runge–Kutta or Rosenbrock method preserves it to round-off; the mass ledger of §16
closes to the integrator's tolerance on that basis. `test/assembly/test_residual_jacobian.jl`
("row assembly conserves mass and scatters fluxes antisymmetrically") asserts it on
a closed slab: the mass rows sum to zero within $10^{-12}$ of the largest mass row,
and in the enthalpy form the energy rows sum to the reaction heats and formation
terms within $10^{-12}$ relative, the conduction fluxes cancelling pairwise.

### 13.3.4 The energy row

With $S_{E,i}$ [W] the cell's energy sources (the reaction heat
$Q_{\mathrm{rxn},i}\tilde V_i$ and the radiative source under radiative transfer, §13.5) and $F_f$ the face energy flux (the
conduction, the enthalpy the mass fluxes carry, and on a boundary face the flux of
the condition, §13.7), the cell's energy right-hand side is

$$
E_i=S_{E,i}-\sum_{f\in\partial i}s_{i,f}\,A_f\,F_f .
$$

**Temperature form** (`energy_state = :temperature`, the default):

$$
\frac{dT_i}{dt}=\frac{E_i-\sum_j h_j(T_i)\,\dot M_{j,i}}{C_i}+S_{T,i},
\qquad C_i=\mathrm{smooth\_floor}\Bigl(\sum_j m_{j,i}\,c_{p,j}(\tilde T_i),\ \rho c_{p,\mathrm{floor}}V_i(0)\Bigr),
$$

with $\rho c_{p,\mathrm{floor}}=10^3$ J m⁻³ K⁻¹. Substituting $E_i$ and the face
flux of §13.7,

$$
C_i\frac{dT_i}{dt}=S_{E,i}-\sum_{f\in\partial i}s_{i,f}A_f\Bigl[q_f+\sum_jF_{j,f}\bigl(h_j(T_f)-h_j(T_i)\bigr)\Bigr]+C_iS_{T,i}:
$$

the gas enthalpy enters through its difference from the cell enthalpy. At an
incoming boundary, use the specified incoming temperature and reservoir heat;
an LTE film uses the equivalent converted wall-film representation (§9.5). A mass flux carried at the cell's own temperature neither heats
nor cools it; gas that leaves through a hotter face takes the enthalpy difference
with it. This is the semi-discrete form of the gas-advection term
$-\sum_j c_{p,j}\,\mathbf J_j\cdot\nabla T$ (§7.4), written as a face flux so that
it telescopes with the rest.

**Enthalpy form** (`energy_state = :enthalpy`):

$$
\frac{dH_i}{dt}=E_i+\sum_j\omega_{j,i}\tilde V_i\,h_j(T_i)+C_iS_{T,i},
\qquad H_i=\sum_j m_{j,i}h_j(T_i)\ \ (\text{regularized, §13.10.4}).
$$

The formation term $\sum_j\omega_{j,i}\tilde V_ih_j(T_i)$ appears because the
reaction heats are quoted at the local temperature (§6.6.3). The two forms are the
same balance, $dH_i/dt=C_i\,dT_i/dt+\sum_jh_j(T_i)\,dm_{j,i}/dt$. The enthalpy form is
a linear invariant every Runge–Kutta step conserves to round-off; the temperature
form conserves energy to the integrator's order (§16.5.2). $S_{T,i}$ is an external
temperature-rate source (§13.5.4), zero in a production solve.

### 13.3.5 Dead rows

After a deactivation (§14.3) the rows of a dead cell, and of the nodes and faces
beyond the live region, are identity rows: a zero derivative on a differential row
and $u_r$ itself on an algebraic row (`_dead_rows!`). The state length never
changes, the integrator's matrix stays nonsingular, and the live block is the
compacted problem's (§15.11). The interior kernels skip every face with a dead
cell, and the boundary kernels apply their conditions at `live_face` (§13.1.2).

---

## 13.4 Kernels and the Assembly Order

![Flow from fixed topology and reference data through setup and evolving state to geometry, derived fields, correction, kernels, closures and residual assembly.](../../assets/figures/02_mesh_framework.svg)

**Figure 2. Mesh framework (schematic).** Read left to right for one residual evaluation. Setup fixes connectivity and row layout; positions, inventories, cross section and the activity mask evolve. Geometry and derived fields feed correction, kernels and closure before assembly. Correction precedes face fluxes, and gas transport precedes the thermal boundary calculation. External sources and masking enter the final assembly; §13.4 gives the implementation details.

### 13.4.1 The kernel contract

A kernel (a subtype of `Kernel`, `src/Kernels`) implements
`contribute!(c, kernel, ds, topology, material, t)`: it adds its face fluxes and cell
sources to a `Contributions` buffer `c`, reading only the derived state `ds`
(§13.10), the topology and metrics, the material and the boundary conditions it
holds. It never reads the state vector, the row derivatives, or another kernel's
output except through the buffer, in the order the assembler fixes. The buffer's
fields:

| Field | Size | Units | Written by |
|---|---|---|---|
| `F_mass` | $N_C\times n_\text{faces}$ | kg m⁻² s⁻¹ | gas transport, relative fluxes |
| `F_energy` | $n_\text{faces}$ | W m⁻² | conduction, gas transport (carried enthalpy), thermal boundary, relative fluxes |
| `S_mass` | $N_C\times n$ | kg s⁻¹ | reactions, external sources |
| `S_energy` | $n$ | W | reactions, radiative transfer |
| $\theta$ | $n$ | s⁻¹ | mesh closure (strain rates) |
| `M_flux` | $N_C\times n$ | kg s⁻¹ | assembler ($\dot M_{j,i}$) |
| `T_face` | $n_\text{faces}$ | K | thermal boundary (surface temperatures) |
| `r_radiation` | $N_\text{rad}\times n_\text{faces}$ | W m⁻² | radiative transfer (algebraic residuals) |
| `r_velocity`, `r_multiplier` | $D\,n_\text{nodes}$, $n$ | — | mesh closure (algebraic residuals) |
| `F_carried`, `S_carried` | $2\times n_\text{faces}$, $2\times n$ | kg m⁻² s⁻¹, kg s⁻¹ | relative fluxes, mesh closure (conversion-history pair) |
| `gradient` | $D\times n$ | K m⁻¹ | conduction ($D\ge2$, off the two-point path of §13.7.1) |
| `axis_conductivity` | $3\times n$ | W m⁻¹ K⁻¹ | conduction under the material's frames (the conductivities along the three axes) |
| `axis_transport` | $3(N_g+3)\times n$ | per row | gas transport under the material's frames (along each axis the wall coefficient of each of the $N_g$ gases, the molecular resistance, the Darcy mobility and the conductivity) |

`reset!` zeroes the fluxes, the sources and the algebraic residuals before the
kernels run; the assembler zeroes `M_flux`; `T_face` and `gradient` are overwritten.

### 13.4.2 The kernels and their order

`setup` builds the kernel tuple in assembler order (`_kernels`,
`src/Integration/setup.jl`):

1. `ReactionKernel`, when the material has reactions (§13.5.1).
2. `PhaseChangeKernel`, when the material has phase changes (§13.5.2).
3. `GasTransportKernel{M}`, for mobile gas, with the declared `LumpedTransfer`
   or `DustyGas`, on a line, a fixed mesh of more dimensions or one of two dimensions that
   the column closure moves; on a mesh of more dimensions it
   holds the material's frames at the faces where the conductivity or a gas
   transport law differs between the material's axes (§13.7.2). Gas-bearing sealed
   materials still evaluate their EOS;
   `NoGasTransport` is reserved for materials without gas components.
4. `RadiativeTransferKernel`, under `RADIATIVE_TRANSFER` (§13.5.3).
5. `ConductionKernel`, always (§13.7.1); on a fixed mesh of more dimensions whose
   faces are K-orthogonal whatever the state, in its two-point form (`TwoPoint`).
6. `ThermalBoundaryKernel`, always (§13.7.5).
7. `RelativeFluxKernel`, when the correction is not `NoCorrection`: the
   equidistribution correction or a prescribed mesh velocity (§13.8).

One residual evaluation (§15.3) runs `derive!` (the state mapping, §13.10), then
`correction!` (the node corrections $c_n$, §11.7), `reset!`, the kernels in this
order, `closure_rows!` (the strain rates $\theta_i$ from the reaction and phase-change mass
sources at the trial temperature, the history sources and the velocity-row residuals,
§11.3), `add_sources!` (§13.5.4), and `assemble_rows!` (§13.3). The order matters in
three places:

- **Coupled boundary exchange.** The thermal boundary kernel solves and stores
  boundary species and carried-energy fluxes together. Interior gas transport
  uses its own shared face state.
- **The relative fluxes after the thermal boundary.** The surface balance and its
  blowing models see the gas-transport fluxes alone.
- **The closure after the kernels and before the external sources.** The strain
  rates are the reactions' alone; a manufactured mass source does not move the mesh.

Every physics option is a type parameter of the definition (the kernel tuple's
type, the layout's flags, the closure), so `residual!` has one method and
`find_kernel` resolves a kernel at compile time.

### 13.4.3 Buffers and element types

The residual is a pure function of the state, the time and an immutable
`ResidualDefinition` (the layout, the state setup, the kernels, the closure and the
external sources), writing into a `ResidualWorkspace` of buffers: the derived state and
the contributions with `Float64` elements, and their twins for every dual-number
element type the colored Jacobian evaluates the residual at, built on first use
(`src/Assembly/definition.jl`; §15.2). The sizes are fixed for the whole solve; a
dead cell keeps its slots and the kernels skip it. After warm-up a residual and a
colored Jacobian allocate nothing (`test/jacobian/test_allocations.jl`, on 100-cell
columns in both energy forms).

---

## 13.5 Cell Sources: Reactions, Phase Changes, In-Depth Radiation, External Sources

### 13.5.1 Reaction sources

`ReactionKernel` evaluates, cell by cell, at the concentrations
$\xi_{j,i}=m_{j,i}/\tilde V_i$ as stored (not their positive part) and at the trial
temperature $\tilde T_i$: the reaction rates $r_r$ (Arrhenius with the smooth
temperature gates and the material's `DepletionLimiter`, the one-sided limiter whose
rate is zero at and below zero reactant concentration, §6.1–§6.3), the species
sources $\omega_{j,i}=\sum_r\nu_{r,j}r_r$ and the reaction heat
$Q_{\mathrm{rxn},i}=-\sum_rh_rr_r$ with the heats quoted at the local temperature
(§6.6). It adds

$$
S_{\text{mass},j,i}\mathrel{+}=\omega_{j,i}\tilde V_i,\qquad
S_{E,i}\mathrel{+}=Q_{\mathrm{rxn},i}\tilde V_i .
$$

With the limiter enabled, a cell in which every reaction has a reactant at or
below zero concentration is skipped: its rates and every derivative of them are
exactly zero. Where the regions hold different components (§12.8.4), a reaction
whose reactant a cell does not hold contributes nothing there, whatever its rate at
zero reactant: the kernel holds the table of the cells in which each reaction may
run (reactions × cells, `nothing` when every cell holds every component) and sets
the other rates to zero before forming the sources. The mass sources are also what
the mesh closure reads for the strain rates (§11.3.1).

### 13.5.2 Phase-change sources

`PhaseChangeKernel` (`src/Kernels/phase_change.jl`), present only for a material with
phase changes, follows the reaction kernel. For each live cell and each phase change
(§6.7) it reads, from the derived state, the signed concentrations $\xi_w$, $\xi_v$ of
the liquid and its vapour, the positive-part concentrations $\xi^{+}_s$ of the sorbing
solids, the trial temperature $\tilde T_i$, the guarded pore fraction $\varphi_i$ and the
sensible enthalpies $h_w$, $h_v$ of the two components at $\tilde T_i$; it forms the
moisture content (6.10), the rate (6.15) and the heat (6.16), and adds

$$
S_{\text{mass},w,i}\mathrel{-}=r_{\text{pc}}\tilde V_i,\qquad
S_{\text{mass},v,i}\mathrel{+}=r_{\text{pc}}\tilde V_i,\qquad
S_{E,i}\mathrel{-}=h_{\text{pc}}\,r_{\text{pc}}\tilde V_i .
$$

The signed liquid and vapour make both ends restoring (§6.7.3); a dead cell
contributes nothing, nor does a phase change in a cell that does not hold its liquid
(§12.8.4), whatever its activity at zero moisture. The kernel holds the table of the
cells in which each phase change may run (phase changes × cells), `nothing` when
every cell holds every component. The liquid's mass source is a condensed source,
which the strain rate of a moving mesh
reads like a reaction's (§10.2), and the heat is built from the same $h_w$, $h_v$ that the formation
term of the inventory form uses, which cancels them (§6.7.4). `phase_change_exchange`
reads the gross evaporation and condensation of a cell through the kernel's own rate
and table, for the solution's `evaporation_rate` and `condensation_rate` extras.

### 13.5.3 Radiative transfer: the face fluxes

Under `RADIATIVE_TRANSFER` the radiation field is carried as algebraic unknowns of the state:
the two hemispherical fluxes $I^-_f$, $I^+_f$ of every face and one beam $I_{h,f}$ per
direction of a collimated or cone heater (§8.7.1). `RadiativeTransferKernel` orders the
cells from the exposed face (the line's end at which the radiation enters, §8.4.1) into
the depth and, for each cell
$i$, records its upstream face $u$ (toward the exposed face) and its downstream face $d$.
Its rows (8.5) are, for each live cell,

$$
0=I^-_d-\big[\mathcal B_i+(I^-_u-\mathcal B_i)\,e^{-\tau_i/\bar\mu}\big],\qquad
0=I^+_u-\big[\mathcal B_i+(I^+_d-\mathcal B_i)\,e^{-\tau_i/\bar\mu}\big],\qquad
0=I_{h,d}-I_{h,u}\,e^{-\tau_i/\mu_h},
$$

with $\mathcal B_i=\sigma\tilde T_i^4$, $\tau_i=\alpha_i\Delta z_i$, $\alpha_i$ the
cell's absorption coefficient at the positive-part concentrations and $\Delta z_i$ the sum
of its two floored centre-to-face distances, and the boundary rows of the exposed face
(a gray interface at the first live cell's $\varepsilon$, §8.4.1), of each beam where it
enters (§8.4.2) and of the back (a mirror or an open interface, §8.4.3). The cell
absorbs what enters through its two faces less what leaves,

$$
S_{E,i}\mathrel{+}=A_u\big(I^-_u-I^+_u\big)-A_d\big(I^-_d-I^+_d\big)+\sum_h\big(A_uI_{h,u}-A_dI_{h,d}\big),
$$

the exact cell average of (8.2) for its constant emission, so the sources telescope to
the net radiation entering through the exposed face less the net radiation leaving
through the back (`test/kernels/test_radiative_transfer.jl`, "the cell sources
telescope"). Each row reads one cell, its own face and the next face along its
direction, so the Jacobian stays banded where the eliminated recurrence would couple
every cell to every other. After cells are deactivated the exposed face is the first
live cell's upstream face, and the faces upstream of it carry identity rows. Under
`RADIATIVE_TRANSFER` the radiative members of the boundary conditions contribute
nothing to the surface balance; convection and prescribed fluxes stay at the surface.
`setup` refuses radiative transfer off planar coordinates, where the fluxes per unit
face area and the face areas would disagree. The model and its limits are §8.

### 13.5.4 External sources

`VolumetricSources(mass, energy)` (`src/Assembly/definition.jl`) adds external
sources for verification by manufactured solutions (§18.2): `mass(z, t)` returns
the volumetric mass source of every component [kg m⁻³ s⁻¹], added to `S_mass` as
$S\,\tilde V_i$ after the closure has read the reaction sources; `energy(z, t)`
returns a temperature-rate source $S_T$ [K s⁻¹], added to the temperature row as
$S_T$ and to the enthalpy row as $C_iS_T$. Both are pure functions of the cell-centre
position and the time, so the colored Jacobian differentiates the residual with
them exactly. The default is `NoSources()`. The ledger of §16 does not include them.

---

## 13.6 Gradient and Face-Value Reconstruction

### 13.6.1 Two-point normal gradients

On a line every gradient a flux uses is the two-point difference along the face
normal, for a cell field $\Phi$,

$$
\Bigl(\frac{\partial\Phi}{\partial n}\Bigr)_f=\frac{\Phi_n-\Phi_o}{d_o+d_n},
$$

second-order at the face for a smooth field on a uniform mesh and on a mesh whose
non-uniformity is smooth. No cell-centred gradient is formed on a line: neither
conduction nor gas transport needs one, and the enthalpy the gas carries is a face
flux (§13.7.4), not a cell source built on a cell gradient. At a boundary face the
gradient is one-sided over the centre-to-face distance, $(\Phi_s-\Phi_i)/d$,
with $\Phi_s$ the face value the condition supplies (the surface temperature of
the surface balance, the film law's face concentration); it is first-order at the
face (§13.1.3).

**The gas flux on a mesh of more dimensions.** The gas transport forms its flux on every
mesh as on a line: the interface law of each face between its two half cells (§9.6,
§13.7.2, §13.7.3), over their centre-to-face distances along the normal, each side with
its transport coefficients along the normal. It fits no cell gradient and carries no cross
part, so on a mesh of two or three dimensions its flux is the two-point flux along the
normal, which is the face's flux where the face is K-orthogonal for the gas (§13.2.2).
The directions the law carries gas along are those of $\mathbf C_{i,f}\hat{\mathbf n}$
for two tensors, the Darcy mobility's and the first gas's wall coefficient's,
$\mathbf C_{i,f}=\sum_a c_{i,a}\,\mathbf p_a\mathbf p_a^{\mathsf T}$, with $c_{i,a}$ the
cell's coefficient along material axis $a$ at the state and $\mathbf p_a$ the frame's axes
at the face (§7.1.3); without the material's frames each is a multiple of the identity.
The two hold every direction the law has: under the lumped law every gas has the same
transfer coefficient, and under the dusty-gas law every gas's wall coefficient is one
geometry factor times a constant and the molecular resistance is isotropic, the
tortuosity being a scalar. On a moving mesh of two dimensions gas moves under the column
closure alone (§11.3.5): the faces, the distances and the material's frames are those of
the state, and since the cells are the solid's no relative flux joins the gas flux.

**The K-orthogonality report.** `Kernels.gas_orthogonality(kernel, ds, topology;
exchanging)` measures at a state the angle between $\mathbf C_{i,f}\hat{\mathbf n}$ and
the line the two-point flux is taken along, the largest over a face's sides and the two
tensors, over the faces that carry gas: the interior faces between live cells that are
not sealed, and the boundary faces under a reservoir, a hydraulic resistance or a
pressure gradient (`Kernels.exchanging_faces`), whose flux runs from the cell centre to
the face centre; a face under a prescribed species flux has no half path. It returns the
largest angle, the face it sits on, the mean angle and the number of faces counted. A
side whose $\lvert\mathbf C_{i,f}\hat{\mathbf n}\rvert$ is at most $10^{-10}$
(`ALIGNED_TOLERANCE`) of its tensor's largest coefficient along the axes carries nothing
along the normal and has no defect for that tensor. Without frames the defect is the
angle between the normal and the line, a property of the mesh. `setup` evaluates it at
the start state: above 1° (`GAS_ORTHOGONALITY_TOLERANCE`) it refuses the problem, "the
mesh is not aligned with the gas transport: at the face … of :… the flux direction K n
lies …° off the line the two-point flux is taken along (at most 1° is accepted; mean …°
over … faces)", and above $10^{-8}$ rad it reports the defect once, "setup(): the gas
transport is K-orthogonal to within …° (face …; mean …° over … faces)". On one face the
two-point flux leaves out at most the tangent of the defect times the flux a tangential
gradient as large as the normal one would drive, 1.7 % at 1°, and that error does not fall
under refinement: in V-GT-10d, the grain turned to a defect of 0.75°, each side's outflow is
$9.5\times10^{-4}$ of itself off the exact one on 8 to 64 cells along $z$. The solution saves the
largest defect at every saved time (`sol.gas.orthogonality`, §12.9.1).

**The start of a moving mesh.** `setup` makes the same test once, on the mesh as built,
whether or not it moves, and on a moving mesh the refusal goes on "; a moving mesh carries
gas from a start that meets this, its rows normal to its columns and the grain along
either". The test asks whether the two-point flux is exact on the mesh as built, not
whether the grain lies on the mesh lines: on a face along a grain that follows tilted rows
$\mathbf C_{i,f}\hat{\mathbf n}$ lies along the normal and the defect is the tilt of the
row, whatever the ratio of the coefficients. A mesh whose rows start tilted by more than
1°, a tapered sample or a mesh built from the end of an earlier run among them, is refused
even with the grain exactly along them, though a solve may tilt its rows further.

**A defect that changes with the state.** On a fixed mesh, where at every face the groups of
material axes that share their gas transport laws carry the normal along one direction (the
in-plane blocks of their projectors applied to the normal parallel or zero:
`steady_direction`), the direction of $\mathbf C_{i,f}\hat{\mathbf n}$ is the same at every
state, and the defect at the start is the run's. Where two groups of different laws both
have a part along a normal, the ratio of their coefficients, which the composition and
the temperature change, turns $\mathbf C_{i,f}\hat{\mathbf n}$: the solve then reads the
defect at the end of every accepted step and ends at the first past 1°, with return code
`:Terminated`, outcome `:misaligned` and the warning "solve(): the solve ends at t = …,
where the gas transport's flux direction lies …° off the line of the two-point flux at
the face … (:misaligned; at most 1° is accepted)" (§14.6, §15.5.3).

**What the two-point flux leaves out.** With $\hat{\mathbf c}$ the unit direction of the
line a face's flux is taken along and $\hat{\mathbf t}$ the unit direction along the face,
what a tensor carries along the normal splits into

$$
\mathbf C_{i,f}\hat{\mathbf n}=c_{\text{tp}}\,\hat{\mathbf c}+c_{\text{dr}}\,\hat{\mathbf t},
\qquad
c_{\text{tp}}=\frac{\hat{\mathbf n}\cdot\mathbf C_{i,f}\hat{\mathbf n}}{\hat{\mathbf n}\cdot\hat{\mathbf c}},
\qquad
c_{\text{dr}}=\hat{\mathbf t}\cdot\mathbf C_{i,f}\hat{\mathbf n}-c_{\text{tp}}\,(\hat{\mathbf c}\cdot\hat{\mathbf t}).
$$

The two-point flux is that of $c_{\text{tp}}$; it leaves out the part of $c_{\text{dr}}$,
which a pressure gradient along the face drives. `Kernels.dropped_conductance(kernel, ds,
topology; exchanging)` measures that part at a state as a share of the conductance along
the grain, the **dropped conductance**

$$
\eta_{\text{dr}}=\frac{\lvert c_{\text{dr}}\rvert}{c_g},
$$

the largest over the faces, the sides and the two tensors the K-orthogonality report reads,
and returns it with the face it sits on, the angle between that face's normal and its line,
and the number of faces counted. The grain is the first of the material's axes that has a
part in the mesh's directions, whether or not it is the most permeable. On a mesh of two
dimensions $c_g=\mathbf p_a\cdot\mathbf C_{i,f}\,\mathbf p_a/\lvert\mathbf p_a\rvert^2$ with
$\mathbf p_a$ that axis's part, the axis's own coefficient where it lies in the mesh's
plane; on a mesh of hexahedra $c_g$ is the coefficient along the first axis. Without the
material's frames each tensor is a multiple of the identity and $\eta_{\text{dr}}$ is the
tangent of the angle between the normal and the line. Where the grain carries nothing
$\eta_{\text{dr}}$ is infinite as soon as $\lvert c_{\text{dr}}\rvert$ is above $10^{-10}$ of
$\lvert\mathbf C_{i,f}\hat{\mathbf n}\rvert$. On rows tilted by $\vartheta_{\text{row}}$
whose grain lies along the rows or along the columns, where frames convected with the mesh
keep it (§7.1.3),

$$
\eta_{\text{dr}}=\frac{\tan\vartheta_{\text{row}}}{\mathcal R},
$$

with $\mathcal R$ the ratio of the conductances along and across the grain, above one or below it.
A share of 0.3 is a tilt of 17° at $\mathcal R=1$, a material that passes gas alike in every
direction, of 72° at $\mathcal R=10$ and of 1.7° at $\mathcal R=0.1$.

**The alternation of the rows.** Where the rows of a mesh, the faces across its columns,
zigzag from one column to the next, the two-point flux takes the gas straight from one cell
centre to the next where the grain follows the bent row. The error then follows the slope of
the zigzag, which $\eta_{\text{dr}}$ does not show. `Meshes.row_alternation(rows,
face_normal)` measures that slope. With $\vartheta_k$ the signed angle from the normal of
row face $k$ on the reference mesh to its normal at the state, and $k-1$ and $k+1$ the faces
beside it in its row (`Meshes.row_faces`), the face alternates by

$$
\tfrac12\min\bigl(\lvert\tan\vartheta_k-\tan\vartheta_{k-1}\rvert,\;
\lvert\tan\vartheta_{k+1}-\tan\vartheta_k\rvert\bigr)
$$

where $\tan\vartheta_k$ lies above, or below, both its neighbours', and by zero elsewhere
and at a row's end; the mesh's alternation is the largest over its row faces. Rows that
zigzag by slopes of $\pm0.2$ read 0.2; a uniform tilt, a smooth hump and a single bend do not
count as alternation and read zero, whatever their slope. What it measures is the zigzag
whose period is two columns: rows that rise over two columns and fall over the next two hold
no face whose tilt lies beyond those of both faces beside it, and read zero as well.

**The two stops of a moving mesh.** With gas transport on a moving mesh of two dimensions the
solve reads both measures at the end of every accepted step, and ends at the first state past
either limit with return code `:Terminated` and outcome `:misaligned` (§14.6, §15.5.3):

- where $\eta_{\text{dr}}$ is above 0.3 (`DROPPED_CONDUCTANCE_LIMIT`), with the warning
  "solve(): the solve ends at t = …, where the two-point flux leaves out … of the gas
  conductance along the grain at the face … (its row tilted by …°): :misaligned", whose tilt
  is the angle between the face's normal and its line;
- where the alternation is above 0.2 (`ROW_ALTERNATION_LIMIT`), with the warning "solve():
  the solve ends at t = …, where the mesh's rows alternate from one column to the next by a
  slope of … at the face … (at most 0.2 is accepted): :misaligned".

A state past both limits is reported by the first. The K-orthogonality defect is held to 1°
at the start alone: a solve whose rows tilt passes it. On a fixed mesh no stop reads the two
measures. A solution reports both, with the tilt: `sol.gas.dropped_conductance` on a fixed
mesh as on a moving one, `extras.row_alternation` and `extras.row_tilt` on a moving mesh that
declares its columns (§12.9.1). The stops read every accepted step and the series the saved
times, between which a transient can pass.

**What was measured on tilted rows.** The two limits end a solve whose gas flux may be far
off, and neither bounds the error of one that runs on. The error was measured on steady Darcy
flows through a slab 0.10 m long and 0.02 m thick with tilted rows, on 200 × 40 cells unless
another mesh is named, against bilinear finite elements on two or four times the mesh in each
direction, the conductance tensor turned with the rows. Each figure is the largest error over
several flows, the slab open at its top, at its ends or at both and the gas made uniformly,
graded along the slab or in its top fifth; the peak pressure is read as the peak of
$P^2-P_0^2$, with $P_0$ the ambient pressure.

On rows that tilt smoothly the error grows with the tilt. With the rows shaped as one hump
(24°) or as two, three and four periods of a cosine, the peak pressure was off by, in percent:

| Largest tilt | $\eta_{\text{dr}}$ at $\mathcal R=10$ | Grain along the rows, $\mathcal R=10$ | $\mathcal R=30$ | $\mathcal R=10^2$ | Grain along the columns, $\mathcal R=10$ |
|---|---|---|---|---|---|
| 24° | 0.04 | 2.5 | 1.8 | 1.2 | 2.6 |
| 41° | 0.09 | 5.0 | 3.8 | 2.3 | 2.7 |
| 53° | 0.13 | 7.9 | 5.8 | 3.0 | 5.1 |
| 60° | 0.17 | 10.2 | 7.6 | 3.9 | 7.4 |

The table's reference is four times the mesh. At $\mathcal R=10$ the peak pressure was off by
5 % at 41°, by 8 % at 53° and by 10 % at 60°, tilts the limit of 0.3 admits. The shares of the outflow
through an end and through each quarter of the top were within 1.3 percentage points. The
error does not vanish with the mesh: on 100 × 20 cells, with the grain along the rows at
$\mathcal R=10$, the peak pressure was off by 5.2 % at 32°, 8.9 % at 53° and 10.8 % at 60°. V-GT-14
solves flows of this kind on a slab that `closure = :column` moves, its nodes placed where a
shrinkage leaves them:

- at $\mathcal R$ from $10^2$ to $10^4$, on rows tilted by up to 10.7° and 17.4°, the peak pressure
  was off by at most 0.22 %; with sealed ends the share through a quarter of the top was off
  by at most 0.35 points and that through one half of it by at most 0.11 (V-GT-14a to d);
- with open ends the split of the outflow errs by more than between sealed ones: at
  $\mathcal R=10^4$, where the top drains a layer about one cell thick, the share through one half
  of the top was off by up to 0.38 points and that through an end by up to 0.33 (V-GT-14c, d);
- at $\mathcal R=0.1$, on rows tilted by 1.7°, where $\eta_{\text{dr}}$ is 0.298, the peak pressure
  was off by 1.6 % (V-GT-14e);
- at $\mathcal R=10$, on rows tilted by 41°, inside both limits, by 5.2 % against the case's
  reference, twice the mesh, where the table's 5.0 % is against four times (printed with
  V-GT-14e).

For a material that passes gas alike in every direction the peak pressure was off by 2.9 % on
rows tilted by up to 10.7° and by 4.7 % at 17.4°, where $\eta_{\text{dr}}$ is just past its
limit.

On rows that zigzag from each column to the next, with the grain along them at $\mathcal R=10$,
$10^2$ and $10^4$, the peak pressure was off by 0.40, 0.71 and 0.95 % at a slope of 0.1 and by
1.6, 2.7 and 3.7 % at 0.2, while $\eta_{\text{dr}}$ was at most 0.020; at a slope of 0.144 and
$\mathcal R=10^2$ it was off by 1.4 %, with $\eta_{\text{dr}}=0.0014$ (V-GT-14f). The column closure's
own meshes can reach the limit where a body shrinks strongly or unevenly. Five slabs of wood,
2 cm wide and 1 cm thick on 40 × 20 cells, that shrink by 15 to 40 % and are heated evenly
between convective sides or over half of their top, solved without gas transport, passed an
alternation of 0.2 after 18 to 210 s. For steady flows on their meshes, at the same three
ratios, the peak pressure was off by 1.7 to 4.6 % at alternations of 0.20 to 0.36, by 20 and
23 % at 0.62 and 0.75, where $\eta_{\text{dr}}$ was at most 0.21, and by 68 % at 1.8. The
second stop is there for what the first does not show, and it can end a solve whose flux is
still within 5 %. The Douglas fir section of User Guide §5.11.6, moving over 600 s with its
grain along its width, stays below it: its rows alternate by at most 0.040 on 20 × 10 and on
40 × 20 cells, 0.030 on 100 × 50 and 0.014 on 200 × 100.

A zigzag whose period is longer than two columns can pass both stops, and the flux errs on it
too. On rows that rise over two columns and fall over the next two, whose alternation is
zero, the peak pressure was off by 5.5 % at a slope of 0.6 and by 10.7 % at 1.0 at $\mathcal R=10$,
and by 9.2 and 17 % at $\mathcal R=10^2$, with $\eta_{\text{dr}}$ at most 0.10. The largest tilt of
the rows shows them.

Neither measure says anything of what a coarse mesh gets wrong with its rows level. For a
steady flow through a section of 5 cm × 12 mm on 20 × 10 cells, open at its top and its ends,
with $\mathcal R=10^2$ and the gas made in the top two rows, the peak pressure was off by 8.7 % with
the rows level and by 9.0 % on a mesh whose rows the column closure had tilted by 20°. The
frame of a face is convected along the mesh's own edge (§7.1.3): on a curved grain it carries
an error of the mesh's own, which falls under refinement and is multiplied by $\mathcal R$.

On a fixed mesh of more dimensions whose every face that carries heat or gas is
K-orthogonal whatever the state, conduction's flux is two-point as well, and no cell
gradient is formed (§13.7.1).

### 13.6.2 Face temperatures

Four face temperatures appear, each where it is consistent:

| Where | Face temperature |
|---|---|
| enthalpy carried by the gas fluxes, interior face | $T_f=(d_nT_o+d_oT_n)/(d_o+d_n)$, the linear interpolation to the face at the cell temperatures (exact for a linear profile), with the conduction $D_f$ of §7.4.2 where the gas flux outweighs conduction |
| inside the lumped wall flux | $\bar T_f=\tfrac12(\tilde T_o+\tilde T_n)$, the mean of the trial temperatures (§13.7.2) |
| boundary face | the surface temperature $T_s$ of the condition: closed form or surface Newton (§13.7.5) |
| relative fluxes | $\tilde T_f$, the upwind van Albada reconstruction on the stencil of the mass fluxes it carries (§11.6.2) |

### 13.6.3 Upwind face values

Two fluxes are advective. The Darcy flux carries the upwind cell's composition at
the half cell's mean pressure, first-order in a composition gradient and second-order
in the pressure (§13.7.3). The relative fluxes of a corrected
moving mesh carry a second-order upwind reconstruction with a smooth van Albada
slope and a positivity-preserving bound on every inventory (§11.6.2–§11.6.3); a
smooth slope is used because a limiter with a kink would put the kink into the
Jacobian and into finite-difference sensitivities. Both read the upwind side from
the value of the velocity alone, so at zero velocity every derivative pass takes
the derivative of the $v\ge0$ side, whatever its dual seeds
(`test/kernels/test_gas_transport.jl`, "at zero Darcy velocity every seed takes the
v ≥ 0 side").

### 13.6.4 Least-squares cell gradients (more than one dimension)

On a mesh of quadrilaterals or hexahedra off the two-point path of §13.7.1, the
conduction kernel computes for every
live cell the least-squares temperature gradient over its live face neighbours $k$,
each taken at its transmission image $\mathbf d_k$ through the shared face (§7.1.3),
both cells' tensors in the frame of that face, and weighted by its inverse squared
length,

$$
\bigl(\mathsf N_i+\lambda_i I\bigr)\nabla T_i=\sum_k w_k\,(T_k-T_i)\,\mathbf d_k,
\qquad \mathsf N_i=\sum_k w_k\,\mathbf d_k\mathbf d_k^{\mathsf T},\quad w_k=|\mathbf d_k|^{-2}.
$$

The image is the vector between the cell centres where the two cells' tensors at the
face are equal, so the gradients of a material of uniform conductivities are the plain
least-squares ones, whatever its frame does from face to face; across a material
interface it moves the neighbour to where the field, continuous in temperature and
normal flux, is affine as seen from cell $i$. A neighbour that conducts at most
$10^{-12}$ of the cell's normal conductivity (`INSULATING_NEIGHBOUR`) contributes the
limit of its image instead, the unit-weight row
$(\mathbf K_{i,f}\hat{\mathbf n}/|\mathbf K_{i,f}\hat{\mathbf n}|)\cdot\nabla T_i=0$
with a zero right-hand side. A boundary face of a symmetry tag, or on the axis of a
meridian section, contributes its mirror neighbour's datum (§7.1.3): the image
$\mathbf d=2d\,\hat{\mathbf n}$, so $w\,\mathbf d\mathbf d^{\mathsf T}=\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T}$,
with a zero right-hand side; every other boundary face contributes nothing. The fit is
taken in the plane of the mesh, with plain displacements between centres, on a meridian
section as on a planar mesh: no weight carries the radius.

The Tikhonov term has the strength

$$
\lambda_i=\epsilon_\mathrm{LS}\,\mathrm{tr}(\mathsf N_i)\,\sigma(x_i),
\qquad x_i=\frac{\det\mathsf N_i}{(\mathrm{tr}\,\mathsf N_i/D)^D},
$$

with $\epsilon_\mathrm{LS}=10^{-8}$ (`GRADIENT_REGULARIZATION`) and $\sigma$ the
cubic smooth step from 1 at $x\le10^{-6}$ (`GRADIENT_SPAN`) to 0 at
$x\ge10^{-4}$ (`GRADIENT_SUPPORT`), evaluated on $\mathsf N_i$ with its
derivatives, so the gradient is continuous in the conductivities and the Jacobian
carries the switch. The normalized determinant $x_i$ is 1 for neighbours spread
evenly over every direction and 0 where they miss one: a column one cell wide, a
cell beside dead ones, or neighbours' tensors at the faces that turn the images
collinear. A column one cell wide beside a symmetry face, or on the axis, has the mirror
datum along the face's normal and spans both directions. An interior unit square
conducting 1 along every axis, its two neighbours along the first axis with the tensor
$[1\ c;\ c\ 1+c^2]$ at their shared faces and its two along the second with
$[1+c^2\ c;\ c\ 1]$ (the conductivities $\lambda_\pm=1+c^2/2\pm c\sqrt{1+c^2/4}$ along
axes turned to those tensors' principal directions), has collinear images at $c=2$, where
an exact transmission field determines no gradient component along the common normal of
the images; there the fit is the regularized one and its unresolved component zero.
Between neighbours of equal conductivities along the axes the images are the plain
displacements, so the anisotropy of a uniform material does not enter $x_i$; it enters
where the conductivities change from cell to cell, and strongly anisotropic layers can
reach the switch. `gradient_support(kernel, ds, topology)` returns the number of live
cells whose fit over their neighbours has $x_i<10^{-4}$, a regularized fit rather than an
exact one, and the smallest $x_i$ (no cell and `NaN` on the two-point path, which fits
none); `setup` reports them at the initial state, and the
solution saves both at every saved time (`regularized_gradients`, `gradient_support`).

**A cell beside a held face, under the frames.** Under the material's frames (§7.1.3) a
live cell with a face under a prescribed temperature fits its gradient to second order: by
least squares on a field quadratic about its centre, the gradient and the Hessian, five
unknowns in two dimensions and nine in three, in the basis
$(\mathbf d,\ \tfrac12 d_ad_b)$ with $\mathbf d$ in units of the distance from the cell's
centre to that of its first held face. Its data are each live face neighbour at its transmission image as the
fit over the neighbours takes it (an insulating neighbour as its unit-weight row on the gradient), a face
that takes the mirror datum as the mirror image of the centre, and, for every held face of
the cell, the prescribed temperature at the face's centre and at each of its nodes, these
points weighted by $1/|\mathbf d|^2$. The fit is exact for a quadratic field and so second
order at the centre; the fit over the neighbours, its data on one side of such a cell, is
first order there. Where these
data do not determine a quadratic field (a column one cell wide, a box of hexahedra two
cells wide, a neighbour dead) the cell keeps the fit over its neighbours: by the normalized
determinant of the quadratic fit's normal matrix, $\det\mathsf M/(\mathrm{tr}\,\mathsf M/m)^m$
with $m$ its unknowns, at or below $10^{-6}$ the fit over the neighbours, at or above
$10^{-4}$ the quadratic fit, and between them the same cubic smooth step from one to the
other, so the gradient stays continuous in the conductivities. The prescribed temperatures
are data, not state: the quadratic fit reads the same cells as the fit over the neighbours.
The tests assert its second order on straight held sides (the sides of a quarter sector
under rings about a pith outside it, and of a distorted box of hexahedra under a frame off
every coordinate direction); it is not claimed on a curved held side. With one conductivity
per cell every cell, a held one included, keeps the fit over its neighbours.

The gradients feed the cross-diffusion part of the face flux (§13.7.1) and the
tangential correction of the thermal boundary kernel. `test/multid/test_conduction.jl`
asserts, of the material's frames, exact fluxes, gradients and surface temperatures for
linear fields under frames turned in the plane and off every coordinate direction on
sheared and distorted quadrilaterals and sheared and bent hexahedra, and under a quarter
turn, a convected fibre, a swapped pair of axes and twenty seeded rotations in three
dimensions; exact fluxes for a linear field under rings about a pith outside a distorted mesh and a sector, every face
reading the frame at its centre, held faces included; the two-point flux at every interior
face of an annulus under rings about its centre, on uniform and stretched radii; the
series-resistance flux of two cells of $(1,1,1)$ and $(100,1,1)$ along the first axis;
exact fluxes and gradients for piecewise-affine fields across planar interfaces under one
frame, on orthogonal and sheared quadrilaterals and hexahedra; continuity of the
gradient through the regularization's switch and through the insulating limit, with the
Jacobian equal to central differences in both; the boundary conductivity $k_n$ and the
surface balance that reads it, and the surface conductivity of a solve as its mean over
the surface; the steady temperatures under a frame turned in the plane within the held
range to 0.5 % of it; the gradient beside held faces of second order, the fit over the
neighbours where the data do not determine a quadratic field, and the held faces' flux
with the derivative of the prescribed temperature along them beside the exposed faces'
with the cell's gradient; which kernels a material takes (one law on every axis, equal
values under distinct law objects, distinct laws); and second-order convergence of steady
manufactured solutions, at $L^2$ orders of at least 1.9: one under a frame turned by 30°,
the conductivities $(4k,k,k)$, on a distorted mesh (asserted from 16 → 32 cells a side on,
with the maximum norm's on its finest pair; the pair 8 → 16 is reported), seven layered
ones under one frame with a jump of the conductivities along the axes (sheared and
distorted quadrilaterals, sheared hexahedra, and $(1,1,1)$ against $(1,100,1)$ aligned with
an orthogonal grid), at every pair and in the maximum norm on the finest, one even in $r$
on a distorted meridian section with axis cells, isotropic and under $(4000,1000,1000)$
along `grain_along(1; radial = 2)`, in $L^2$ and the maximum norm from 8 to 64 cells a
side, and one on an annulus, isotropic and under rings about its centre with the
conductivities $(1000,10000,1000)$, both norms' orders between 1.9 and 2.1 from 8 to 64
rings. The planar field, its source and its tensor are shared with the verification suite
(`test/verification/exact/planar_mms.jl`), whose V-MMS-06 integrates the same problem to
its steady state through `solve` (§18.2). With the mirror datum the same file asserts
that the datum adds $\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T}$ to the normal matrix of a cell on a
symmetry face and $\mathbf e_r\mathbf e_r^{\mathsf T}$ to an axis cell's; that a half domain
beside its symmetry plane has the full domain's rows to $10^{-12}$, on a distorted planar
mesh with the grain along the plane's normal and under a frame turning in the plane, on a
meridian section under a frame turned about the azimuth and with the grain along the axis, on a 60° sector between
symmetry rays under turned rings against the full annulus, and isotropic under the
potential closure, while the same half domain with its plane merely adiabatic does not;
that axis cells refuse a frame whose radial direction is not principal at the axis faces;
and exact fluxes for linear fields on a waved meridian section with axis cells. Where a
deck of these is K-orthogonal (the series-resistance pair, the layered member on an
orthogonal grid, the annulus under rings about its centre, a regular meridian section
with the grain along $r$) the file asserts the two-point form of §13.7.1, and it asserts
the fits, the mirror datum and the held-face fit on decks off that path, among them
aligned decks sheared by 0.5° or with their rings turned; a box with a symmetry
tag conducts two-point at reach 1 where it is
aligned, with one conductivity per cell and under the material's frames, and keeps its
fits, its mirror table and reach 2 sheared by 0.5°.

---

## 13.7 Conductive, Gas-Diffusive, and gas Face Fluxes

This section states the discrete face fluxes. The physical derivations are in §7
(conduction, the gas enthalpy flux), §9 (gas transport and pressure) and §12
(boundary conditions).

### 13.7.1 Conductive heat flux

`ConductionKernel` visits the interior faces between two live cells:

$$
q_f=-k_f\,\frac{T_n-T_o}{d_o+d_n},\qquad
k_f=\frac{(d_o+d_n)\,k_ok_n}{d_ok_n+d_nk_o+\eta\,(d_o+d_n)},\quad\eta=10^{-20}\ \text{W m}^{-1}\text{K}^{-1}.
$$

$k_f$ (`guarded_harmonic_mean`, guard `FACE_MEAN_GUARD`) is the distance-weighted
**resistance-in-series** mean $(d_o+d_n)/(d_o/k_o+d_n/k_n)$ in product form: equal
to it to a relative $\eta/k_f$, it goes to zero continuously, with a finite
derivative, as either cell's conductivity vanishes. On a uniform mesh it is the
harmonic mean $2k_ok_n/(k_o+k_n)$. The cell conductivities $k_i$ are the effective
conductivities at the positive-part concentrations and the trial temperature (the
mixing rule of §5), unfloored (`k_physical`), so a cell with no conducting mass
conducts nothing; the temperatures in the difference are the cell temperatures themselves. With
constant $k$ on a uniform mesh this is the textbook central difference; with a
conductivity jump on a face the steady profile is nodally exact (V-HC-04); with
$k(T)$ it carries a genuine second-order discretization error (V-HC-05). On a face of
an interface with a finite contact conductance $h_c$ (§12.8.4) the contact resistance
$R_c=1/h_c$ joins the series,
$k_f=(d_o+d_n)k_ok_n/(d_ok_n+d_nk_o+\eta(d_o+d_n)+R_ck_ok_n)$, so that
$q_f=-(T_n-T_o)/(d_o/k_o+d_n/k_n+R_c)$ up to the guard (`face_conductivity`, §7.1.2);
the kernel holds each face's $R_c$, zero off such interfaces, and is built without the
table when no interface has a finite conductance. The contact is supported on a line
only.

On a mesh of more than one dimension the flux is the transmission flux (7.2a) of
the two cells' tensors at the face, $\mathbf K_{i,f}=k_i\mathbf I$ with one conductivity
per cell and $\sum_a k_{i,a}\mathbf p_a\mathbf p_a^{\mathsf T}$ under the material's
frames, both formed with the frame of the face (§7.1.3), from the unfloored
conductivities:

$$
q_f=-a_f\,\frac{T_n-T_o}{d_o+d_n}-\Bigl(\mathbf b_f-a_f\,\frac{\mathbf P\mathbf d}{d_o+d_n}\Bigr)\cdot\frac{d_n\nabla T_o+d_o\nabla T_n}{d_o+d_n},
$$

$a_f$ the guarded series mean of the normal conductivities
$a_i=\mathbf n\cdot\mathbf K_{i,f}\mathbf n$, $\mathbf b_f$ the mean of the tangential
couplings $\mathbf b_i=\mathbf P\mathbf K_{i,f}\mathbf n$ over the same denominator,
$\mathbf P=\mathbf I-\mathbf n\mathbf n^{\mathsf T}$, and $\nabla T_o$, $\nabla T_n$
the cells' least-squares gradients over their neighbours' transmission images, under the
frames those of cells beside a held face fitted to second order (§13.6.4). Wherever no
cell's fit is regularized (§13.6.4) it is exact for piecewise-affine fields across
grid-fitted planar interfaces under one conductivity per cell or one uniform frame, and
for the linear fields of a material of uniform conductivities under any frame field. On a
line $\mathbf d$ is along the normal, the cross part
vanishes identically and is not evaluated.

**The two-point path.** On a fixed mesh of more than one dimension whose every face that
carries heat or gas is K-orthogonal at every state (§13.2.2) the cross part vanishes too,
and `setup` gives the
conduction its two-point form (`Kernels.TwoPoint`, `with_two_point`):
$q_f=-a_f\,(T_n-T_o)/(d_o+d_n)$ with $a_f$ the guarded series mean of the normal
conductivities $a_i$; no cell fits a gradient, the kernel holds no mirror table and no
table of held faces, and the thermal boundary conducts $k_n(T_s-T_i)/d$ with no cross
part (§12.2.1). The test (`_aligned`) reads the frames, not a state: for each group $g$ of
material axes that share their conductivity law and, where gas moves, for each group
that shares its gas transport laws,
$\mathbf B_g\hat{\mathbf n}=\sum_{a\in g}\mathbf p_a(\mathbf p_a\cdot\hat{\mathbf n})$ is zero
or lies along the face's line (the two cell
centres; the cell centre and the face centre of a boundary face) to $10^{-10}$ in the sine
of the angle (`ALIGNED_TOLERANCE`), at every face of nonzero area but those of the tags
under an adiabatic and impermeable condition, a symmetry tag among them, which carry
neither heat nor gas. Then $\mathbf K\hat{\mathbf n}=\sum_g k_g\mathbf B_g\hat{\mathbf n}$
lies along that line whatever the conductivities along the axes, which are non-negative;
without an orientation, or for a property whose axes form one group,
$\mathbf B\hat{\mathbf n}=\hat{\mathbf n}$, and the test is that the mesh is orthogonal.
Every fixed problem whose mesh passes takes the path, with gas or without it: a box with
the grain along either axis, a meridian section of rectangles with the grain axial or
radial, an annulus of equal angular spans under rings about its centre. A sheared,
distorted or unequally spanned mesh, or one tilted within the gas's 1° tolerance
(§13.6.1), keeps the cross part. On the two-point path a cell's rows reach its face
neighbours alone (§15.10), and the temperature reported at an adiabatic or symmetry face
is its cell's (§12.3.1).

### 13.7.2 Gas wall and molecular flux

The pore state $p_j=\xi_jRT/(M_j\phi)$ supplies the transported potential.
A lumped half path gives $n_j^D=\Lambda(p_{j,L}-p_{j,R})/(RT_{path}d)$, $d$ the half
cell's centre-to-face distance along the normal.
Each side of a face enters the law with its own coefficients along the face normal. With
one set per cell (no frames) they are the derived state's. Under the material's frames
(§7.1.3), where the conductivity or a gas transport law differs between the material's
axes, a coefficient of cell $i$ at face $f$ is
$\hat{\mathbf n}\cdot\mathbf C_{i,f}\hat{\mathbf n}=\sum_a c_{i,a}(\mathbf p_a\cdot\hat{\mathbf n})^2$:
the wall coefficients, the molecular resistance and the Darcy mobility $\kappa/\mu$ (the
viscosity smoothly floored), each
$c_{i,a}$ from the material along axis $a$ at the cell's state, and both cells read the
axes $\mathbf p_a$ of the face's frame. The upwinding switch of the carried enthalpy
(§7.4.2) reads the conductivity along the normal the same way, smoothly floored after the
sum. The flux is two-point (§13.6.1).
Dusty-gas paths solve the coupled friction matrix using a consistent mean
face pressure and collective donor composition (§9.2.2 and §9.7). The conditioned
rank-one evaluator is linear in gas-species count and has explicit vacuum
and pure-gas limits.

---

### 13.7.3 Total-flux interface matching

Each half path adds the Darcy flux $v_D\bar P\,x_{j,up}/(RT_{up})$, with
$v_D=(\kappa/\mu)(P_L-P_R)/d$ from the half's mobility along the normal (§13.7.2), the
donor's composition at the half's mean pressure $\bar P=(P_{up}+\max(P_{down},0))/2$ (§9.7.2):
for one gas at one temperature the exact isothermal flux
$\kappa(P_{up}^2-P_{down}^2)/(2\mu RTd)$. The interface partial
pressures satisfy equality of total species flux through the two halves.
This preserves a wall-only half connected to a Darcy-only half. The lumped
and pure-gas systems have a positive analytic quadratic solution; general
dusty-gas systems use a qualified local root and its first implicit derivative.
Pressure increments retain resolved gradients near equilibrium without
subtracting reconstructed absolute pressures. Chapter 9 gives degeneracies,
donor assumptions and root acceptance criteria.

A face closed to gas carries no gas flux and no gas enthalpy: a face of a sealed
interface (`Contact(…; gas = :sealed)`, §12.8.4) and a face beside a cell that holds
no gas. The gas-transport kernel skips them (its `sealed` table, built only when some
face is closed), and `face_peclet` reports zero there. Conduction still crosses them.

---

### 13.7.4 Carried enthalpy

The single transmitted molar vector becomes $F_{j,f}=M_j n_{j,f}$ and carries
$\sum_jF_{j,f}h_j(T_f)$, where
$T_f=(d_RT_L+d_LT_R)/(d_L+d_R)$. Both species and energy rows scatter this
shared face value conservatively. Temperature and enthalpy formulations
use the same fluxes.

---

### 13.7.5 Boundary faces

`ThermalBoundaryKernel` assembles the complete boundary exchange. Named
prescribed fluxes, reservoir transport, external films and hydraulic
resistances provide the species closure. Outward species carry surface
enthalpy; inward species carry their specified incoming enthalpy.
For an LTE wall film, $q_r=q_s+H_r-H_s$ converts the wall heat to the
reservoir control surface and $E_{out}=H_r-q_r$. For adiabatic or prescribed
heat, donor enthalpy and imposed heat enter directly (§9.5).

The mass and thermal residuals are coupled only when their constitutive
closures require it. The solve reports its residual and iterations, and
implicit differentiation includes all local couplings. The boundary state
is a diagnostic, not a hidden solution-history input. A boundary face whose cell
holds no gas exchanges none: it takes its thermal condition alone, whatever its
mass condition (§12.4). A condition with face parameters is bound at each face
before it is evaluated (§12.7.5). On a mesh of more dimensions every tag's faces exchange
in this way (§12.4): each face's half path runs from its cell centre over the
centre-to-face distance along the normal with the cell's coefficients along the normal
(§13.7.2), and the face conducts with its normal conductivity, the cross part folded into
the cell temperature, as the thermal condition alone does (§12.2.1).

---

### 13.7.6 Solid and liquid components carry no transport flux

Condensed components are not transported by diffusion or Darcy flow: the
gas-transport kernel writes fluxes for the gas components only. On a mesh that rides
the skeleton, a condensed component's row is its reaction source, its mass stays in
its cell, and the mesh motion is what carries it (§11.1.2). The gas-transport fluxes
are relative to the skeleton; on a moving mesh the gas is mesh-bound, and these
fluxes are the whole of its transport (§11.2.3). Under a correction the relative
fluxes carry every component, condensed and gas, across the moving faces (§13.8).

---

## 13.8 Fluxes Relative to a Moving Mesh (Recap)

On a moving mesh the node velocities are $w=v_s+c$, the solid velocity from the
balance rows (or a closure's multipliers) plus a correction (§11.3, §11.7). Where
$c\ne0$, `RelativeFluxKernel`
carries every inventory across the faces at the relative velocity
$v_{\mathrm{rel},f}=-c_f\,n_f$:

$$
F_{j,f}\mathrel{+}=v_{\mathrm{rel},f}\,\xi_{j,f},\qquad
F_f\mathrel{+}=\sum_jF_{j,f}\,h_j(\tilde T_f),
$$

and the conversion-history pair at the solid mass flux times its per-solid-mass
values. The face states are second-order upwind reconstructions with the smooth van
Albada slope, an inventory's face state is bounded by the upwind cell's inventory,
a boundary face takes the one-sided extrapolation of its cell, and a face with an
exactly zero relative velocity is skipped (§11.6). The energy is never reconstructed
separately, so an isothermal composition profile advected across the mesh stays
isothermal. A prescribed mesh velocity (`PrescribedCorrection`, §11.7.7) moves the mesh over a
solid at rest, and the same kernel carries every inventory at the mesh-relative
velocity. Under `NoCorrection` the kernel is absent.

No dilation term is assembled: the masses are the states, so a cell's concentrations
follow from its masses and its volume (§11.3.4), and the volume is recomputed from
the node positions at every evaluation, so the discrete GCL holds identically
(§11.5).

---

## 13.9 Mesh Generation

### 13.9.1 Line meshes

`line_mesh(x; coordinates = Planar(), cross_section, bottom = :bottom, top = :top,
fixed = false, lagrangian = Int[], material_axis = nothing)` (`src/Meshes/generators.jl`)
builds a line with
nodes at the strictly increasing, finite positions `x` (non-negative radii in
cylindrical and spherical coordinates), cell $i$ between nodes $i$ and $i+1$, face
$f$ at node $f$, and the topology of §13.1: face 1 is tagged `bottom` and face
$n+1$ `top`, two different symbols other than `:interior`, and every other face
`:interior`. It pins node 1 (every node with `fixed = true`) and records the
Lagrangian nodes. `material_axis` (1, 2 or 3, or
`nothing`, the default) declares the material axis the line runs along: a component
law given per axis takes its entry along it (§4.4.11), and a line that declares none
takes no per-axis law; `uniform_mesh` and `stretched_mesh` pass it through, and
`cell_mesh` and `box_mesh` declare none: on a mesh of two or three dimensions the
material's axes are the problem's `orientation` (§7.1.3). The cross section must be finite
and positive and defaults to 1, 1 and $4\pi$ in planar, cylindrical and spherical
coordinates. The three user constructors below build on it; each returns a
`Mesh{1}`.

### 13.9.2 Uniform mesh

`uniform_mesh(L, n; coordinates = Planar(), cross_section)` divides $[0,L]$
into $n\ge1$ equal cells:

$$
\Delta z=\frac Ln,\qquad z_k=(k-1)\,\Delta z\quad(k=1,\dots,n+1),
$$

with the volumes of §13.2.1 ($V_i=A\,\Delta z$ in planar coordinates). In
cylindrical and spherical coordinates the positions are radii, so the line runs from
the axis or the centre to the surface at radius $L$.

### 13.9.3 Geometric-stretch mesh

`stretched_mesh(L, n, s; stretch_from = :top, coordinates, cross_section)`
concentrates cells near one boundary to resolve the steep thermal and reaction fronts
there. Neighbouring cells differ by the ratio $s\ge1$, and the cell widths form a
geometric series summing to $L$:

$$
L=\Delta z_0\,\frac{s^n-1}{s-1}\quad\Longrightarrow\quad\Delta z_0=L\,\frac{s-1}{s^n-1}.
$$

The series is built from the finest cell at $z=0$, $z_k=z_{k-1}+\Delta z_0\,s^{k-2}$
($k=2,\dots,n+1$), and scaled by $L/z_{n+1}$ to end at $L$. `stretch_from` names the
end that receives the finest cell: with the default `:top`, the end at $z=L$, the
positions are reflected, $\tilde z_k=L-z_{n+2-k}$, so the finest cell lies at the
exposed surface; `:bottom`, the end at $z=0$, keeps the finest cell at the back, whatever
the `top` and `bottom` keywords tag the two ends. The end positions are then set to $0$
and $L$ exactly. For $|s-1|<10^{-10}$ the mesh is the uniform range. The constructor
refuses $s<1$ and any `stretch_from` other than `:top` and `:bottom`: the
orientation is chosen by `stretch_from` alone, never by a ratio below one.

### 13.9.4 Mesh from a node list

`line_mesh(z; coordinates, cross_section)` builds a line on strictly
increasing positions that start at zero. It puts a node on every layer interface so
that no cell straddles a composition change (§13.1.3), and builds graded layered
meshes such as the one of V-BO-06 (§18).

### 13.9.5 Example

```julia
using Pyrolysis
using Pyrolysis.Internal: geometry!, center_to_face_distance, boundary_faces

mesh = stretched_mesh(0.01, 5, 1.2)      # 1 cm, 5 cells, finest at z = L
topo = mesh.topology
x = [p[1] for p in mesh.positions]
println(diff(x))                                 # cell widths [m]
println(topo.faces[1], "\n", topo.faces[2], "\n", topo.faces[6])
println(boundary_faces(topo, :top), " ", topo.pinned)

g = MeshGeometry{Float64}(topo)
geometry!(g, x, topo.cross_section, topo)
println([n[1] for n in g.face_normal])           # face normals
println(center_to_face_distance(g, topo, 2, 1), " ",
        center_to_face_distance(g, topo, 2, 2))  # d_o, d_n of face 2
```

prints (the type prefix `Pyrolysis.Meshes.` shortened)

```
[0.00278649752741346, 0.002322081272844549, 0.0019350677273704585, 0.0016125564394753808, 0.0013437970328961518]
Face{1, 1}((1,), (1, 0), :bottom)
Face{1, 1}((2,), (1, 2), :interior)
Face{1, 1}((6,), (5, 0), :top)
[6] [1]
[-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
0.00139324876370673 0.0011610406364222746
```

The widths fall by the factor 1.2 toward the surface, the finest equals
$L(s-1)/(s^n-1)=1.3438$ mm, the bottom face's normal points out through the back,
and the two distances of face 2 are the half-widths of cells 1 and 2.

### 13.9.6 Quadrilaterals and hexahedra

`box_mesh(xs, ys[, zs]; transform = identity, coordinates = Planar(), cross_section,
pinned = nothing, fixed = false, lagrangian = Int[], columns = nothing)` builds a structured mesh of
quadrilaterals or hexahedra on the tensor product of the strictly increasing node
coordinates, each node then moved by `transform`, nodes and cells numbered with the
first axis fastest; its sides are tagged `:left` and `:right` along the first axis,
`:front` and `:back` along the second (3D), and `:bottom` and `:top` along the last.
`cell_mesh(positions, cells; tag, coordinates = Planar(), cross_section, pinned =
nothing, fixed = false, lagrangian = Int[], columns = nothing)` builds one from node positions and
per-cell node lists (each cell's $2^D$ nodes in the tensor order of the reference cell,
the first axis fastest), matching faces by their node sets and tagging each boundary
face `tag(i, k, s)` for side $s$ of axis $k$ of cell $i$. `pinned` lists the tags whose
faces' nodes are pinned. `nothing` pins in `box_mesh` the side the box's columns start
from: `:bottom` for columns along the last axis and for a box without columns, `:left` for
columns along the first, `:front` for those along the second of three, and no node where that
side is the axis of revolution. In `cell_mesh` it pins the faces tagged `:bottom` where the
mesh has that tag and no node otherwise, whatever the columns. Whether a moving mesh without
a pinned node is
determined is its closure's to decide (§11.3.5); `fixed = true` pins every node. Every
cell must be valid, the Jacobian determinant of its multilinear map positive at each
corner (§11.8): the constructors refuse a cell that is not, naming the corner node.

`columns` declares the lines of nodes along which the solid moves under the column closure
(§11.3.5), and the topology keeps the declaration: `nothing` on a mesh that has none; the
coordinate axis $k$ all of them run along; or one direction per node, a nonzero vector that
`cell_mesh` divides by its length to give the unit direction $\hat{\mathbf d}_n$ of the
column of node $n$. The lines must be straight columns. Each cell has one axis of its
reference cell whose two sides the columns cross, and its other sides lie between two
columns and run along them, at each of their nodes:
$$
\lvert\mathbf s_{q,f}\cdot\hat{\mathbf d}_{q}\rvert\le10^{-10}\,\lvert\mathbf s_{q,f}\rvert
$$
for every node $q$ of such a side $f$, its sweep vector $\mathbf s_{q,f}$ taken in the
planar metric of unit measure whatever the coordinate system. A motion of the nodes along
their columns then sweeps no volume through those sides, so no volume passes from one column
of cells to the next. `cell_mesh` refuses a mesh with a cell that has no such axis or more
than one, naming the first ("the mesh's lines of nodes are not straight columns: at cell …
a motion along the columns declared would sweep a side that lies between two of them"), and,
each by a message of its own, an axis outside $1,\dots,D$, a list that does not hold one
direction per node and a direction that is zero or not finite. Columns that close on
themselves, circles for one, are not straight.

`box_mesh` declares its lines of nodes along its last axis, or along its axis $k$ with
`columns = k`. Without a `transform` the declaration is that axis. With one, a node's
direction is the chord between its two neighbours on its line, or between the node and its
one neighbour at an end of the line, and the declaration is the coordinate axis every chord
runs along where there is one. A `transform` that bends the lines leaves the box without
columns; a `columns = k` that asks for them there is refused ("the mesh's lines of nodes
along axis … are not straight columns").

`node_lines(topology, positions)` of `Pyrolysis.Meshes` lists what a declaration makes of a
mesh: the lines of nodes (`lines`, a vector of node ids each), the boundary tags at the two
ends of each (`tags`) and the columns of cells between them (`cells`). Every node lies on one
line and every cell in one column. The set-up reads the lines to check that the column
closure holds each at one end (§11.3.5), the thickness stop reads their lengths (§11.8), and
the solution reports them (§12.9.1).

`coordinates` and `cross_section` give the metric (§13.2.1). `Planar()`, the default,
makes a planar mesh, whose measure is its depth [m] on quadrilaterals, 1 by default, and
1 on hexahedra, which refuse any other. `Cylindrical()` on quadrilaterals makes a
meridian section (§13.2.6): the first coordinate is the radius, every node lies at
$r\ge0$ (a node at negative radius is refused, the message naming it and its radius),
and the measure is the wedge angle in $(0,2\pi]$, $2\pi$ by default. `cell_mesh` then
tags `:axis` every boundary face whose nodes all lie at $r=0$, without calling `tag`
for it, and refuses a `tag` that returns `:axis` for any other face; `box_mesh(r, z;
coordinates = Cylindrical())` is a solid cylinder where `r[1] = 0`, its side on the axis
tagged `:axis` in place of `:left`, and a hollow one where `r[1] > 0`. Its columns run
along $z$ by default, from `:bottom`, an end of the cylinder, whose nodes are pinned; with
`columns = 1` they run along $r$, from the inner surface `:left` of a hollow cylinder, which
is pinned, or from the axis of a solid one, where no node is: the closure holds the radial
position of the nodes on the axis (§11.3.5).
Spherical coordinates are a line's, and a mesh of hexahedra in cylindrical coordinates
is refused: a meridian section is a mesh of quadrilaterals. These meshes carry what
§13.2.5 and §13.2.6 list.

### 13.9.7 Polar meshes

`annulus_mesh(r, n_θ; cross_section, pinned = nothing, fixed = false, lagrangian =
Int[])` builds a full annulus of quadrilaterals in planar coordinates: nodes at
$(r_k\cos\theta_j,\ r_k\sin\theta_j)$ on the strictly increasing radii `r` [m] and the
$n_\theta\ge3$ angles $\theta_j=2\pi(j-1)/n_\theta$, joined by straight edges. Nodes and
cells are numbered with the radial index fastest, and a cell's reference axes are radial
and counter-clockwise, so its corner Jacobians are positive. The last ring of cells
closes on the first ring's nodes, so the mesh has no boundary along $\theta$: its
boundary faces are the inner circle's, tagged `:inner`, and the outer circle's,
`:outer`. `sector_mesh(r, θ; cross_section, pinned = nothing, fixed = false, lagrangian
= Int[])` builds a sector on the strictly increasing node angles `θ` [rad], its boundary
faces tagged `:inner` and `:outer` on the circles, `:start` on the ray at `θ[1]` and
`:stop` on the ray at `θ[end]`; it spans less than a full turn (a full ring is an
annulus), and a cell spanning $\pi$ or more is refused as not valid. Both refuse an
inner radius that is not positive, and fewer than two radii; the measure is the depth
[m], 1 by default; no node is pinned unless `pinned` names a tag, the polar meshes having
no `:bottom`. They are planar meshes, with no `coordinates` keyword: every metric is that
of §13.2.5.

**The columns.** `sector_mesh` declares its rays, one direction per node (§13.9.6), where no
cell spans a half turn. A moving sector takes the column closure by default, which needs one
node at rest on every ray, so a sector that moves names a circle in `pinned`; `setup`
refuses one that does not, naming a ray ("the line of nodes from node … (:inner) to node …
(:outer) has no node at rest: under the column closure one end of every line is held, by a
pinned tag, a symmetry plane or the axis").

`annulus_mesh` declares no columns. Around a closed ring of $n_\theta$ cells each level of
cells has $n_\theta$ balances for the $n_\theta$ node velocities along the rays. Velocities
of one size on a circle whose sign changes from each ray to the next change the volume of no
cell, and they close on themselves where $n_\theta$ is even: the balances are then
dependent and do not determine the motion. With its rays declared node by node in
`cell_mesh` and its inner circle pinned, a ring of 24 or of 8 cells around is refused by the
rank check of `setup` ("the closure's rows do not determine the mesh's motion"), and one of
23 or of 7 is accepted (`test/multid/test_column_closure.jl`). A full ring therefore takes
the potential closure by default, under which a moving mesh carries neither gas transport nor
an orientation (§11.3.5). Under the column closure a ring is run as a sector between two of
its planes of symmetry, `:start` and `:stop` named in the condition set's `symmetry` and a
circle pinned.

**The chords.** A cell's sides along $\theta$ are straight chords, so its centre is the
planar centroid of its trapezoid and a face centre on a circle is its chord's midpoint,
inside the circle, where an `AtFace` parameter is evaluated (§12.7.5). The mesh's area is
$(n_\theta/2)\sin(2\pi/n_\theta)\,(r_{\text{out}}^2-r_{\text{in}}^2)$, short of the
annulus's by a relative $O(n_\theta^{-2})$, which the tests assert against this closed
form (`test/multid/test_meshes.jl`; V-HC-09a holds it to $10^{-12}$). A polar cell's
centre, the planar centroid, lies at the volume centroid in $r$ times $\cos(\pi/n_\theta)$,
where the cylindrical line takes its cell's midpoint, so an annulus is not the line's
scheme at any $n_\theta$; both are second order for one problem, and under joint
refinement of the rings and the cells around them their difference falls at order 2
(V-HC-09f, §18.2.1).

**Rings about the centre.** The cross-section of a log, its grain along the log's axis and
its rings about the mesh's centre (`rings_about((0, 0))`, §7.1.3), has at every face of a
polar mesh a material axis along the face's normal: a chord's midpoint lies on the ray at
the chord's mid-angle, along which its normal points, and a radial edge lies on a ray, its
normal along the ring. The tangential coupling $\mathbf b_i$ of (7.2a) vanishes at every
face. On a uniform angular grid, as every `annulus_mesh` is, the two centres across a chord
lie on the ray at its mid-angle and the two across a radial edge are mirror images in its
ray, so $\mathbf P\mathbf d=0$ as well: the flux through every interior face is the
two-point flux along the normal with the conductivity along it, the radial one across a
chord and the tangential one across a radial edge, and the mesh is K-orthogonal
(`test/multid/test_conduction.jl` asserts it to $10^{-12}$ of the flux, on uniform and on
stretched radii). A fixed annulus under rings about its centre is K-orthogonal at every
state, for conduction and, where gas moves, for the gas transport's tensors, and takes the
two-point path of §13.7.1. Where two neighbouring cells span unequal angles, as a `sector_mesh` on
unequal angles allows, their centres are not mirror images in the ray between them, and the
flux through that edge keeps the correction $a_f\,\mathbf P\mathbf d/\delta$ for the skew
of the centres. With the pith off the centre, or outside the mesh, the frame turns against
the mesh and the faces carry the tensor's cross part (V-HC-11, §18.2.1).

**The pith hole.** A solid disc is not a mesh of quadrilaterals about its centre: it is
run as an annulus with a small insulated hole, the inner circle taking no condition.
The hole changes the field near the centre. For the disc's field
$50\,(r/r_{\text{out}})^p\cos p\theta$ [K] held on the outer circle, an insulated hole of
radius $r_{\text{in}}$ leaves the difference
$$
T-T_{\text{disc}}=\frac{50\,(r_{\text{in}}/r_{\text{out}})^{2p}}{1+(r_{\text{in}}/r_{\text{out}})^{2p}}
\Bigl[\Bigl(\frac{r_{\text{out}}}{r}\Bigr)^{p}-\Bigl(\frac{r}{r_{\text{out}}}\Bigr)^{p}\Bigr]\cos p\theta ,
$$
about $(r_{\text{in}}/r_{\text{out}})^p$ of the amplitude on the hole's circle; the mode
$p=1$, a uniform gradient across the pith, is the one a hole represents worst.
V-HC-09b to e measure it at $r_{\text{in}}/r_{\text{out}}=0.05$ and $0.2$ for $p=1$ and 2
(§18.2.1).

---

## 13.10 The State and its Mapping

### 13.10.1 The state vector

The state is a sequence of node and cell blocks followed by global scalars, laid out
by `StateLayout` (`src/States/layout.jl`; the full layout and its index formulas are
§15.1):

- **cell block** $i$: the component masses $m_{1,i},\dots,m_{N_C,i}$ [kg], the energy
  state ($T_i$ [K], or the sensible-enthalpy inventory $H_i$ [J] with
  `energy_state = :enthalpy`), and under a variable cross section the
  conversion-history pair $(G_i, m_{\mathrm{dry},i})$; on a mesh of more dimensions also the
  pair under `setup`'s `history = true`, the deformation gradient $\mathbf F_i$ under its
  `deformation = true` and, where a closure moves the mesh, the cell's multiplier $\phi_i$
  (algebraic, §11.3.5);
- **node block** $n$: on a moving mesh the position $z_n$ (differential), and on a line
  and under a prescribed mesh velocity the
  velocity $w_n$ (algebraic); under `RADIATIVE_TRANSFER` the $N_{\text{rad}}$ radiative
  fluxes of the face at node $n$ (algebraic);
- **globals**, under a variable cross section: the area $A$ and its lateral strain
  rate $\theta_A$ (algebraic).

On a line the order is node 1, cell 1, node 2, …, cell $n$, node $n+1$, so every row's
unknowns and its neighbours' lie within a fixed distance and the Jacobian is banded.
No kernel computes an index: every access goes through `mass_index`,
`energy_index`, `position_index`, `velocity_index`, `multiplier_index`,
`radiation_index`, `history_index`, `deformation_index`, `area_index` and
`lateral_rate_index`. `setup` fills the initial
state from the problem: $m_{j,i}=\xi_j(z_i^c)\,V_i(0)$ and the energy state from
$T(z_i^c)$ at the cell centres of the reference mesh, then makes the algebraic
unknowns consistent (§15.4).

### 13.10.2 The state mapping

`derive!(ds, u, layout, setup)` (`src/States/derived.jl`) maps the state vector to
the `DerivedState` every kernel reads; it is the only reader of $\boldsymbol u$. In
order:

1. the live cells, from the layout's mask;
2. on a moving mesh, the node positions and velocities (or, on a mesh of more
   dimensions that a closure moves, the cells' multipliers), under a variable cross
   section $A$ and $\theta_A$, and the
   geometry from the positions (`geometry!`, §13.2) at the mesh's cross-section
   measure, which under a variable cross section the state gives (`lateral_measure`):
   the area $A$ itself on a line; on a planar section its depth $A_0\lambda_A$,
   $\lambda_A=(A/A_0)^{1/2}$, the metrics carrying its derivative in $A$
   (`LateralMeasure`, §11.3.3); on a meridian section the wedge angle, which does not
   change. Then, under an orientation, the material's frame at every face: the frame
   of the reference mesh convected by the gradient of the mesh map there
   (`ConvectedFrames`, §7.1.3), formed once per evaluation, its in-plane rows kept in
   `ds.frame`, from which every kernel that reads a face's frame takes it. A fixed
   mesh keeps the
   reference geometry computed when its buffers are built, and the table of frames
   `setup` made;
3. the carried fields (the history pair; on a moving mesh of more dimensions the
   deformation gradient, §11.3.5) and the radiative face
   fluxes (`ds.q`);
4. per cell, the signed volume $V_i$ and $\tilde V_i=\mathrm{smooth\_floor}(V_i,10^{-8}V_i(0))$,
   the masses, the concentrations $\xi_{j,i}=m_{j,i}/\tilde V_i$ and the positive-part
   concentrations $\xi^+_{j,i}=(m_{j,i})^+/\tilde V_i$ at the cell's scale $\delta_i$;
   the mass of a component the cell does not hold (§12.8.4) is read as exactly zero,
   not from its row, so that no row depends on that column;
5. the temperatures: the stored temperature, or the inversion of the enthalpy
   inventory (§13.10.4);
6. per cell, the trial temperature $\tilde T_i$, the floored heat-capacity sum $C_i$,
   the sensible enthalpies $h_j(T_i)$, the conductivity $k_i$ with and without its floor, the surface
   emissivity $\varepsilon_i$ and absorptivity $a_i$, the pore-gas properties the gas
   transport needs (the wall coefficients, molecular resistance, porosity,
   partial pressures and mobility), and under radiative
   transfer the absorption coefficient $\alpha_i$.

The node corrections $c_n$ are written next, by the closure (`correction!`, §11.7).
Which value of each field a kernel reads is fixed:

| Field | Read by |
|---|---|
| $\xi_{j,i}=m_{j,i}/\tilde V_i$ (signed, as stored) | reactions and relative solid-motion fluxes |
| $\xi^+_{j,i}$ | properties, pore pressure, species transport and reservoir exchange |
| $\tilde T_i$ | reactions, properties, the lumped wall flux, pressure, the surface balance, the strain rate |
| $T_i$ | the conductive difference, the sensible enthalpies, the face temperatures $T_f$ |

### 13.10.3 Trial extensions and physical admissibility

The shared C¹ guards are defined in `src/Materials/guards.jl`:
`smooth_clamp` for trial temperature, `positive_part` for inventories, and
`smooth_floor` for positive divisors. The porosity divisor floor is $10^{-12}$
and becomes the identity above twice that value. Such extensions let
intermediate integrator states be evaluated within their finite envelope;
they do not make a closed pore or an invalid constitutive root admissible.

Condensed caloric scales retain their reference-mass definition. The gas
transport positive-part scale is recomputed from current temperature and
pore volume, sharing the pressure-error budget among gas species. Its total
pressure bias is below 0.26 times that budget (§9.10). Accepted physical states and post-event states are checked
using raw quantities and a mass/thermal/geometry uncertainty margin. Local
transport failures are diagnosed explicitly (Chapter 9).

The geometry of a mesh of more dimensions has trial extensions of its own, built
from the same `smooth_floor`: a face's area vector floored in length, so its normal
and centre stay finite and continuously differentiable as it collapses, a cell's
centre guarded as its volume vanishes, and on a meridian section the face areas
floored in the relative velocity (§13.2.4). They too are the identity on every
admissible state and leave admissibility to the raw positions (§11.8, §15.5.4).

---

### 13.10.4 The energy state and the caloric extension

The sensible enthalpies $h_j(T)=\int_{T_\mathrm{ref}}^Tc_{p,j}\,dT'$ have closed forms
for constant, linear, polynomial and tabulated heat-capacity laws (each law constant
outside the property bracket, so the enthalpy continues linearly there), and a
`TabulatedEnthalpy` for any other law: the integral at 1 K knots on the bracket by
five-point Gauss–Legendre quadrature and the cubic Hermite interpolant between.

In the temperature form the cell temperature is read from the state. In the
enthalpy form it is the root of the cell's **extended caloric relation**
(`CaloricExtension`, `src/States/caloric.jl`)

$$
H_i=\sum_j(m_{j,i})^+\,h_j(T)+C_{\mathrm{reg},i}(\boldsymbol m)\,(T-T_\mathrm{ref}),
$$

where $C_{\mathrm{reg},i}$ [J K⁻¹] is a $C^1$ regularizing capacity that is zero while the guaranteed heat capacity
$\sum_j(m_{j,i})^+c_{p,j,\min}$ is at least twice the cell's capacity floor
$C_{\mathrm{floor},i}=\rho c_{p,\mathrm{floor}}V_i(0)$ and rises to $C_{\mathrm{floor},i}$ as
it vanishes ($c_{p,j,\min}$ is half the sampled minimum of the component's law). The
relation is strictly increasing in $T$ with slope at least $C_{\mathrm{floor},i}$, so it
has exactly one root for every real $H_i$, and it agrees with the physical relation
on every state in which each component is absent or holds at least $\delta_i$ and the
guaranteed capacity is at least $2C_{\mathrm{floor},i}$. `invert_caloric` solves it by a
bracketed Newton iteration started at the cell's temperature from the latest plain
evaluation, replacing a step that leaves the bracket or does not halve the step
before it by bisection. A
dual-number inventory is differentiated through the defining relation: the primal
root is corrected by one Newton step per nesting level, which carries the
implicit-function derivatives exactly. A non-finite inventory has temperature `NaN`,
so the residual of such a trial state is `NaN` and the integrator rejects the step.

### 13.10.5 Reference scales and pressure-aware error control

`CellReference` holds initial volume, condensed mass, geometry, capacity
floors and the pressure-error budget. Condensed-mass and geometry absolute
tolerances retain their reference scales. Gas-row reference tolerances are
$\phi_i(0)V_i(0)M_jp_{tol}/(N_gRT_i(0))$.

Node positions are held to their absolute tolerance alone. The integrator
scales every row's error by $a_k+r\,|u_k|$; for a position the relative share
$r\,|x|$ depends on where the coordinate origin lies, and on a thin cell far
from the origin it exceeds the cell's own thickness by orders of magnitude
(at $x=13$ mm, $r=10^{-6}$, a 2.6 µm cell may change by 1 % of its volume within
one step's error). The internal error norm therefore weights each position's
scaled error by $(a_k+r\,|x_k|)/a_k$, measuring it against
$a_k$ alone: $r\,\varepsilon_m h_{n,k}$ on a line and under a prescribed mesh velocity,
$r\,h_{n,k}$ where the column or the potential closure moves the mesh ($h_{n,k}$ the
smallest initial extent along axis $k$ of the cells around node $n$, §15.5.6, a length
of the section on a meridian section). The domain test's pore-volume margin
uses the same position uncertainty (`_origin_free_rms`, `_pore_margin`).

The internal error norm also reconstructs each unscaled local error at the
proposed state and differentiates $p_j=m_jRT/(M_jW)$, with
$W=V-\sum_{condensed}m_j/\rho_{i,j}(T)$. The volume $V$ is the cell's reference volume on
a fixed mesh, where no node moves, and on a moving mesh of any dimension the volume of
the proposed node positions, through the same geometry the residual computes (§13.2).
Temperature, condensed masses,
positions, cross section and caloric inversion therefore contribute to the
pressure-error estimate. Each species shares the absolute budget, and the
sum of absolute partial-pressure errors is controlled by the total budget.
Neither budget lies below a floor set by the round-off of the pore volume. On a fixed
mesh the floor is zero. On a moving mesh the pore volume is a difference of node
positions, each known to the spacing $\mathrm{eps}(x_{\max})$ of the floating-point
numbers at the largest magnitude $x_{\max}$ among the coordinates of the cell's nodes, so
the volume is unresolved by what the cell's largest face, of area $A_{\max}$, sweeps when
its nodes move by that spacing, and the budget of a cell is at least
$16\,p\,A_{\max}\,\mathrm{eps}(x_{\max})/W$ (`PORE_VOLUME_ROUNDOFF`). On a line
$A_{\max}$ is the larger of the cell's two face areas and $x_{\max}$ the larger of its
two node positions' magnitudes; on a moving mesh of more dimensions the floor acts on every
gas-bearing material, whether its gas moves or stays in its cells (§11.3.5).
It is a floor on the budget,
not a filter of the noise: it relaxes every direction of the error, gas masses
included, and it depends on the cell's distance from the coordinate origin. Below it a
tight budget stalls on a sub-micron cell at a low porosity: the ratio the error norm
reads does not fall with the step and sits in the PI controller's unit-growth band, from
0.17 up, so the step neither grows nor is rejected. Measured on `examples/06` at reltol
$10^{-9}$ and a $10^{-4}$ Pa budget, on cells of 0.33 to 0.42 µm at porosity 0.01: accepted
ratios 0.19 to 0.30, 1.1 to 2.2 times the $P\,\mathrm{eps}(z)/(\phi h)$ of round-off,
50 000 steps at $1.7\times10^{-10}$ s without the floor. With it the largest ratio is
0.137, so 16 clears the stall by a factor 1.3 on that deck; it is an empirical constant,
and it acts only on such cells under such a budget.
This is a local estimate; accumulated global error is qualified against
tighter trajectories. No residual evaluation mutates solver tolerances.

---

### 13.10.6 Example

The mapping of a set-up problem, read through `Pyrolysis.Internal`:

```julia
using Pyrolysis
using Pyrolysis.Internal: residual!, buffers, mass_index, energy_index, position_index,
    velocity_index, state_length, is_differential

solid = SolidComponent(:solid, ρ = 1190.0, φ=.3, c = 1420.0, k = 0.19, λ = 1e-6)
gas = GaseousComponent(:gas, M = 0.1, c = 1500.0, k = 0.02,)
material = Material(
    gas_transport=LumpedTransfer(endpoint=LumpedEndpoint(λ=1e-6,κ=0.,max_skeletal_occupancy=.001)),

    name = :slab,
    components = (solid, gas),
    reactions = (Reaction(:gasification, 1 => 2, A = 8.5e12, E = 188e3, h = 8.7e5),),
)
problem = PyrolysisProblem(
    mesh = uniform_mesh(0.002, 20),
    material = material,
    bc_set = BoundaryConditionSet(
        thermal = (
            top = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),
            bottom = AdiabaticBC(),
        ),
        mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
    ),
    T_initial = z -> 300.0 + 2e5 * z,      # 300 K at the back, 700 K at the surface
    ξ_initial = [z -> 1190.0, z -> 0.0],
    tspan = (0.0, 60.0),
)
cp = setup(problem; use_ale = true)
layout = cp.def.layout
println(state_length(layout), " rows, ", count(!, is_differential(layout)), " algebraic")
println((position_index(layout, 1), velocity_index(layout, 1), mass_index(layout, 1, 1),
         mass_index(layout, 1, 2), energy_index(layout, 1), position_index(layout, 2)))

du = similar(cp.u0)
residual!(du, cp.u0, cp.def, 0.0, cp.ws)
ds, c = buffers(cp.ws, cp.def, Float64)
println((ds.m[1, 20], ds.V[20], ds.ξ[1, 20], ds.T[20], ds.cp_sum[20]))
println((c.F_energy[21], c.T_face[21]))
println((du[energy_index(layout, 20)], du[mass_index(layout, 20, 1)]))
```

prints

```
102 rows, 21 algebraic
(1, 2, 3, 4, 5, 6)
(0.11900000000000005, 0.00010000000000000005, 1190.0, 690.0, 168.98000000000008)
(-38157.35850998746, 700.0414101347891)
(-29.609607022784147, -0.0059319424191924845)
```

The state has $21\times2+20\times3=102$ rows: a position and a velocity per node and
two masses and a temperature per cell, the 21 velocities algebraic; node 1's block
comes first, then cell 1's, then node 2's. The top cell (centre at 1.95 mm, so
690 K) holds $1190\times10^{-4}$ kg in $10^{-4}$ m³ and $C=0.119\times1420$ J K⁻¹. The
surface balance of the `:top` face gives $T_s=700.04$ K, and its outward flux is
$-38.16$ kW m⁻² (into the domain: 50 kW m⁻² less the re-radiation
$0.9\,\sigma(T_s^4-300^4)$). The conduction into the cell and out of it nearly
cancel on this linear profile; the endothermic gasification at 690 K (a rate of
$0.05$ s⁻¹ on 1190 kg m⁻³) cools the cell at about 30 K s⁻¹ and removes its solid
at $59.3$ kg m⁻³ s⁻¹ times its volume.

---

## 13.11 Comparison with reference solvers

Spatial discretization determines how continuum fluxes become exchanges
between cells. The 1D formulations in §1.6.5 share some finite-volume
features, but differ in transported states, face laws and mesh adjustment.
Matching a scheme name is insufficient: compare the actual flux and its
coefficient before interpreting a convergence difference. FDS's stored
component densities are the same mass-per-volume quantities as our derived
$\xi_j$ (§3.8); the table's first row compares how each solver represents
composition numerically.

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Stored cell variables | component masses and thermal state | component masses and temperature | condensed masses and enthalpy; separate gas state | condensed component concentrations, $\rho_{s,j}$, and temperature |
| Transport across faces | harmonic coefficients; upwind Darcy advection | finite-volume heat and gas transfer | harmonic coefficients; selectable gas convection–diffusion scheme | harmonic wall conductivity; no pore-gas flux |
| Changing geometry | coupled mesh and relative fluxes | element size adjustment | volume reconstruction | solid-grid update and remapping |
| Match before comparing | cell count, spacing and face laws | face laws, mesh transfer and inventory variables | `CONV_DIFF_SCHEME` and half-cell boundary nodes | cell locations, flux areas and inventories |

### 13.11.1 ThermaKin2Ds

TK §3 calls its spatial elements **finite volumes**, carrying component
masses and temperature. Element sizes change with deformation and are
adjusted by conservative splitting and mixing. This shares the inventory
view of our discretization, while using a different mesh-update procedure
(§11.9.1). The documented time integration uses Crank–Nicolson in the
primary coordinate and explicit transverse updates (§15.13.1).

Our species masses, optional enthalpy inventories and moving geometry enter
one coupled mass-matrix system. Compare the face laws and mesh transfer as
well as the inventory variables before expecting equal spatial errors.

### 13.11.2 Gpyro V2

V2 uses finite-volume transport with harmonic interface coefficients and
an iterative coupling of reaction, gas and thermal updates. Its current
condensed-species method is a direct mass update with corrections for
overconsumption (GP §6.5;
[`SOLVE_SPECIES_CONSERVATION_IN_CELL`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_mass.f90#L495-L742)).
The thermal solver treats one coordinate direction implicitly through a
tridiagonal solve and transverse terms explicitly (GP §6.8; V2 user guide
§6.2; [`SOLVE_TDMA_ACCORDING_SWEEP_DIRECTION`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_thermal.f90#L1361-L1469)).
In 1D the sole transport direction is implicit; the species update still
uses the direct mass calculation. Boundary treatment follows the active
half-cell path discussed in §12.11.2.

The gas convection–diffusion scheme is selected by `CONV_DIFF_SCHEME`.
Central, upwind, hybrid, power-law and exponential forms have different
Péclet-number coefficient functions (GP Table 2;
[`GET_A_SINGLE`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_funcs.f90#L726-L751)). The
[default is 3, hybrid](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_io.f90#L942-L951); V2 does not
automatically select among all five schemes as the Péclet number changes.
Its [interface property routine](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_funcs.f90#L576-L720)
uses distance-weighted harmonic interpolation.

Pyrolysis.jl takes the Darcy flux at each half cell's mean pressure with the upwind
composition, a separate diffusive law and distance-weighted harmonic face coefficients. Its semi-discrete
system is advanced with a stiff integrator and a coupled colored Jacobian.
Those shared finite-volume features do not make the diffusion laws or time
errors identical (§9.10).

### 13.11.3 FDS

FDS's standard wall discretizes through-thickness conduction and the local
reaction sources. Its [wall implementation](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90#L2817-L2917)
forms distance-weighted harmonic face conductivities and solves a tridiagonal
temperature system. Generated gas has no resolved pore-transport path
(§9.12.3), so matching the conductive stencil does not match our full
species/energy discretization.

The thickness update and remapping are additional parts of the discrete
problem (§11.9.3). Compare cell locations, flux areas and material inventories
as well as temperature profiles; temporal coupling is discussed in §15.13.3.

### 13.11.4 Sources and numerical evidence

TK §3 establishes its documented finite-volume method. GP §6, Table 2 and
V2 user guide §6.2 are checked against the linked coefficient, mass and thermal
routines. The FDS solid-phase heat-transfer discretization is checked against
the wall source above. Our face laws and residual assembly are in
`src/Physics/interface_transport.jl` and `src/Assembly/residual.jl`.

The exact-solution and manufactured-solution studies in §18.2 test particular
spatial operators and configurations. Shared harmonic interpolation does not
establish equal truncation error for the coupled models. User Guide §12.6
describes resolution studies; time-integration differences follow in §15.13.

---

## 13.12 Limitations and Open Issues

1. **Upwind gas composition.** The pressure-driven face flux carries the upwind
   cell's composition (§13.7.3), first order in a composition gradient; the
   second-order van Albada reconstruction exists
   only for the relative fluxes of a corrected moving mesh (§11.6). Sharp
   pressure-driven composition fronts are smeared at first order unless the mesh is
   refined.

2. **First-order boundary faces.** A boundary face is reached from its cell centre
   over the half-width (§13.2.3), so a face value fixed by a condition (a prescribed
   temperature, the solved surface temperature) carries a first-order error at the
   face. It is visible where a steep profile sits inside the boundary half-cell: in
   V-CPL-02 the surface-temperature closure, with the reaction zone inside that
   half-cell, shifts the steady-wave identity by about 1.3 % at $\Delta z\approx2\delta_r$
   and $7\times10^{-4}$ at $\Delta z\approx\delta_r$ ($\delta_r$ the reaction-zone
   thickness; the case's comments). The manufactured-solution cases impose boundary
   fluxes, not face values, for that reason (§18.2).

3. **No mixed cells.** Initial compositions are sampled at the cell centres, so an
   interface that does not lie on a face is moved to the nearest face. V-HC-04c
   measures the effect on a two-layer slab: the numerics match the moved-interface
   resistance network to $10^{-11}$, and the whole error against the true interface,
   1.64 % in flux and 1.47 K in the profile at $\Delta z=0.5$ mm, is the quantization.
   Put a node on every interface (§13.9.4).

4. **Radiative transfer on planar lines only.** `setup` refuses `RADIATIVE_TRANSFER`
   off planar coordinates and on meshes of more dimensions, where the two-stream rows
   do not generalize; beams enter through one end of the line (§8.4, §8.10).

5. **More dimensions.** Meshes of quadrilaterals, planar sections and meridian
   sections, run conduction, reactions and gas transport through `solve`, on a fixed
   mesh or on one that moves under the column closure, the one motion that takes gas
   transport, the material's frames and a lateral shrinkage law
   (§13.2.5, §13.2.6, §13.6.4); in-depth radiation, deactivation and the
   equidistribution correction are a line's, and the relative fluxes of a prescribed
   mesh velocity are first-order on more dimensions (§11.6.5). The gas flux has no cross
   part: it is the two-point flux along the normal, the face's flux only where
   $\mathbf C\hat{\mathbf n}$ lies along the line of the face, so `setup` refuses a mesh
   skewed by more than 1° against the transport's tensors at the start, a solve on a
   fixed mesh whose defect grows past 1° ends at `:misaligned`, and within the tolerance
   the dropped part does not fall under refinement (§13.6.1; V-GT-10d). A solve on a
   moving mesh ends at `:misaligned` where the dropped share $\eta_{\text{dr}}$ of a
   face or the rows' alternation passes its limit; neither limit bounds the error of the flux on rows
   that tilt, and rows that rise over two columns and fall over the next two do not
   count as alternating (§13.6.1). The material's frame may turn by at most 50°
   between the two cells of a face where gas moves: `setup` refuses more ("the
   orientation turns by more than 50° between the two cells of the face …: a frame is
   shared by the two cells of a face, so two layers whose axes differ cannot meet at
   one"). On a moving mesh the frame at a face is convected along the face's own edge, a
   chord of a curved grain, whose error falls under refinement and is multiplied by the
   ratio of the conductances (§7.1.3); a frame must be continuous, so
   layers whose axes differ are not represented, and the flux is not monotone where the
   face tensors have cross terms (§7.1.3, §7.9). A meridian section holds a body of
   revolution only, its material's azimuth a principal direction; its axis cells' values
   are those at their centres, off the axis, and their inventories carry the radius, so
   their mass tolerances are small (§15.5.6). A solid disc in planar coordinates
   is an annulus with a small insulated hole, whose error V-HC-09 gives (§13.9.7).
   Hexahedral meshes run on the same code, gas transport included as on a fixed mesh of
   quadrilaterals, and move under the potential closure by default, without gas transport,
   an orientation or a lateral law; they are verified by one case of steady conduction
   under a turned frame on a fixed mesh (V-HC-13, §1.2.2); gas on hexahedra has the
   module tests of `test/multid/test_gas.jl` and no verification case.

6. **Interfaces and masks on a line, without deactivation.** A finite contact
   conductance and a gas seal between regions are supported on a line only, where
   the contact is a third resistance in the two-point flux; on more dimensions the
   least-squares gradients would have to treat such a face as a boundary. They, and
   regions that hold different components, are refused with deactivation and under a
   prescribed mesh velocity (§12.8.4, §14.3). Since a region that holds gas meets one
   that holds none only across a seal, on a mesh of more dimensions every region holds
   the material's gas or none does.
