# 7. Heat Conduction, Gas Convection, and Energy Assembly

This chapter derives the condensed-phase energy balance as Pyrolysis.jl assembles
it: a cell balance of sensible enthalpy in flux form, advanced in one of two energy
states (the cell temperature by default, the cell's enthalpy inventory as the
alternative), in which the storage sums the heat capacity of every component, pore
gas included, and the sensible enthalpy carried by the gas flux relative to the
skeleton crosses the cell faces together with that flux. We develop each term from
its continuous form to its finite-volume discretization — Fourier conduction with
the guarded distance-weighted harmonic-mean face conductivity, the face scatter that
forms the discrete divergence, the gas enthalpy flux and its face temperatures, the
reaction-heat source $Q_{\text{rxn}}$, and the radiation source $Q_{\text{rad}}$ —
and we trace the residual sequence that produces the energy and mass rows. Particular
care is taken with the sign conventions of §2 (Nomenclature), with the precise set of
terms the code includes and excludes, and with the conversion between wall-film
heat and the direct-reservoir energy control surface (§9.5). Where useful, the Pyrolysis.jl forms are mapped to and
contrasted with ThermaKin2Ds, Gpyro V2, and FDS.

Index conventions for this chapter follow §2 overload note I1: **$i$ is the cell index**
($1\le i\le n$) and **$r$ is the reaction index**; the component/species index is $j$
($1\le j\le N_C$). The spatial coordinate is $z$ with $z=0$ the bottom/substrate
(boundary tag `:bottom` by default) and $z=L$ the top/exposed surface (tag `:top` by
default); heat enters from the top. Every face flux $F_f$ is a transport per unit face
area **along the face normal**, which points from the face's owner cell to its neighbour
and out of the domain on a boundary face: on a line the interior faces and the last face
have their normal along $+z$, the first face along $-z$. The orientation of face $f$ relative
to cell $i$ is $s_{if} = +1$ when the normal points out of $i$ (cell $i$ owns the face)
and $-1$ otherwise.

> **Frame of this chapter.** The balance developed here is written on cells that ride
> the skeleton — a fixed mesh, or a moving mesh without a correction. The condensed
> phase carrying $\rho c_p^{\text{eff}}$ is then at rest relative to the cell, and the
> energy row has no solid-convection term: the mesh-frame rate of the matrix-carried
> temperature is its material rate (§11.2.2). Where a correction moves the mesh
> relative to the solid, every face additionally carries the inventories at the
> relative velocity and the sensible enthalpy they carry (§11.6); that flux enters the
> same energy row as one more face energy flux (§7.3.3, §7.4.2).

---

## 7.1 Fourier Conduction and the Face Heat Flux

### 7.1.1 Continuous law

Conductive transport of sensible heat through the porous bulk, the condensed
components and the gas in their pores together, obeys Fourier's law,

$$
\mathbf{q}_{\text{cond}} = -k(T,\xi)\,\nabla T ,
\qquad
q_{\text{cond}}(z) = -k(T,\xi)\,\frac{\partial T}{\partial z}
\quad [\text{W}\,\text{m}^{-2}],
$$

with the minus sign expressing the second law: heat flows down the temperature gradient, in
the direction of decreasing $T$. The effective conductivity $k=k_{\text{eff}}(T,\xi)$ is the
composition- and temperature-dependent mixture conductivity built from the component
conductivities $k_j(T)$ by the chosen mixing rule (PARALLEL / SERIES / WEIGHTED / BRUGGEMAN)
on the **solid** volume-fraction basis; its construction is the subject of §5 (Effective
Properties & Mixing Rules). The state mapping evaluates it once per cell, at the cell's
positive-part concentrations and trial temperature, and keeps it both as it is and smoothly
floored at $10^{-6}$ W·m⁻¹·K⁻¹: conduction reads the unfloored value on every mesh, the
gas transport the floored one, under the material's frames the conductivity along the face
normal floored after the sum over the axes (§5.5). Only its *face value* enters here.

On a mesh of two or three dimensions a material whose conductivity is given per material
axis (§4.4.11) conducts anisotropically under the problem's orientation,

$$
\mathbf{q}_{\text{cond}} = -\mathbf K\,\nabla T,
\qquad
\mathbf K=\sum_{a=1}^{3}k_a\,\hat{\mathbf e}_a\hat{\mathbf e}_a^{\mathsf T},
$$

$k_a$ the mixture's conductivity along material axis $a$, mixed from the components'
entries along that axis by the same rule, and $\hat{\mathbf e}_a$ that axis at the
position; the mesh's plane sees the block of $\mathbf K$ in its own directions. An
isotropic material has $\mathbf K=k\,\mathbf I$. §7.1.3 gives the tensor a face uses.

### 7.1.2 Discrete face flux: distance-weighted harmonic mean

In the cell-centered finite-volume layout (§13, Finite-Volume Discretization) the
temperature $T$ is stored at cell centers $z_i^c$, and fluxes are required at the faces
that separate adjacent cells. For an interior face $f$ with owner cell $o$ and neighbour
cell $n$ (on a line, the cell below the face and the cell above it), cell temperatures
$T_o, T_n$ and center-to-face distances $d_o, d_n$ along the normal, the conductive flux
is

$$
\boxed{\;
q_f \;=\; -\,k_f\,\frac{T_n-T_o}{d_o+d_n}
\;}
\tag{7.1}
$$

where the **face conductivity** $k_f$ is the **distance-weighted harmonic mean** of the two
cell conductivities, in the guarded form of §5.12:

$$
\boxed{\;
k_f \;=\; \frac{(d_o+d_n)\,k_o\,k_n}{d_o\,k_n + d_n\,k_o + \eta\,(d_o+d_n)},
\qquad \eta = 10^{-20}\ \text{W}\,\text{m}^{-1}\,\text{K}^{-1}
\;}
\tag{7.2}
$$

Without the guard, (7.2) is the resistance-in-series mean
$(d_o+d_n)/(d_o/k_o + d_n/k_n)$, to which it is equal to a relative $\eta/k_f$. The
denominator $d_o+d_n$ of (7.1) is the center-to-center distance along the normal; on a
line it is $|z_n^c - z_o^c|$.

**Derivation of the harmonic mean from flux continuity.** Treat the half-cell on either side
of the face as a thermal resistance. With face area $A_f$ the resistance of the owner's
half is $R_o=d_o/(k_o A_f)$ and of the neighbour's half $R_n=d_n/(k_n A_f)$. At steady state
the same flux $q_f$ passes through both half-cells in series, so the temperature drop from
$T_o$ to $T_n$ across the combined resistance is

$$
T_o-T_n \;=\; q_f\,A_f\,(R_o+R_n)
\;=\; q_f\left(\frac{d_o}{k_o}+\frac{d_n}{k_n}\right).
$$

Solving for $q_f$ and writing it as an effective conductivity $k_f$ acting over the total
distance $d_o+d_n$,

$$
q_f \;=\; -\,\frac{T_n-T_o}{\dfrac{d_o}{k_o}+\dfrac{d_n}{k_n}}
\;\equiv\; -\,k_f\,\frac{T_n-T_o}{d_o+d_n},
\qquad
k_f=\frac{d_o+d_n}{\dfrac{d_o}{k_o}+\dfrac{d_n}{k_n}},
$$

which is (7.1)–(7.2) without the guard. The harmonic (resistance-in-series) mean is the
*only* face averaging that makes the discrete flux exact for a piecewise-constant
conductivity field (a sharp material interface at the face): an arithmetic mean would
over-predict the flux through the more-resistive layer. The same series-resistance
averaging is applied to the gas-transfer coefficient $\lambda$ and, with a smaller guard,
to the Darcy mobility $\kappa/\mu$ (§5.12, §9).

**Uniform-mesh limit.** When the cell centers are equidistant from the face, $d_o=d_n=d$,
(7.2) collapses to the standard (unweighted) harmonic mean,

$$
k_f \;\xrightarrow{\,d_o=d_n\,}\; \frac{2k_ok_n}{k_o+k_n}
$$

(up to the guard). On **stretched** meshes — for example, boundary-refined grids used to
resolve a steep near-surface thermal gradient — $d_o\ne d_n$, and the distance weighting
keeps the steady flux through a sharp interface at the face exact, at no extra cost.

**Vanishing conductivity.** The guard makes (7.2) go to zero continuously, with a finite
derivative, as either cell's conductivity vanishes, instead of cutting the face off below a
threshold. The cell conductivities are unfloored on every mesh (§5.5), so the guard alone
gives the insulating limit: no floor gives a cell with no conducting mass, which only a trial
state has, a heat leak, on a line as on a mesh of more dimensions (§7.1.3).

**Contact conductance.** A face of an interface between two regions with a finite contact
conductance $h_c$ [W·m⁻²·K⁻¹] (§12.8.4) adds the contact resistance $R_c=1/h_c$ in series
with the two half cells. The flux is (7.1) with the face conductivity

$$
\boxed{\;
k_f \;=\; \frac{(d_o+d_n)\,k_o\,k_n}{d_o\,k_n + d_n\,k_o + \eta\,(d_o+d_n) + R_c\,k_o\,k_n},
\qquad
q_f \;=\; -\,\frac{T_n-T_o}{d_o/k_o + d_n/k_n + R_c}
\;}
$$

(the second up to the guard), and $R_c=0$ on every other face, where this is (7.2). The
derivation above holds with the contact as a third resistance in the chain: the two half-cell
traces at the face then differ by $q_fR_c$, the jump of the imperfect contact, while the flux
is continuous. On two equal slabs of thickness $L$ and conductivity $k$ in imperfect
contact the cell temperatures converge at second order to the exact solution, whose
spatial modes satisfy $\lambda L\tan(\lambda L)=2h_cL/k$. An interface in perfect contact,
$h_c=\infty$, takes the plain path, so a deck with only perfect, open interfaces is the
deck without them, bit for bit.
The gas enthalpy flux reads the same $k_f$ (§7.4.2). A finite contact conductance is supported
on a line only: on more dimensions the gradient fits would have to treat the face as a
boundary, and `setup` refuses it.

The kernel evaluates (7.1) at the cell temperatures $T_i$ themselves, not at their trial
clamp, and with the center-to-face distances of the current geometry, each smoothly floored
at $10^{-8}$ of its reference value so that an inverted trial mesh keeps a finite flux. On a
mesh of more dimensions the distances are read from face and cell centres that are guarded in
turn: a face whose area vector collapses has the mean of its nodes as its centre, and a cell
whose volume vanishes the mean of its corners (§13.2.4).

> **Implementation note.** The interior face fluxes are added by `ConductionKernel`
> (`src/Kernels/conduction.jl`) to the face energy fluxes of the contributions (§7.7),
> with the face conductivity from `face_conductivity`: `guarded_harmonic_mean`
> (`src/Properties/effective_properties.jl`) where the face has no contact resistance, the
> series conductivity above where it has (the kernel's `contact`, each face's $R_c$, or `nothing` without a finite
> contact), and the distance floors `DISTANCE_FLOOR_FRACTION = 1e-8`.

### 7.1.3 Interior faces and boundary faces

The conduction kernel visits **only the interior faces between two live cells**. A face is
skipped when it is a boundary face (no neighbour) or when either of its cells has been
deactivated (§14). The heat flux through a boundary face is written by a different kernel,
the thermal boundary kernel (`ThermalBoundaryKernel`, `src/Kernels/thermal_boundary.jl`):
for each boundary tag it applies the tag's condition on the face that bounds the live cells
on that side (`live_face`; the boundary face itself while no cell beyond it has been
deactivated, otherwise the face of the outermost live cell), and it writes that face's
energy flux and its face temperature from the surface energy balance at the solved surface
temperature $T_s$ (§7.4.3, §12). Every kernel *adds* to the shared face fluxes; no kernel
overwrites another's, and a face beyond the live cells carries nothing. The interior
conduction and the boundary conditions are thus separated by face, and the colored Jacobian
(§15) differentiates both with the rest of the residual.

On a mesh of more than one dimension (§1.2.2, §13) a cell's
conductivity at a face is a tensor $\mathbf K_{i,f}$. Where the material has one
conductivity law along every axis in every component, a scalar material among them, it is
$k_i\mathbf I$, $k_i$ the cell's effective conductivity, unfloored, the same at every face.
Where the law differs between two of its axes in some component (`PerAxis`, §4.4.11), the
problem's `orientation` gives the frame $\mathbf Q$ of the material's axes: a 3 × 3 matrix
whose columns $\hat{\mathbf e}_1$, $\hat{\mathbf e}_2$, $\hat{\mathbf e}_3$ are the axes in
priority order (for wood the grain, the radial and the tangential axis), written in the
mesh's directions followed by the direction it does not resolve (the depth of a planar
section, the azimuth of a meridian section, the log's axis on a polar cross-section). It is
a matrix, the same everywhere; a function of the reference position returning one;
`grain_along(d; radial)`, the first axis along coordinate direction $d$, the second along
`radial` and the third along the remaining one; or `rings_about(pith; grain = 3)`, the
first axis along direction `grain`, the second pointing away from the line through `pith`
along the grain, the third along the rings. `setup` evaluates it once per face, at the face
centre $\mathbf x_f$ of the reference geometry. On a fixed mesh that is the frame at the face
at every state; on a mesh that moves with the solid it is the frame of the start, which the
residual convects. The tensor of cell $i$ at face $f$ is
the block of $\mathbf Q\,\operatorname{diag}(k_{i,1},k_{i,2},k_{i,3})\,\mathbf Q^{\mathsf T}$
in the mesh's directions there,

$$
\mathbf K_{i,f}=\sum_{a=1}^{3}k_{i,a}\,\mathbf p_a\mathbf p_a^{\mathsf T},
\qquad
\mathbf K_{i,f}\hat{\mathbf n}=\sum_{a=1}^{3}k_{i,a}\,(\mathbf p_a\cdot\hat{\mathbf n})\,\mathbf p_a,
$$

with $\mathbf p_a$ the first $D$ components of $\hat{\mathbf e}_a$ at the face and $k_{i,a}$
the cell's conductivities along the axes, each mixed from its components' entries along
axis $a$ by the material's own rule at the cell's mixing fractions and trial temperature
(§5), unfloored, in every residual evaluation (`axis_conductivity`, §5.13.2). The tensor is
symmetric by construction, and its normal conductivity
$\hat{\mathbf n}\cdot\mathbf K_{i,f}\hat{\mathbf n}=\sum_a k_{i,a}(\mathbf p_a\cdot\hat{\mathbf n})^2$
lies, to the frame's tolerance, between the smallest and the largest $k_{i,a}$, so it
vanishes only with the cell's conducting mass. Both cells of a face form their tensors in
the frame of that face: where their conductivities along the axes are equal, so are their
tensors at the face, whatever the frame does between the two cells. The kernels hold the
material along each axis with, on a fixed mesh, the frames' rows in the mesh's directions
face by face (`FaceFrames`), and on a moving one the frames of the start (`ConvectedFrames`),
the rows of the state being read from the derived state. Either is attached to the conduction
kernel by `with_frames` and shared with the thermal boundary kernel. Where gas moves (§9.6),
the gas transport kernel and the
gas-bearing boundary faces hold a table of the same frames and materials, without the
table of faces held at a prescribed temperature, and form each cell's transport coefficients and its conductivity along
the face normal from it in the same way, $\sum_a c_{i,a}(\mathbf p_a\cdot\hat{\mathbf n})^2$
(`gas_orientation.jl`).

`setup` checks the frame at every face, whatever the material: a 3 × 3 matrix of finite
real numbers with every entry of $\mathbf Q^{\mathsf T}\mathbf Q-\mathbf I$ at most
$10^{-8}$ (`FRAME_TOLERANCE`), used as given, not orthonormalized; a refusal names the face,
its tag and the position ("face …, tagged :…: the material axes at … are not orthonormal:
an entry of QᵀQ − I reaches …, above 1.0e-8"). `rings_about` is defined on the pith's line
itself only where the grain lies in the plane of a mesh of two dimensions, the radial axis
being then the section's other direction (so `rings_about((0, 0); grain = 2)` serves a
meridian section from its axis); a face centred on the line elsewhere is refused.
`PyrolysisProblem` refuses an orientation on a line ("a line takes no
orientation: its material runs along the axis its mesh declares, line_mesh(x;
material_axis)").

On a moving mesh of two dimensions under the column closure (§11.3.5) the cells are the
solid's, and the frame at a face is the frame of the start convected by the gradient of the
mesh map there. With $\mathbf t$ the face's edge from its first node to its second,
$\mathbf c$ the vector from the centre of the face's owner to its neighbour's, or to the
face's own centre on a boundary face, and $\mathbf t_0$, $\mathbf c_0$ the same two in the
reference mesh,

$$
\mathbf G_f=[\,\mathbf t\;\;\mathbf c\,]\,[\,\mathbf t_0\;\;\mathbf c_0\,]^{-1},
\qquad
\mathbf G_3=\operatorname{diag}(\mathbf G_f,\lambda_\perp),
$$

$\lambda_\perp$ the stretch of the direction the section does not resolve: on a meridian
section $r_f/r_{f,0}$, the radius of the face's centre over its radius in the reference mesh
(one at a face on the axis); on a planar section under a lateral shrinkage law
$\lambda_A=(A/A_0)^{1/2}$, the stretch of the depth (§10.6); one otherwise. The axes
$\hat{\mathbf e}^0_a$ of the start become

$$
\hat{\mathbf e}_1=\frac{\mathbf G_3\hat{\mathbf e}^0_1}{\lvert\mathbf G_3\hat{\mathbf e}^0_1\rvert},
\qquad
\hat{\mathbf e}_2\propto
\mathbf G_3\hat{\mathbf e}^0_2-(\hat{\mathbf e}_1\cdot\mathbf G_3\hat{\mathbf e}^0_2)\,\hat{\mathbf e}_1,
\quad\lvert\hat{\mathbf e}_2\rvert=1,
\qquad
\hat{\mathbf e}_3=\hat{\mathbf e}_1\times\hat{\mathbf e}_2
$$

(`face_map_gradient`, `material_axes`). An orthogonal frame cannot keep two convected
directions, and the axes' priority decides: the first follows the material line it starts
on, and the second is kept normal to it. $\mathbf G_f$ takes the face's reference edge to its
edge exactly, so on a face along the grain the first axis is the face's own edge. The first
two axes are divided by the square root of the smooth floor at $10^{-16}$ (`AXIS_FLOOR`) of
their squared length, which is their own length from a square of $2\times10^{-16}$ on, so that
the frame and its derivatives stay finite where a trial state collapses the mesh. The
residual forms the frames once per state, in `derive!` after the geometry (§13.10.2), from
the node positions and, under a law, the state's $A$; the conduction with its gradient fits,
the gas transport and the boundary faces all read them there.

`setup` makes its checks of the frames once, on the reference mesh: their form at every
face, the principal directions on a meridian section and at the faces that take the mirror
datum, and, where gas moves, the turn across a face. On every other moving mesh it refuses
an orientation, whatever the material: under a prescribed mesh velocity ("an orientation
needs a mesh that moves with the solid: a prescribed mesh velocity moves the mesh through a
solid at rest, whose frame the mesh's motion does not turn"), on hexahedra ("an orientation
on a moving mesh needs two dimensions: the frame at a face is convected along the face's
edge") and under the potential closure ("an orientation on a moving mesh is supported under
the column closure alone (closure = :column, on a mesh that declares its columns)").

The edge is the chord of a material line that has curved. On a face along the grain the first
axis departs from the line's direction at the face's centre by an angle of second order in the
cells' width, and the flux through the face errs by that angle times the ratio of the
conductivities along and across the grain. For a temperature linear in position on the unit
square in 64 × 64 cells, the grain along the rows and the rows' height shrunk by the fraction
$0.3\sin\pi x$, the largest error over the faces along the grain is 0.87 %, 8.9 % and 95 % of
the largest flux through them at ratios of $10^2$, $10^3$ and $10^4$, and about a quarter of
that on 128 × 128 cells; over the faces across the grain it is 0.02 % at each ratio.
The stretch $\lambda_\perp$ matters where an axis leaves the section's plane: on a planar
section of 8 × 4 cells after 10 s under a lateral shrinkage law, $\lambda_A=0.917$, a frame
formed with $\lambda_\perp=1$ is off by up to 0.033 in a component for a grain 30° out of the
plane, and by nothing beyond round-off for a grain along the rows.

Which materials take the frames is decided by law, not by value. The axes are grouped by
conductivity law, two axes in one group where every component has the same law along
both, compared with `===` (`conductivity_groups`): equal numbers are one law (each becomes
a `Float64` constant), as are two tables with equal entries and one function object given
on two axes; two function objects are two laws whatever they compute, and so are constants
of different number types built by hand, `ConstantProperty(1)` beside
`ConstantProperty(1.0)`. A material of one group conducts with one conductivity per cell,
that of the material along its first axis, with or without an orientation, and its rows
are those of the same problem with the scalar material and no orientation. A material
whose axes have equal values under distinct law objects takes the frames: its rows are
those of one conductivity per cell to round-off, except beside a held face, whose cells'
gradients the frames fit to second order, and the tests of a mirror face treat its axes
as distinct, so a symmetry plane oblique to them is refused. Where gas moves, the axes are
also grouped by gas transport law, two axes in one group where every condensed component
has the same permeability law and the same gas transfer coefficient law along both,
compared with `===` (`transport_groups`). The gas transport holds the frames where either
grouping has more than one group, the conductivity's included, since its upwinding switch
reads the conductivity along the normal (§7.4.2); a material of one group in both
transports gas with one set of coefficients per cell, the derived state's.

A frame is evaluated at faces and shared by a face's two cells, so an orientation
describes a continuous field of axes. Two layers whose axes differ meeting at a face both
conduct through it in the one frame evaluated there: a layered material whose axes change
between layers is not represented on a mesh of two or three dimensions. Where gas moves
under the frames, `setup` refuses a frame that jumps across a face: for every group of
axes of the conductivity and the transport laws, the projector of the group evaluated at
the two cell centres of each interior face may differ by at most $\sqrt2\sin50°$ in the
Frobenius norm (`FRAME_TURN`), the difference a group turned by 50° reaches ("the
orientation turns by more than 50° between the two cells of the face …: a frame is shared
by the two cells of a face, so two layers whose axes differ cannot meet at one"). A ring
field on eight cells about its pith turns 45° and passes; two layers whose axes differ
turn 90°.

On a meridian section (§13.2.6) the frame's components are in $(r,z,\theta)$ at each face
and the body is one of revolution: a material or a load that varies with the angle about
the axis is outside what the section represents. Under the frames `setup` requires the
azimuth to be a principal direction of every group $g$ of axes that share a conductivity
law or, where gas moves, a gas transport law, at every face: the coupling of the section to the azimuth,
$\bigl\lvert\sum_{a\in g}\mathbf p_a\,(\hat{\mathbf e}_a)_3\bigr\rvert$, is at most $10^{-8}$
(`MIRROR_PRINCIPAL_TOLERANCE`), or the problem is refused ("the material is not symmetric
about the axis at the face … of :…: a meridian section holds a material whose frame has the
azimuth as a principal direction (a body with the grain across its axis is a planar
section)"). A frame with an axis along the azimuth passes, `grain_along(2; radial = 1)`
(the grain along the axis) and `grain_along(1; radial = 2)` among them; a frame whose axes
turn out of the section into the azimuth passes only where the axes that do share one law.
A material of one group is not checked.

The normal of every face that takes the mirror datum below, a face of a symmetry tag or on
the axis, must be a principal direction of the cell's tensor at that face, so that the
cell's mirror image has the cell's own tensor. With one conductivity per cell every
direction is. Under the frames the tensor changes with the state, and `setup` makes two
tests at every such face, each refusing the problem by the face and its tag. For every
state: the normal is a principal direction of each group's in-plane projector
$\mathbf B_g=\sum_{a\in g}\mathbf p_a\mathbf p_a^{\mathsf T}$,
$\lvert\mathbf B_g\hat{\mathbf n}-(\hat{\mathbf n}\cdot\mathbf B_g\hat{\mathbf n})\hat{\mathbf n}\rvert\le10^{-8}$,
an absolute bound ("the face … of :… takes the mirror datum, but its normal is not a
principal direction of the material's frame there"); then
$\mathbf K_{i,f}\hat{\mathbf n}=\sum_g k_{i,g}\mathbf B_g\hat{\mathbf n}$, $k_{i,g}$ the
group's conductivity, whatever the conductivities. At the start: with the conductivities of
the face's cell at the initial temperature and composition,
$\lvert\mathbf K_{i,f}\hat{\mathbf n}-(\hat{\mathbf n}\cdot\mathbf K_{i,f}\hat{\mathbf n})\hat{\mathbf n}\rvert\le10^{-8}\lvert\mathbf K_{i,f}\hat{\mathbf n}\rvert$
("the face … of :… takes the mirror datum, but at the start the material's conductivities
turn the flux through it off its normal: the tangential part is … of the flux, above
1.0e-8"). The mirror datum is thus exact to $10^{-8}$ of the flux at the start; at a later
state of a fixed mesh the tangential part of $\mathbf K_{i,f}\hat{\mathbf n}$ is at most
$10^{-8}\sum_g k_{i,g}$, of the order of $10^{-8}$ times that state's ratio of the cell's
largest to its smallest axis conductivity. On a moving mesh the frame at such a face turns
with the face's edge and the line from its cell's centre to its own, and no test follows the
start's. Where gas moves, the first test is made as
well for each group of axes that share a permeability and a gas transfer coefficient law
(`transport_groups`, §4.4.11), whose tensors $\mathbf C_{i,f}$ the gas transport forms from
the same frames (§9.6), whatever the conductivity, one per cell included ("the face … of :… takes the
mirror datum, but its normal is not a principal direction of the material's frame there
for the gas transport coefficients"). A symmetry plane normal to an axis of the
material passes; one oblique to two axes of different laws is refused. On the axis of a
meridian section the first test is that the radial direction is a principal direction of
each group's projector at the axis faces, the statement that the axis is a line of
symmetry of the material.

**Transmission flux.** Across a planar material interface at the face, in perfect contact and
without a surface source, the temperature trace and the normal heat flux are common to both
sides; the normal slope jumps and the tangential flux need not be continuous. Write each
side's gradient at the face as $\alpha_i\hat{\mathbf n}+\mathbf g_\tau$ with the common
tangential part $\mathbf g_\tau$, and let $a_i=\hat{\mathbf n}\cdot\mathbf K_{i,f}\hat{\mathbf n}$,
$\mathbf b_i=\mathbf P\mathbf K_{i,f}\hat{\mathbf n}$ with $\mathbf P=\mathbf I-\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T}$,
both cells' tensors in the frame of the face, $\mathbf d$ the vector between the cell
centres and $\delta=d_o+d_n$. Flux continuity,
$q_f=-a_o\alpha_o-\mathbf b_o\cdot\mathbf g_\tau=-a_n\alpha_n-\mathbf b_n\cdot\mathbf g_\tau$,
and the temperature difference $T_n-T_o=d_o\alpha_o+d_n\alpha_n+\mathbf P\mathbf d\cdot\mathbf g_\tau$
eliminate the two normal slopes:

$$
q_f=-\frac{(T_n-T_o)+(\mathbf w-\mathbf P\mathbf d)\cdot\mathbf g_\tau}{d_o/a_o+d_n/a_n},
\qquad
\mathbf w=\frac{d_o\mathbf b_o}{a_o}+\frac{d_n\mathbf b_n}{a_n}.
$$

In product form, with the guard of (7.2),

$$
\boxed{\;
q_f=-a_f\,\frac{T_n-T_o}{\delta}-\Bigl(\mathbf b_f-a_f\,\frac{\mathbf P\mathbf d}{\delta}\Bigr)\cdot\mathbf g_\tau,
\qquad
a_f=\frac{\delta\,a_oa_n}{d_oa_n+d_na_o+\eta\,\delta},\quad
\mathbf b_f=\frac{d_oa_n\mathbf b_o+d_na_o\mathbf b_n}{d_oa_n+d_na_o+\eta\,\delta}
\;}
\tag{7.2a}
$$

with $\mathbf g_\tau=\mathbf P\,(d_n\nabla T_o+d_o\nabla T_n)/\delta$ from the two cells'
gradients. $a_f$ is the series resistance (7.2) of the normal conductivities: with no
tangential gradient, two unit squares under `grain_along(1; radial = 2)`, of the
conductivities $(1,1,1)$ and $(100,1,1)$ along the axes, their shared face normal to the
first axis and its half-distances $d_o=d_n=0.5$ m, conduct $-198.0198$ W m⁻² at 100 K,
where a mean of the two tensors would give $-5050$. Where the two cells' tensors at the
face are proportional, $\mathbf K_{i,f}=c_i\mathbf M$ (one conductivity per cell, with
$\mathbf M=\mathbf I$; or conductivities along the axes in one ratio), (7.2a) is the
two-point part $-(\hat{\mathbf n}\cdot\mathbf K_f\hat{\mathbf n})(T_n-T_o)/\delta$ and the
cross-diffusion part $-\mathbf t\cdot\nabla T_f$,
$\mathbf t=\mathbf K_f\hat{\mathbf n}-(\hat{\mathbf n}\cdot\mathbf K_f\hat{\mathbf n})\,\mathbf d/\delta$,
of the harmonic face tensor $\mathbf K_f=c_f\mathbf M$, $c_f$ the series mean (7.2) of
$c_o$ and $c_n$. As either side's normal conductivity vanishes, $a_f$ and $\mathbf b_f$
vanish with it: no floor gives an insulating cell a heat leak.

**The two-point form.** On a fixed mesh of more than one dimension whose every face is
K-orthogonal whatever the state, the cross part vanishes at every face and conduction
takes its two-point form (`TwoPoint`, `with_two_point`). `setup` tests each face that can
carry heat or gas (not a face of zero area, on the axis of a meridian section, nor a
boundary face of a tag both adiabatic and impermeable): for every group $g$ of material
axes that share a conductivity law and, where gas moves, a gas transport law, the vector
$\sum_{a\in g}\mathbf p_a(\mathbf p_a\cdot\hat{\mathbf n})$, $\hat{\mathbf n}$ itself
without an orientation, is zero or lies along the line the face's flux is taken along (the
two cell centres of an interior face, the cell centre and the face centre of a boundary
face) to $10^{-10}$ in the sine of the angle (`ALIGNED_TOLERANCE`, `_aligned`). Then
$\mathbf K_{i,f}\hat{\mathbf n}=\sum_g k_{i,g}\sum_{a\in g}\mathbf p_a(\mathbf p_a\cdot\hat{\mathbf n})$
lies along that line for every set of conductivities, and the flux is
$q_f=-a_f(T_n-T_o)/\delta$, with $a_i=\hat{\mathbf n}\cdot\mathbf K_{i,f}\hat{\mathbf n}$ and
$a_f$ their guarded series mean (7.2a); no cell fits a gradient, `setup` builds no mirror
table and holds no faces under the frames, and a boundary face conducts
$k_n(T_s-T_i)/d$ with no cross part. A box of rectangles or hexahedra and a meridian
section of rectangles take this form with one conductivity per cell, or under a frame
whose axes lie along the mesh's directions or normal to its plane; a skewed mesh, or a
frame turned in the plane of the mesh, does not. Every fixed problem that passes the test
takes it, with gas transport or without, and a cell's rows then reach its face neighbours
alone in the Jacobian's pattern (§15.10). The test is of the frames and the geometry
alone, whereas the K-orthogonality the gas transport reports and refuses is read with the
coefficients at a state (§9.6).

**Gradients.** The cell gradients are least-squares fits over the live face neighbours
(§13.6.4), each neighbour $j$ of cell $i$ taken at its *transmission image* through the shared
face $f$,

$$
\mathbf d'_{ij}=(\mathbf x_j-\mathbf x_i)
+\bigl(\hat{\mathbf n}\cdot(\mathbf x_j-\mathbf x_f)\bigr)\,
\frac{(\mathbf K_{i,f}-\mathbf K_{j,f})\,\hat{\mathbf n}}{\hat{\mathbf n}\cdot\mathbf K_{j,f}\hat{\mathbf n}},
$$

both tensors in the frame of the shared face: the displacement at which a field affine on
either side of the face, with common trace and normal flux, is affine as seen from cell
$i$, $T_j-T_i=\nabla T_i\cdot\mathbf d'_{ij}$ exactly. At its physical position a neighbour
across an interface would blend two normal slopes into one fit, and the cross part would
carry that error into the faces parallel to the interface, on orthogonal grids as well as
skewed ones. The image is the plain displacement between cells whose tensors at the face
are equal, whatever the frame does between them. A neighbour that conducts at most
$10^{-12}$ of the cell's normal conductivity (`INSULATING_NEIGHBOUR`) enters as the limit of
its image, the unit-weight row
$(\mathbf K_{i,f}\hat{\mathbf n}/|\mathbf K_{i,f}\hat{\mathbf n}|)\cdot\nabla T_i=0$ of an
insulated face. Under the frames a cell with a held face fits its gradient to second order,
the prescribed temperatures among its data (§13.6.4).

**The mirror datum.** A boundary face of a symmetry tag of the condition set (§12.7.6), or a
face on the axis of a meridian section, adds to its cell's fit the datum of the cell's mirror
image across the face. The image sits at $\mathbf x_i+2d\,\hat{\mathbf n}$, $d$ the
centre-to-face distance, with the cell's temperature and, the normal being a principal
direction of $\mathbf K_{i,f}$, the cell's own tensor, so its transmission image is
$\mathbf d'=2d\,\hat{\mathbf n}$ and its weighted dyad $\mathbf d'\mathbf d'^{\mathsf T}/\lvert\mathbf d'\rvert^2$
is $\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T}$, with a zero right-hand side. That is the
zero-flux row $(\mathbf K_{i,f}\hat{\mathbf n}/\lvert\mathbf K_{i,f}\hat{\mathbf n}\rvert)\cdot\nabla T_i=0$
at unit weight, written from $\hat{\mathbf n}$ alone: it reads no state and has no branch at a
cell without conducting mass. A cell of a half domain beside its symmetry plane thus has the
fit of the full domain's cell, to round-off. On the axis the row states $\partial T/\partial r=0$
at $r=0$: with the datum of an outer neighbour of equal width it gives the radial gradient
$T''h/2$ at the centre of an axis cell of width $h$, exact for a field even in $r$ and quadratic,
where the one-sided fit gives $T''h$; and a column one cell wide beside such a face has a fit of
full rank. A face that is adiabatic and not declared contributes nothing, as every boundary face
of the fit above: the datum is a declaration, and an adiabatic face's fit is unchanged by it.
The faces that take it are the conduction kernel's `mirror` table (`with_mirror`), built by
`setup` from the set's symmetry tags and `axis_faces`; a mesh with no such face carries no table
and runs the fit as stated above.

**Properties.** The operator is conservative, exact for constants, and exact for
piecewise-affine fields across grid-fitted planar interfaces under one conductivity per cell
or one uniform frame, wherever no cell's fit is regularized, that is, wherever the
neighbours' images of every cell spread over every direction with a normalized determinant
of at least $10^{-4}$ (§13.6.4): a jump of the conductivities along the axes by one factor,
or by unequal factors that turn the image correction off the normal, on orthogonal and
sheared quadrilaterals and hexahedra. For a field linear in position in a material
of uniform conductivities, under any frame field and on distorted meshes, every face flux,
those of held faces included, is, wherever no fit is regularized, the exact
$-\hat{\mathbf n}\cdot\mathbf K(\mathbf x_f)\nabla T$ with the frame at the face. On layered
coefficients the cell temperatures converge at second order (§13.6.4). It is not monotone
where the face tensors have cross terms, which a frame turned in the plane of the mesh or
rings about a pith give: on unit squares at unit volumetric heat capacity under a uniform
frame turned in the plane, whose tensor has $K_{12}>0$, an interior cell's coefficients are
$+K_{12}/2$ on its two diagonal neighbours along $(1,1)$ and $-K_{12}/2$ on the two along
$(1,-1)$ (the signs swap with $K_{12}$), so a cell can heat above every neighbour (§7.9).
Where the images miss a direction or barely span it, a smoothly switched Tikhonov term makes
the unresolved component of the gradient small or zero, and the fit is then not exact
(§13.6.4). On a meridian section the statements hold for the values at the cell centres, the
centroids of the cells' sections: the fluxes read centres and normals and no weight, so a
field affine in $(r,z)$ has the exact gradient and normal flux at every face, the face areas
weighting the fluxes in the divergence (7.3). A centre's value differs from the cell's volume
mean by $O(\Delta r^2/r)$ where the field varies with $r$ (§13.2.6).

The boundary kernel conducts $k_n(T_s-T_i)/d+\mathbf t\cdot\nabla T_i$,
$k_n=\hat{\mathbf n}\cdot\mathbf K_{i,f}\hat{\mathbf n}$ and
$\mathbf t=\mathbf K_{i,f}\hat{\mathbf n}-k_n(\mathbf x_f-\mathbf x_i)/d$, tangential to the
face, into a boundary cell from its own tensor at the face, under the frames in the frame of
the boundary face, and its fitted gradient (§12); where $k_n$ vanishes the face conducts
nothing and its temperature is the cell's (a prescribed temperature stays prescribed). On a
line $\mathbf d$ is along the normal and the cross part vanishes identically, as it does in
the two-point form. A boundary face that exchanges gas conducts the same: its surface
balance (§9.5, §12.2.1) reads $k_n$, smoothly floored at `CONDUCTIVITY_FLOOR`, and the cell
temperature $T_i-\mathbf t\cdot\nabla T_i\,d/k_n$, so that it conducts
$k_n(T_s-T_i)/d+\mathbf t\cdot\nabla T_i$ as the thermal condition alone does (at a held
face under the frames with $\mathbf G_s$ in place of $\nabla T_i$). The faces on
the axis of a meridian section, of zero area, and the faces of a symmetry tag take no
condition: they are adiabatic, the boundary kernel writing zero flux and, as the face's
temperature, the one through which the cell conducts nothing, $T_i-\mathbf t\cdot\nabla T_i\,d/k_n$,
the cell's own where the cross part is zero (on a line and in the two-point form; §12.7.6), and they differ from an adiabatic face of a tag the set
does not name only by the mirror datum in the fit. Element death on a mesh of more
dimensions exposes the faces between live and dead cells, which take the condition of the
exposed tag (§14.5).

**Held faces under the frames.** Off the two-point form, a boundary face of a tag whose
condition is a prescribed temperature, a bare `DirichletThermalBC` (not a member of a combined condition, §12.3.6)
uniform over its tag or an `AtFace` function of position and time (§12.7.5), conducts
under the frames

$$
k_n\,\frac{T_b-T_i}{d}+\mathbf t\cdot\mathbf G_s
$$

into its cell, $T_b$ the prescribed temperature at the face centre and $\mathbf G_s$ its
derivative along the face there: zero for a temperature uniform over its tag, and for an
`AtFace` function of position the tangential part of its gradient by forward-mode
differentiation, so such a function must accept dual numbers. Since $\mathbf t$ is
tangential, only that derivative enters: the flux depends on the state through the cell's
temperature and composition, and on a moving mesh the node positions, and not through the
cell's gradient; it is exact for a field linear in position, and locally it is the
two-point secant along the normal, first order, as on the isotropic path. The cell's
gradient, which the cross parts of its interior faces read, is fitted to second order with
the prescribed temperatures among its data (§13.6.4). A face that element death exposes
keeps the cross part read with the cell's gradient whatever its condition; a flux,
convective or radiative face, whose temperature is an unknown of its balance, keeps the
boundary kernel's conduction with the cell's gradient; and a cell without a held face
keeps the fit over its neighbours. The conducted flux the outputs report at a held face
is the residual's (§12.9.1). With one conductivity per cell a held face conducts as every
other boundary face, with the cell's gradient from the fit over its neighbours.

---

## 7.2 The Discrete Divergence Operator

The face fluxes enter the balances through their divergence. Integrating
$\nabla\!\cdot\mathbf{F}$ over cell $i$ and applying the divergence theorem gives the net
outflow through the bounding faces,

$$
\boxed{\;
\int_{\Omega_i}\nabla\!\cdot\mathbf F\,dV \;=\; \sum_{f\in\partial i} s_{if}\,A_f\,F_f
\;}
\tag{7.3}
$$

with $A_f$ the area of face $f$ in the current geometry ($A$ on a planar line; $2\pi rA$ and
$Ar^2$ on cylindrical and spherical lines; on a planar mesh of quadrilaterals the edge's length
times the depth, on a meridian section the area $\Theta L_f(r_1+r_2)/2$ its edge sweeps within
the wedge, zero on the axis; §13.2) and $(1/V_i)\sum_f s_{if}A_fF_f$ the
cell-averaged divergence, $V_i$ the cell's volume ($\Theta\int r\,dA$ over the section on a
meridian section). The rows are **extensive**: because the integrated states are the
cell masses and the temperature row divides by the extensive heat-capacity sum $C_i$ (§7.3.3),
the assembly forms the face sums (7.3) themselves and never divides by a volume.

**The scatter.** The row assembly (`assemble_rows!`, `src/Assembly/residual.jl`) loops over the
faces once: each face adds $-F_f A_f$ to its owner's row and $+F_f A_f$ to its neighbour's (a
boundary face has no neighbour). The energy row of cell $i$ thus receives
$-\sum_f s_{if}A_f F^E_f$ from its face energy fluxes (§7.3.3), and the mass rows receive the
**face-flux part of the mass rate**

$$
\dot M_{j,i} \;=\; -\sum_{f\in\partial i} s_{if}\,A_f\,F_{j,f}
\qquad [\text{kg}\,\text{s}^{-1}],
\qquad j=1,\dots,N_C ,
\tag{7.4}
$$

which the temperature row also reads (§7.3.3).

**Sign convention (outflow-positive).** With the normal pointing out of the owner, a positive
$F_f$ carries the quantity out of the owner and into the neighbour. On a line, cell $i$ owns
its top face and is the neighbour of its bottom face, so (7.3) reads
$A\,(F_{\text{top}} - F_{\text{bot}})$: positive when there is a *net loss* from the cell.
Because the rows carry the face sums with a minus sign, a net outflow correctly *reduces*
$dT_i/dt$ and $dm_{j,i}/dt$: a cell losing more heat than it gains cools.

**Conservation.** Every interior face flux is added to one cell and subtracted from the other,
so the sum of the rows over the live cells telescopes to the boundary faces alone: a constant
flux field gives zero net rate in every cell, and
$\sum_i \int_{\Omega_i}\nabla\!\cdot\mathbf F\,dV = \sum_{f\in\text{boundary}}A_fF_f$
recovers the global balance exactly. This is the discrete conservation property the ledgers
of §16 rest on (`test/assembly/test_residual_jacobian.jl`, "row assembly conserves mass and
scatters fluxes antisymmetrically"). The face areas and the cell geometry are those of the
current state, so on a moving mesh the scatter picks up the geometric change of every cell
(§11.5).

---

## 7.3 Effective Heat Capacity and the Energy Equation

### 7.3.1 The energy balance and its temperature form

The quantity Pyrolysis.jl conserves is the **sensible enthalpy** of the material,
$\sum_j \xi_j h_j(T)$, with $h_j(T) = \int_{T_{\text{ref}}}^{T} c_{p,j}\,dT'$ on the common
datum $T_{\text{ref}} = 298.15$ K (§5.4.3). On cells that ride the skeleton its balance is
(§1.4.1, §3.3)

$$
\boxed{\;
\frac{\partial}{\partial t}\Big(\sum_j \xi_j h_j\Big)
+ \nabla\!\cdot\Big(\mathbf q_{\text{cond}} + \sum_g h_g\,\mathbf J_g\Big)
\;=\; Q_{\text{rad}} + Q_{\text{rxn}} + Q_{\text{pc}} + \sum_j S_j\,h_j
\;}
\tag{7.5}
$$

with $\mathbf J_g$ the mass flux of gas component $g$ relative to the skeleton,
$Q_{\text{rxn}} = -\sum_r h_r r_r$ the reaction heat with the heats quoted at the local
temperature (§6.6), $Q_{\text{pc}} = -\sum h_{\text{pc}} r_{\text{pc}}$ the heat of the phase
changes (§6.7), and $S_j = \sum_r \nu_{r,j} r_r \pm r_{\text{pc}}$ the source of component $j$;
the last term converts the heat of reaction to the sensible-enthalpy datum (§6.6.3).
Subtracting $h_j$ times each species balance
$\partial_t\xi_j + \nabla\!\cdot\mathbf J_j = S_j$ ($\mathbf J_j \equiv 0$ for condensed
components) and using $\nabla h_g = c_{p,g}\nabla T$ gives the **temperature form**

$$
\boxed{\;
\rho c_{p}^{\text{eff}}(T,\xi)\,\frac{\partial T}{\partial t}
\;=\;
-\,\nabla\!\cdot\mathbf{q}_{\text{cond}}
\;-\; \sum_g c_{p,g}\,\mathbf J_g\!\cdot\!\nabla T
\;+\; Q_{\text{rad}}
\;+\; Q_{\text{rxn}} + Q_{\text{pc}}
\;}
\tag{7.6}
$$

with, term by term,

| term | expression | role | § |
|---|---|---|---|
| $\mathbf{q}_{\text{cond}}$ | $-k\,\nabla T$ | Fourier conduction | 7.1 |
| $-\sum_g c_{p,g}\,\mathbf J_g\!\cdot\!\nabla T$ | temperature-form reading of $-\nabla\!\cdot(\sum_g h_g\mathbf J_g)$ | gas sensible-enthalpy transport | 7.4 |
| $Q_{\text{rad}}$ | model-dependent | volumetric radiation absorption | 7.5, §8 |
| $Q_{\text{rxn}}$ | $-\sum_r h_r r_r$ | reaction heat | 7.5 |
| $Q_{\text{pc}}$ | $-\sum h_{\text{pc}} r_{\text{pc}}$ | phase-change heat | 6.7 |

The subscript $g$ runs over the **gas** components only. The storage coefficient
$\rho c_p^{\text{eff}}$ is the **mixture** volumetric heat capacity, defined next. The code
does not assemble (7.6) pointwise: it assembles the cell integral of (7.5) in flux form, and
its temperature row is the cell integral of (7.6) obtained from it exactly (§7.3.3).

### 7.3.2 Mixture heat capacity: every component stores sensible heat

The volumetric thermal storage sums every component, gas included:

$$
\boxed{\;
\rho c_p^{\text{eff}}(T,\xi)
\;=\!\!\sum_{j=1}^{N_C}\!\! \xi_j\,c_{p,j}(T)
\;}
\qquad [\text{J}\,\text{m}^{-3}\text{K}^{-1}]
\tag{7.7}
$$

and its discrete, extensive form is the cell's **heat-capacity sum**
$C_i = \sum_j m_{j,i}\,c_{p,j}(T_{\text{trial},i})$, smoothly floored at
$\rho c_{p,\text{floor}}V_i(0)$ with $\rho c_{p,\text{floor}} = 10^3$ J·m⁻³·K⁻¹ (§5.4.1,
equation (5.10)), so that a cell emptied of all mass keeps a finite rate.

The pore gas is at the matrix temperature (one-temperature model, §3.1.2) and its mass is an
integrated state, so its storage is retained without another energy unknown.
Gpyro V2's default thermal-equilibrium exchange neglects gas storage and gas conduction;
`FULL_QSG` retains both. The standard FDS wall model has no pore-gas inventory. At $1\,\text{atm}$ the in-pore gas heat capacity is a small
fraction of the matrix heat capacity, from a few hundredths of a percent to about half a
percent (the estimate is in §5.4.2), scaling with pressure.

The gas enters the energy equation in two places and two places only: its storage in (7.7)
and the sensible enthalpy its *flux relative to the skeleton* carries across the faces
(§7.4). The derivation of §3.3.2 shows these two terms, plus the reaction heat with heats
quoted at the reaction temperature, to give our temperature balance. Its gas
transport terms correspond to those in ThermaKin Eq. 17; the other closures
still require matching (§7.8). On a moving mesh the whole $\rho c_p^{\text{eff}}$ rides the mesh with the skeleton, so
there is no mesh-motion term in the energy equation (§11.2.2, §11.2.4).

> **Implementation note.** $C_i$ is the field `cp_sum` of the derived state, evaluated by the
> state mapping (`src/States/derived.jl`) as the unrolled sum `heat_capacity_sum` over the
> component tuple with no phase branch (`src/States/caloric.jl`). The same masses and
> sensible enthalpies define the energy inventory of the ledger (§16.4), and a deactivation
> event merges cells at their summed sensible enthalpy (§14.3.3).

### 7.3.3 The discrete energy row

Integrating (7.5) over cell $i$ with the divergence theorem (7.3) gives the cell's
**energy right-hand side**

$$
E_i \;=\; S_{E,i} \;-\; \sum_{f\in\partial i} s_{if}\,A_f\,F^{E}_{f},
\qquad
F^{E}_{f} \;=\; q_f + \sum_j F_{j,f}\,h_j(T_f)
\quad [\text{W}\,\text{m}^{-2}],
\tag{7.8}
$$

with $S_{E,i}$ [W] the cell's energy source — the reaction heat $Q_{\text{rxn},i}V_i$ and the
absorbed radiation (§7.5) — and $F^E_f$ the face's **energy flux**: conduction plus the
sensible enthalpy its mass fluxes $F_{j,f}$ carry at the face temperature $T_f$ (§7.4.2), with
$q_f$ including, at an interior face, the conduction $D_f(T_o-T_n)/(d_o+d_n)$ the gas transport
adds where its flux outweighs conduction (§7.4.2). The
energy row is then written in one of two energy states (`energy_state`):

$$
\textbf{temperature form:}\quad
\frac{dT_i}{dt} \;=\; \frac{E_i - \sum_j h_j(T_i)\,\dot M_{j,i}}{C_i},
\tag{7.9}
$$

$$
\textbf{inventory form:}\quad
\frac{dH_i}{dt} \;=\; E_i + \sum_j \omega_{j,i}\,V_i\,h_j(T_i),
\tag{7.10}
$$

with $\dot M_{j,i}$ the face-flux part of the mass rate (7.4), $\omega_{j,i}V_i$ the reaction
mass source [kg·s⁻¹] and $H_i$ the cell's enthalpy inventory (the extended caloric relation
(5.12), equal to $\sum_j m_{j,i}h_j(T_i)$ away from empty cells). Substituting (7.4) and (7.8)
into (7.9),

$$
C_i\,\frac{dT_i}{dt}
\;=\; S_{E,i}
\;-\; \sum_{f\in\partial i} s_{if}\,A_f\Big[q_f + \sum_j F_{j,f}\big(h_j(T_f) - h_j(T_i)\big)\Big],
\tag{7.11}
$$

the cell integral of (7.6): the conductive divergence, the gas enthalpy transport as the face
enthalpy relative to the cell's own (§7.4.2), and the sources. The two rows are one balance:
with the mass rows $dm_{j,i}/dt = \omega_{j,i}V_i + \dot M_{j,i}$ (§7.3.4) the product rule
gives $dH_i/dt = C_i\,dT_i/dt + \sum_j h_j(T_i)\,dm_{j,i}/dt$, which turns (7.9) into (7.10).
In the inventory form the inventory less its integrated rate is a linear invariant of the
semi-discrete system, conserved to round-off by every Runge–Kutta step; in the temperature
form energy is conserved to the integrator's order (§15.3.2, §16.5.2). The code is exactly
(`_energy_row`, `src/Assembly/residual.jl`):

```julia
@inline function _energy_row(::TemperatureState, E, S_T, c::Contributions{NC}, ds, i) where {NC}
    for j = 1:NC
        E -= ds.h[j, i] * c.M_flux[j, i]
    end
    return E / ds.cp_sum[i] + S_T
end

@inline function _energy_row(::EnthalpyState, E, S_T, c::Contributions{NC}, ds, i) where {NC}
    for j = 1:NC
        E += c.S_mass[j, i] * ds.h[j, i]
    end
    return E + ds.cp_sum[i] * S_T
end
```

with `E` the cell's energy source plus its scattered face energy fluxes, `c.M_flux` the
face-flux part of the mass rates, `c.S_mass` the reaction mass sources and `ds.h` the
sensible enthalpies at the cell temperature. `S_T` is an external temperature-rate source
[K·s⁻¹] (`VolumetricSources`, for verification by manufactured solutions; zero otherwise),
added as $S_T$ to the temperature row and as $C_iS_T$ to the inventory row. The storage
coefficient enters at exactly one place — the divisor $C_i$ of the temperature form, the
mixture value (7.7).

### 7.3.4 Species equations (companion to the energy equation)

The same row assembly writes the mass rows, the cell masses being the unknowns:

$$
\frac{dm_{j,i}}{dt}
\;=\; \omega_{j,i}\,V_i \;+\; \dot M_{j,i},
\qquad
\omega_{j,i} = \sum_r \nu_{r,j}\,r_{r,i},
\tag{7.12}
$$

with the reaction mass source written by the reaction kernel (§6.1.2) and the face fluxes
scattered by (7.4) (and, for verification, an external mass source). The gas-transport
kernel writes face fluxes for the gas components only (§9), so on a mesh that rides the
skeleton the solids and liquids move only through reactions; where a correction moves the mesh
relative to the solid, the relative-flux kernel carries every component across the faces
(§11.6). Because the masses are the states and each face flux enters two cells with opposite
signs, mass is conserved exactly.

---

## 7.4 The Gas Enthalpy Flux

### 7.4.1 Origin: the gas-enthalpy divergence

In the conservative balance (7.5) the sensible enthalpy carried by the gas appears as the
divergence of an enthalpy flux,

$$
\nabla\!\cdot\!\Bigl(\sum_g h_g(T)\,\mathbf{J}_g\Bigr),
\qquad
h_g(T) = \int_{T_{\text{ref}}}^{T} c_{p,g}(\tau)\,d\tau .
$$

Expanding this divergence with the product rule (exact even for temperature-dependent
$c_{p,g}$, since $\nabla h_g = c_{p,g}(T)\,\nabla T$),

$$
\nabla\!\cdot\!\Bigl(\sum_g h_g\,\mathbf{J}_g\Bigr)
=
\underbrace{\sum_g c_{p,g}\,\mathbf{J}_g\!\cdot\!\nabla T}_{\text{advection}}
\;+\;
\underbrace{\sum_g h_g\,\nabla\!\cdot\!\mathbf{J}_g}_{\text{generation/divergence}} .
\tag{7.13}
$$

The temperature form (7.6) keeps the **advection** piece, with a leading minus sign; the
generation piece cancels against $h_g$ times the gas species balance, with the reaction
heat quoted at the reaction temperature (§3.3.2, §6.6.3). Physically, the advection piece is
the rate at which flowing gas deposits or removes sensible heat as it crosses a temperature
gradient: gas moving from hot toward cold heats the cell it passes through, and vice versa. It
carries the enthalpy of the gas *flux* relative to the skeleton; the gas *storage* sits in
$\rho c_p^{\text{eff}}$ (§7.3.2).

Pyrolysis.jl does not evaluate the advection piece as a volumetric source. It assembles the
conservative flux itself: every face carries $\sum_j F_{j,f}\,h_j(T_f)$, the sensible enthalpy
of the **same** mass fluxes $F_{j,f}$ that the mass rows carry, and the temperature row (7.9)
subtracts the enthalpy the cell's net mass inflow brings at the cell temperature,
$\sum_j h_j(T_i)\dot M_{j,i}$. Together they are the face sum of (7.11), whose bracket
$h_j(T_f) - h_j(T_i)$ is the discrete advection (§7.4.2).

### 7.4.2 Discretization: the face temperatures

The face energy flux (7.8) gains $\sum_j F_{j,f}\,h_j(T_f)$ from every kernel that writes a
mass flux, each with the face temperature of its own flux:

- **Interior face, gas transport.** The gas-transport kernel (`GasTransportKernel`,
  `src/Kernels/gas_transport.jl`) evaluates the sensible enthalpies of the gas components at
  the **distance-weighted face temperature**

  $$
  T_f \;=\; \frac{d_n\,T_o + d_o\,T_n}{d_o + d_n},
  \tag{7.14}
  $$

  the linear interpolation of the two cell temperatures to the face. The mass
  flux uses this interface temperature and each half-cell temperature in the
  flux-matching solve (§9). The face adds the conduction

  $$
  D_f\,\frac{T_o-T_n}{d_o+d_n},
  \qquad
  D_f=\max\bigl(0,\;a_o-k_f,\;a_n-k_f\bigr),
  \qquad
  a_i=(d_o+d_n)\,\frac{\sum_jF_{j,f}\bigl[h_j(T_f)-h_j(T_i)\bigr]}{T_n-T_o},
  $$

  with $k_f$ the face conductivity (7.1) of the two cells' floored conductivities along
  the face normal, under the material's frames $\sum_a k_{i,a}(\mathbf p_a\cdot\hat{\mathbf n})^2$
  floored after the sum (§5.5, §7.1.3), across an interface of finite
  contact conductance the series conductivity with the contact resistance (§7.1.2). $a_o$ and $a_n$ are the
  heat-capacity flux leaving the owner and the neighbour through the face times their
  center-to-face distances, from the enthalpy secants between $T_f$ and the cell
  temperatures; for constant heat capacities $a_o = C\,d_o$ and $a_n = -C\,d_n$, with
  $C=\sum_jF_{j,f}c_{p,j}$ the face's net heat-capacity flux. Where the temperature
  difference is below $10^{-11}$ of the larger cell temperature, where the enthalpy
  difference has lost its digits to rounding, the secants take their limit, the heat
  capacities at the mean temperatures; the coupling that limit sets differs from the
  secants' by about $\lvert F\rvert c_p'\,\Delta T^2$, below the flux's rounding. $D_f$ is the least conductivity
  that keeps both cells' couplings across the face nonnegative (property 4 below).
- **Boundary face.** The coupled mass/thermal kernel assembles $E_{out}=H_r-q_r$.
  Outgoing species carry $h_j(T_s)$ and incoming species carry their specified
  reservoir enthalpy. An LTE thermal film converts its wall heat by
  $q_r=q_s+H_r-H_s$, where $H_s=\sum_jJ_jh_j(T_s)$; hence its total energy is
  also $H_s-q_s$. Adiabatic and prescribed-heat conditions use donor enthalpy
  directly. No extra outgoing-gas heating sink is added (§9.5).
- **Relative-flux face** (a moving mesh under a correction). The relative-flux kernel
  (`RelativeFluxKernel`, `src/Kernels/relative_flux.jl`) evaluates the enthalpies at the face
  temperature reconstructed from the same upwind stencil as the face's concentrations (the
  upwind cell's value plus its smooth van Albada slope times its distance to the face,
  §11.6.2), so an isothermal composition profile advected across the mesh stays isothermal.

The construction has four properties:

1. **Conservative.** Each face's enthalpy flux leaves one cell and enters the next, so the
   column's sensible enthalpy changes only through the boundary faces and the sources.
2. **Exact for temperature-dependent $c_p$.** The enthalpies are the exact integrals of the
   heat-capacity laws (§5.4.3); no heat capacity is evaluated at an intermediate temperature.
3. **A uniform temperature stays at rest.** On an isothermal field $T_f = T_i$ on every face,
   so the bracket $h_j(T_f) - h_j(T_i)$ of (7.11) vanishes identically, and the added
   conduction with it, whatever the mass fluxes. This is tested on a stretched mesh with two
   gases, one with a heat capacity linear in $T$, and non-zero fluxes of both under both
   transport laws: the temperature rates vanish to round-off in both energy forms, the
   inventory form's read through the partial derivatives of its extended caloric relation
   (`test/kernels/test_gas_transport.jl`, "gas enthalpy at a uniform temperature: no
   transport heating").
4. **No temperature extremum from conduction and gas transport.** Per unit area the face
   moves heat into the owner's temperature row at $(k_f+D_f-a_o)(T_n-T_o)/(d_o+d_n)$ and into
   the neighbour's at $(k_f+D_f-a_n)(T_o-T_n)/(d_o+d_n)$, conduction and gas transport
   together; $D_f$ keeps both coefficients nonnegative, so a cell at a temperature maximum
   is never heated across a face and a cell at a minimum never cooled, whatever the species
   fluxes, their directions and the compositions. On a mesh of more dimensions it holds
   in the two-point form of §7.1.3; elsewhere the cross part of the transmission flux
   reads the neighbours' gradients and is not monotone (§7.1.3, §7.9). The inventory form has the same rates
   where the partial derivatives of its extended caloric relation are the enthalpies and the
   heat capacity: every changing inventory at or above its mass scale $\delta_i$ and the
   capacity switch inactive (§5.4.3, §13.10.4). The property covers conduction and gas
   transport; the relative fluxes of a corrected moving mesh carry their own enthalpy
   (§11.6) and are not covered by it. Tested at a plateau edge in both flow directions,
   with counterflowing species, on unequal cells, across the knots of a tabulated heat
   capacity and over a solve (`test/kernels/test_gas_transport.jl`).

**Accuracy.** Where $a_o$ and $a_n$ do not exceed $k_f$, $D_f$ is zero and the flux is the
linear interpolation, second-order accurate. With constant heat capacities this is a cell
Péclet number $\mathrm{Pe}_f=(d_o+d_n)\lvert C\rvert/k_f$ up to 2 on equal half cells,
the distances $d_o$, $d_n$ taken along the face normal and $k_f$ formed from the
conductivities along it; with
temperature-dependent ones the secants decide, and counterflowing species whose heat
capacities vary differently can need $D_f>0$ even where $C$ vanishes at $T_f$. Where the gas flux dominates, $D_f$
grows with it, conduction no longer reaches the upstream cell across the face, and the face
is upwind: the gas arrives at the upstream cell's enthalpy, and the flux is first order there.
`face_peclet` evaluates $\mathrm{Pe}_f$ and $D_f/k_f$ on every mesh, and every solution on a
line saves them on each interior face as `sol.gas.peclet` and `sol.gas.numerical_diffusion`
(§9.11); a positive
`numerical_diffusion`, not $\mathrm{Pe}_f$, is what marks a face the mesh does not resolve.

**Derivatives.** The secant limit and the branch of $D_f$ read primal values, so every
derivative pass takes the branch the value selects. $D_f$ is continuous and its derivative
jumps where it becomes positive (with constant heat capacities, at a cell Péclet number of 2
on equal half cells; §17.7.6); at the secant limit it changes by about $c_p'\,\Delta T$
relative, a jump below rounding.
The dense and colored Jacobians agree with central differences on either side of that switch
and of a flow reversal (`test/kernels/test_gas_transport.jl`, "gas enthalpy derivatives across
a flow reversal and the upwind switch").

**Consistency.** On a line, let cell $i$ of thickness $\Delta z$ carry a uniform gas flux $F$
along $+z$ through its bottom face $L$ (where it is the neighbour, $s = -1$) and its top face
$R$ (where it is the owner, $s = +1$). With $T_{R,f} - T_i \approx \tfrac12\Delta z\,\partial_z T$
and $T_{L,f} - T_i \approx -\tfrac12\Delta z\,\partial_z T$, the gas part of the face sum of
(7.11) is

$$
-A\,F\bigl[h(T_{R,f}) - h(T_i)\bigr] + A\,F\bigl[h(T_{L,f}) - h(T_i)\bigr]
\;\approx\; -A\,\Delta z\,F\,c_p\,\frac{\partial T}{\partial z}
\;=\; -V_i\,c_p\,F\,\frac{\partial T}{\partial z},
$$

the cell integral of $-c_{p,g}\mathbf J_g\cdot\nabla T$ in (7.6). On a uniform mesh the
interpolation (7.14) is the central one; on a stretched mesh its distance weighting keeps it
exact for a linear temperature field. A face with $D_f>0$ adds the conduction
$D_f\,\partial_zT$ to this, the first-order error of an unresolved front.

### 7.4.3 Boundary carried energy

Outward species carry surface enthalpy and inward species carry their
specified reservoir enthalpy. An LTE wall heat film is converted to the
reservoir control surface by $q_r=q_s+H_r-H_s$, giving
$E_{out}=H_r-q_r=H_s-q_s$. Without a thermal film, prescribed heat and donor
enthalpy enter directly. This includes adiabatic ingress. The complete signed
balance, stream-temperature consistency and supported blowing domains are
specified in §9.5. Adding an independent heating term to this balance would
count incoming energy twice.

---

## 7.5 Reaction-Heat and Radiation Sources

### 7.5.1 Reaction heat $Q_{\text{rxn}}$ and its sign

The volumetric reaction-heat source is

$$
\boxed{\;
Q_{\text{rxn},i} \;=\; -\sum_r h_r\,r_r
\;}
\qquad [\text{W}\,\text{m}^{-3}]
\tag{7.15}
$$

where $r_r$ is the rate of reaction $r$ (units $\text{kg}\,\text{m}^{-3}\text{s}^{-1}$; §6)
and $h_r$ is its heat of reaction per unit mass of the reactant (units
$\text{J}\,\text{kg}^{-1}$), quoted at the local temperature. The **internal storage sign
convention** (§2, overload note H1) is

- $h_r > 0$ **endothermic** (the reaction *absorbs* heat). Then $Q_{\text{rxn}}<0$: the cell
  **cools**.
- $h_r < 0$ **exothermic** (the reaction *releases* heat). Then $Q_{\text{rxn}}>0$: the cell
  **heats**.

The leading minus sign in (7.15) converts the enthalpy-of-reaction convention into the
heat-source convention. This sign is the most error-prone in the whole assembly, so it is
worth stating precisely against the implementation: the accumulator computes
`Q -= heats[i] * rates[i]` — i.e. $Q=-\sum_r h_r r_r$ — with rates $r_r\ge 0$ for forward
reactions, so an exothermic reaction ($h_r<0$) produces $Q>0$.

> **Caution on external conventions.** ThermaKin publishes $h>0=$ *exothermic*, the opposite
> of the internal storage convention here; Gpyro V2 and FDS use the same sign as Pyrolysis.jl
> ($h>0$ endothermic, §6.10). With ThermaKin's published $h$ one would write
> $Q_{\text{rxn}}=+\sum h r$; Pyrolysis.jl stores $h$ with $h>0=$ endothermic and forms
> $Q_{\text{rxn}}=-\sum h r$, so a user porting a ThermaKin heat of reaction must flip its
> sign (§6.10.1).

> **Implementation note.** `reaction_heat_source(rates, heats)` in `src/Physics/kinetics.jl`
> performs the negated sum. The reaction kernel (`ReactionKernel`, `src/Kernels/reactions.jl`)
> evaluates the rates and heats of every cell with `evaluate_reactions!` (§6) at the cell's
> signed concentrations and trial temperature, with the material's depletion limiter, and adds
> $Q_{\text{rxn},i}V_i$ to the cell's energy source and $\omega_{j,i}V_i$ to its mass sources
> (§6.1.2).

### 7.5.2 Radiation source $Q_{\text{rad}}$ (dispatch only)

The radiative source depends on the radiation model of the solve (`radiation_model`):

- **`SURFACE_ABSORPTION`**: no volumetric source. The absorbed flux
  $a\,q_{\text{inc}}$ of a `RadiativeFluxBC` is applied through the surface energy balance of
  its face (§12.3.5), not as a volumetric deposit (opaque surface: the absorbed power raises
  $T_s$ directly).
- **`RADIATIVE_TRANSFER`**: every cell absorbs and emits. The two hemispherical fluxes
  $I^\pm_f$ of every face, and the beams of a collimated or cone heater, are algebraic
  unknowns of the state whose rows are the exact transfer across each live cell (8.5). The
  radiative transfer kernel (`RadiativeTransferKernel`,
  `src/Kernels/radiative_transfer.jl`) adds to each live cell's energy source what enters
  through its two faces less what leaves, $S^{\text{rad}}_i$ of (8.6) [W], and the radiative
  members of the boundary conditions contribute zero to the surface balance.

The full derivation of each model — the two-stream equations, the exact cell integration,
the rows and their boundaries, the energy-equation coupling and the mesh criterion — is the
subject of **§8 (Thermal Radiation)**. For the purposes of the energy assembly here, the
radiative source is part of the cell's energy source $S_{E,i}$ in (7.8).

---

## 7.6 The Residual Sequence

The complete right-hand side is assembled by `residual!(du, u, def, t, ws)`
(`src/Assembly/residual.jl`) in a **fixed order**. The ordering is not arbitrary: several
steps consume results produced by earlier ones, and getting the order wrong would break the
surface energy balance, the enthalpy the gas carries out, or the mesh closure. One function
serves every configuration: the physics options are type parameters of the definition (the
kernel tuple, the gas transport, the closure), so the steps that do not apply are absent
rather than skipped (§15.2). The sequence is:

1. **The state mapping** (`derive!`, §5.13, §13): the only reader of the state vector. It
   produces the masses, volumes, concentrations and positive parts, the temperatures (the
   stored temperature, or the inversion of the enthalpy inventory) and their trial clamp, the
   heat-capacity sum and the sensible enthalpies, the cell properties, and the pore-gas
   properties the gas transport needs; on a moving mesh, the geometry from the node positions,
   and the material's frames at the faces where they are convected with it (§7.1.3).
2. **The node corrections** (`correction!`): zero without a correction, the node
   velocities themselves under a prescribed mesh velocity, the solid being at rest
   (§11.7.7), and the relaxed
   equidistribution of each layer under the equidistribution correction (§11.7). Where a
   closure moves a mesh of more dimensions the step forms the node velocities from the
   cells' multipliers (§11.3.5).
3. **Reset** (`reset!`): every face flux and cell source of the contributions is zeroed.
4. **The kernels**, in assembler order (`_kernels`, `src/Integration/setup.jl`), each adding
   its face fluxes and cell sources:
   1. the **reactions** and the **phase changes** (if the material has any): the mass
      sources $\omega_{j,i}V_i$ and the heats $Q_{\text{rxn},i}V_i$ and
      $Q_{\text{pc},i}V_i$ (§7.5.1, §6);
   2. the **gas transport** (if gas can move): the interior gas mass fluxes, the enthalpy
      they carry at the face temperature (7.14) and the face's added conduction (§9,
      §7.4.2); under the material's frames it first writes every live cell's transport
      coefficients and conductivity along the three axes (`axis_transport`), from which it
      forms each face's coefficients along the normal (§9.6);
   3. the **radiative transfer** (`RADIATIVE_TRANSFER`): the residuals of the radiation
      rows and every cell's radiative source (§7.5.2, §8);
   4. **conduction**: the interior conductive fluxes (7.1) (and, in more dimensions, the
      cells' least-squares gradients off the two-point form, and under the material's
      frames the cells' conductivities along the axes, `axis_conductivity`, §7.1.3);
   5. the **thermal boundary**: the surface energy balance of every live boundary face, its
      conducted flux and the enthalpy its outward mass fluxes carry at $T_s$; on a tag that
      exchanges gas the balance is solved together with the face's gas exchange, whose
      outward mass fluxes it writes (§7.4.3, §9.4, §12);
   6. under a correction, the **relative fluxes**: every component's mass flux at the
      relative velocity, the enthalpy it carries, and the conversion-history pair (§11.6).
5. **The mesh closure** (`closure_rows!`, on a moving mesh): the cell strain rates
   $\theta_i$ from the reaction mass sources (`volume_change_rate` at the trial temperature),
   the history sources under a variable cross section, and the residuals of the velocity rows
   or of the multipliers' (§10, §11.3).
6. **The external sources** (`add_sources!`): a manufactured mass source, for verification.
7. **The row assembly** (`assemble_rows!`): the scatter (7.4) of every face flux, the mass
   rows (7.12), the energy row (7.9) or (7.10), the radiation, motion, history and
   cross-section rows, and last the dead rows of deactivated cells, which become identity rows
   (zero derivative on a differential row, the unknown itself on an algebraic one, §14.3.1).
   It is the only writer of `du`.

### 7.6.1 The ordering dependency graph

The dependencies that *fix* the order are:

1. **State mapping → everything.** Every kernel reads only the derived state (and the
   contributions of the kernels before it), never the state vector, so the mapping runs first
   and once.
2. **Corrections → kernels.** The relative-flux kernel reads the node corrections.
3. **Gas exchange within the thermal boundary.** The surface balance of a boundary face
   reads the face's outward mass fluxes, which feed the blowing models of its convective
   conditions, and the face's energy flux carries the sensible enthalpy of those fluxes at
   the solved $T_s$ (§7.4.3). The thermal boundary kernel writes those fluxes itself,
   solving a gas-exchanging face's species and energy balances together (§12.2.1), or
   writing a prescribed `MassFluxBC` before its balance; the gas transport writes the
   interior faces alone.
4. **Thermal boundary → relative fluxes.** The blowing models must see the gas-transport
   fluxes of the face alone, not the relative fluxes of the mesh motion (§7.4.3).
5. **Conduction → thermal boundary** (more dimensions). The boundary kernel, its
   gas-exchanging faces included, reads the least-squares cell gradients the conduction
   kernel computes, for the cross part of the boundary flux, and under the material's
   frames the cells' conductivities along the axes (§7.1.3). In the two-point form it reads
   the conductivities along the axes alone: no cell has a gradient there.
6. **Reactions → closure.** The strain rates are the reactions' alone, read from the mass
   sources the reaction kernel wrote; a manufactured mass source, added after the closure,
   does not move the mesh.
7. **Assembly last.** It is the only writer of the derivative, so every kernel only adds to
   the contributions.

The residual as a function of the whole state — the algebraic rows, the mass matrix and the
integration — is described in §15 (Temporal Integration, the DAE, and the Colored Jacobian),
and the mesh closure and corrections in §11 (The ALE Framework).

---

## 7.7 Buffers and Element Types

### 7.7.1 The contributions

The kernels write into a pre-allocated buffer of contributions (`Contributions{NC,T}`,
`src/Kernels/contributions.jl`), which the row assembly reads. Its fields:

| field | shape | meaning | units |
|---|---|---|---|
| `F_mass` | $N_C\times n_{\text{faces}}$ | mass flux of every component per unit face area along the face normal | $\text{kg}\,\text{m}^{-2}\text{s}^{-1}$ |
| `F_energy` | $n_{\text{faces}}$ | energy flux per unit face area along the normal: conduction and the enthalpy carried by the mass fluxes | $\text{W}\,\text{m}^{-2}$ |
| `S_mass` | $N_C\times n_{\text{cells}}$ | reaction mass source of every component, $\omega_{j,i}V_i$ | $\text{kg}\,\text{s}^{-1}$ |
| `S_energy` | $n_{\text{cells}}$ | cell energy source: reaction heat and the radiative source, without the formation term | W |
| $\theta$ | $n_{\text{cells}}$ | cell strain rate (mesh closure) | $\text{s}^{-1}$ |
| `M_flux` | $N_C\times n_{\text{cells}}$ | face-flux part of every mass rate, $\dot M_{j,i}$ (7.4), filled by the assembler | $\text{kg}\,\text{s}^{-1}$ |
| `T_face` | $n_{\text{faces}}$ | face temperatures; on a boundary face the surface temperature of its energy balance | K |
| `r_radiation` | $N_{\text{rad}}\times n_{\text{faces}}$ | residuals of the radiation rows (`RADIATIVE_TRANSFER`) | $\text{W}\,\text{m}^{-2}$ |
| `r_velocity` | $D\cdot n_{\text{nodes}}$ | residuals of the node-velocity rows (moving mesh) | those of the rows (§11.3) |
| `r_multiplier` | $n_{\text{cells}}$ | residuals of the closure multipliers (the column and the potential closure, more dimensions) | those of the rows (§11.3.5) |
| `F_carried`, `S_carried` | $2\times n_{\text{faces}}$, $2\times n_{\text{cells}}$ | flux and source of the conversion-history pair (variable cross section) | $\text{kg}\,\text{m}^{-2}\text{s}^{-1}$, $\text{kg}\,\text{s}^{-1}$ |
| `gradient` | $D\times n_{\text{cells}}$ | least-squares cell temperature gradients (more dimensions; unwritten and unread in the two-point form) | $\text{K}\,\text{m}^{-1}$ |
| `axis_conductivity` | $3\times n_{\text{cells}}$, or no rows | unfloored conductivity of every cell along each material axis, written by conduction and read by the thermal boundary where they hold the material's frames | $\text{W}\,\text{m}^{-1}\text{K}^{-1}$ |
| `axis_transport` | $3(N_g+3)\times n_{\text{cells}}$, or no rows | per axis the wall coefficient of each of the $N_g$ gases, the molecular resistance, the Darcy mobility and the unfloored conductivity of every cell, written and read by the gas transport where it holds the material's frames (`transport_rows`) | those of the coefficients |
| `rates`, `heats`, `species` | $N_R$, $N_R$, $N_C$ | per-cell scratch of the reaction kernel | $\text{kg}\,\text{m}^{-3}\text{s}^{-1}$, $\text{J}\,\text{kg}^{-1}$, $\text{kg}\,\text{m}^{-3}\text{s}^{-1}$ |

The cell properties the kernels read are the fields of the derived state (§5.13.2).

### 7.7.2 The workspace and the element type

The derived state and the contributions are held in the workspace (`ResidualWorkspace`,
`src/Assembly/definition.jl`) with `Float64` elements, together with a twin of both for every
dual-number element type at which automatic differentiation evaluates the residual, built on
first use and selected by the element type of the state (`buffers`). In ordinary
integration the residual runs in the `Float64` buffers; the colored Jacobian (§15) evaluates
it on dual numbers in their twins, and the dense forward-mode Jacobian that serves as the test
reference does the same. Because every flux, source, property and geometric quantity of an
evaluation is held at the state's element type, the entire assembly propagates dual
sensitivities without a single conversion.

The buffers keep a fixed size for the whole solve: a deactivated cell keeps its slot and is
masked (its rows become identity rows, and the kernels skip every face beyond the live cells),
so no buffer is resized (§14.3.1). After warm-up a residual evaluation allocates nothing
(`test/assembly/test_residual_jacobian.jl` and `test/kernels/test_gas_transport.jl` assert
`@allocated residual!(du, u0, def, 0.0, ws) == 0`). The compile-time unrolling over the
component tuple — the `@generated` mixing sums and reaction evaluation, the recursive
heat-capacity sum — is what makes this type stability achievable over a heterogeneous
component tuple: the phase branches are resolved at code generation, so there is no runtime
tuple indexing (which would allocate) and the compiler specializes each arithmetic line to the
concrete element type.

---

## 7.8 Comparison with reference solvers

The same heating history and reaction scheme can produce different
temperatures if the solvers store different sensible heat or account for
gas-carried energy differently. All four formulations include conduction,
reaction heat and radiative exchange; their storage inventory and gas-energy
terms must be matched before their temperature balances can be compared.
This comparison uses the 1D configurations in §1.6.5, with a common gas and
solid temperature where pore gas is resolved.

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Energy state | temperature or sensible-enthalpy inventory | element temperature | condensed sensible enthalpy | solid temperature |
| Pore-gas heat storage | included | included | optional with `FULL_QSG` in equilibrium | no pore-gas inventory |
| Gas energy transport | conservative carried enthalpy | gas temperature-advection term | exchange depends on selected option | release and external gas/solid enthalpy accounting |
| Match before comparing | energy state and gas-transport model | heat sign; deformation and re-radiation terms; 1D configuration | exchange option, reaction-heat basis and boundary exchange | gas/solid enthalpy accounting; a gas-removal path in ours |

### 7.8.1 ThermaKin2Ds

TK Eq. 17 stores $\sum_j\xi_jc_j$ and contains
$-\sum_g c_g\mathbf J_g\cdot\nabla T$. These terms correspond to our
1D temperature balance after the conservative face enthalpy flux and species
balance are combined. The reaction-heat sign must be converted. TK also
includes its own deformation and absorption-weighted re-radiation terms;
these must be matched separately (§§8.9, 10.11). Its 2D equation contains
transverse transport absent from a 1D Pyrolysis.jl solve.

### 7.8.2 Gpyro V2

V2 advances condensed sensible enthalpy and inverts it to temperature
(GP §6.8; [`SOLID_ENTHALPY_SOLVER`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_thermal.f90#L15-L117)).
For a 1D calculation in local thermal equilibrium, its default gas-to-solid
exchange retains gas temperature advection but omits gas storage and gas
conduction. `FULL_QSG` retains both omitted terms (GP Eq. 65;
[`GAS_SOLID_THERMAL_EXCHANGE`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_thermal.f90#L579-L713)).
Our gas heat storage alone therefore does not make the energy equations
identical. Reaction-heat basis (§6.10.2), transported enthalpy and boundary
exchange must also match.

V2 user guide §4.2 describes these exchange choices using `QSG_MODEL`.
That name is absent from the pinned input namelist, which instead exposes
`THERMAL_EQUILIBRIUM`, `SOLVE_GAS_ENERGY` and `FULL_QSG`
([input definitions](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_io.f90#L120-L137)). The comparisons
here use those implemented controls. The separate gas-energy equation in
GP Eq. 70 is not advanced by the
[V2 driver](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_pyro.f90#L123-L136), consistent with the
clarification in V2 user guide §4.5. A two-temperature calculation is
therefore outside this implementation comparison.

### 7.8.3 FDS

FDS's standard solid model assumes gas is transported instantly to the
surface (FDS solid-phase chapter, “Solid Fuels”). There is no pore-gas
inventory or resolved in-depth advective enthalpy flux. This does not mean
gas enthalpy is absent: `PYROLYSIS` evaluates reaction heat and the energy
needed to bring produced/consumed gas between solid and CFD-gas temperatures
(`Q_DOT_G_PPP`; FDS Appendix P). That accounting is not the same as storing
gas in Pyrolysis.jl with its transport switched off. The latter traps any
generated gas unless a separate removal mechanism is supplied.

### 7.8.4 Sources and numerical evidence

TK Eqs. 15–18 and §3 support the documented 1D energy correspondence.
GP Eqs. 61–70, §6.8 and V2 user guide §§4.2, 4.5 are checked against
the linked enthalpy and exchange routines. The FDS solid-phase chapter and
Appendix P are checked against the
[reaction and gas enthalpy accounting](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90#L3540-L3580).
Our energy and boundary-flux assembly are described in §§7.2–7.7 and 12.4.

Conduction-only checks cannot establish agreement of gas-carried energy or
reaction-heat conventions. The coupled cases in §18.6 apply to their stated
inputs and the comparison scope documented in §18.1.3.
User Guide §7.7 gives the energy conventions to check when porting a deck.

---

## 7.9 Limitations and Open Issues

The energy assembly inherits a small number of known limitations, drawn from the source notes
and discussed where relevant above:

1. **One temperature.** The pore gas is stored at the matrix temperature (§7.3.2); there is
   no two-temperature gas energy equation, so regimes where the gas does not equilibrate
   with the pore walls within a cell are outside the model (§3.9).

2. **One global radiation model.** The radiation model is chosen once for the whole domain;
   per-cell or temperature-dependent model switching is not supported (§8).

3. **Sensible-enthalpy datum, no pressure work.** The conserved inventory is the sensible
   enthalpy $\sum_j m_{j,i}h_j(T_i)$ on the $T_{\text{ref}}$ datum, with the reaction heat
   entering as a source at the local temperature (§7.3.1, §16.4); no formation enthalpies are
   carried, so a heat of reaction quoted at the $T_{\text{ref}}$ datum must be converted before
   use (§6.6.3). No pressure–volume work enters the energy row: the pore-gas pressure drives
   the Darcy flux (§9) and does no work on the matrix in the model.

4. **No bound preservation under turned anisotropy (more dimensions).** The flux (7.2a)
   with its least-squares gradients is linear and consistent but not monotone where the
   face tensors have cross terms, which a frame turned in the plane of the mesh or rings
   about a pith give (§7.1.3): on unit squares at unit volumetric heat capacity under a
   uniform frame turned in the plane, an interior cell's coefficients on the two diagonal
   neighbours across the cross coupling are $-K_{12}/2$ (along $(1,-1)$ for $K_{12}>0$), so
   a cell can heat above every neighbour. No limiter bounds the excursion; on a square held at
   two temperatures under the conductivities $(4,1,1)$ turned by 0° to 45°, the tests hold
   the steady temperatures within the held range to 0.5 % of it
   (`test/multid/test_conduction.jl`). A cell whose fit has a normalized determinant below
   $10^{-4}$ has a regularized gradient, not an exact one (§13.6.4).

These do not affect the correctness of the discrete update (7.9)–(7.12): the energy ledger of
§16 closes the discrete balance of either energy form, whatever the composition — to
round-off in the inventory form and at the integrator's order in the temperature form. They
bound the fidelity of the energy equation and are exposed, not hidden, through the
conservation ledgers and the audit of §16.
