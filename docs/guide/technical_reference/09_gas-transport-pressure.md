# 9. Gas-Phase Mass Transport and Pressure

A reacting solid does more than generate gas: it must also provide a route for
that gas to leave. Decomposition products accumulate in the pore space, raise
the local pressure, and move through the surrounding material toward an open
surface. Gas already present in the pores can be displaced, and gas from the
surroundings can enter. These processes determine when products escape and how
much sensible energy they carry with them. As the material chars, shrinks or
swells, both the available pore volume and the resistance to transport change.

Pyrolysis.jl describes this coupled process by storing the mass of each gas in
every cell that holds gas (a region may hold none, §12.8.4), calculating its
pressure from the available pore volume and
temperature, and using pressure differences to determine transport, on a line,
on fixed meshes of two and three dimensions and on meshes of two dimensions that move
under the column closure (§9.6). The
material selects one of two pore-transport laws. `LumpedTransfer()`, the
default, represents transfer through the matrix with a common effective
coefficient. `DustyGas(...)` resolves resistance from collisions with pore
walls and from interactions between gas species, using a common molecular
diffusivity. Both include Darcy flow driven by total pressure, use the same
pore state, and connect to the same external reservoir and film models.

This chapter follows that physical path: from gas stored inside the material,
through the transport laws and their material coefficients, to mass and energy
exchange at the surface. It then develops the finite-volume face equations,
their numerical evaluation, and the checks used to integrate and verify the
coupled system. The closing comparison (§9.12) explains how these choices
relate to the reference solvers.

![Bulk and intrinsic pore gas densities, wall and molecular friction, Darcy flow, skeleton motion, and continuous species exchange through an optional film to a complete reservoir state.](../../assets/figures/12_gas_transport.svg)

**Figure 12. Gas storage and transport through a reacting porous material
(schematic).** Gas occupies the void space within each bulk cell. Its motion
relative to the condensed skeleton is governed by the pore-transport law;
skeleton motion relative to the computational mesh contributes a separate ALE
flux. At an open boundary, the pore path connects to a complete external gas
state, optionally through a mass-transfer film.

## 9.1 From stored mass to pore pressure

### 9.1.1 Bulk concentration and pore volume

The species unknown in a cell is its mass $m_j$. Dividing by the current cell
volume $V$ gives the bulk concentration $\xi_j=m_j/V$ [kg/m³]. This convention
lets the same mass balance describe solids, liquids and gases, including on a
moving mesh. For a gas, however, the volume available to its molecules is only
the pore volume $\phi V$. Its density within that space is therefore larger
than its bulk concentration by a factor of $1/\phi$.

The condensed components determine the pore fraction:

$$
\phi=1-\sum_{j\in S\cup L}\frac{\xi_j}{\rho_{i,j}(T)},
\qquad
\rho_j^g=\frac{\xi_j}{\phi}.
$$

Here $S$, $L$ and $G$ denote the solid, liquid and gas component sets, and
$\rho_{i,j}$ is the intrinsic, or skeletal, density of a condensed component.
The ratio $\xi_j/\rho_{i,j}$ measures the fraction of the cell physically
occupied by that component. Gas components occupy the remaining pore space;
they do not subtract a second volume from it. The distinction between skeletal
and bulk component density is developed in §5.

### 9.1.2 The pressure closure

The pore gas is ideal and shares the local temperature $T$ with the condensed
material. Its **equation of state (EOS)** is the relation that determines
pressure from gas mass, temperature and available pore volume. Applying the
ideal-gas law to each species gives

$$
p_j=\frac{\rho_j^gRT}{M_j}
   =\frac{\xi_jRT}{M_j\phi},
\qquad
P=\sum_{j\in G}p_j,
$$

where $M_j$ is molar mass and $R$ is the universal gas constant. Thus pressure
can rise because gas is produced, because the gas is heated, or because its
pore volume contracts. The factor $1/\phi$ matters especially in dense
materials: a small gas inventory can produce a substantial pressure when
confined to a small void volume.

Pressure is calculated from the evolving species masses, temperature and
geometry; it is not an additional time-integrated unknown. Gas storage is
nevertheless retained in full through the species balances. The same pressure
closure applies to a sealed material, even when no gas can move through it.
The shared implementation is `pore_state` in `src/Physics/pressure.jl`.

For a nonempty pore gas, mole and mass fractions are

$$
x_j=\frac{p_j}{P},
\qquad
Y_j=\frac{\rho_j^g}{\sum_{k\in G}\rho_k^g}.
$$

At vacuum, pressure and intrinsic gas densities are exactly zero, and the
reported fractions are zero. No background species is inserted. If the
intended initial state is air-filled material at atmospheric pressure, that
air must be included among the gas components and initialized accordingly.
For prescribed initial partial pressures, the required bulk concentrations
follow directly from $\xi_j=p_jM_j\phi/(RT)$.

### 9.1.3 Fluxes, reference frame and assumptions

Throughout this chapter, $J_j$ is the mass flux [kg/(m² s)] of species $j$
relative to the condensed skeleton, and $n_j=J_j/M_j$ is its molar flux
[mol/(m² s)]. Both are measured per unit **bulk face area**. Interior fluxes
are positive along the face normal from owner to neighbour; boundary fluxes
are positive outward (§2).

The reference frame matters when the material moves. With skeleton velocity
$v_s$ and mesh velocity $w$, the species flux relative to the mesh contains
both $J_j$ and the separate contribution $\xi_j(v_s-w)$. On a mesh that follows
the skeleton exactly, only $J_j$ crosses the moving cell faces. Chapter 11
derives this ALE contribution; the pore laws below describe the relative
motion of gas through the skeleton.

The model assumes **local thermal equilibrium (LTE)**: pore gas and condensed
material have the same temperature at each location. It does not include
separate gas temperatures, Soret diffusion, thermal transpiration, gravity
or additional barodiffusion corrections. Its
driving potentials are partial and total pressure: uniform partial pressures
produce zero pore transport even if temperature and porosity vary. That
property describes the specified pressure-potential model, rather than a
thermal-diffusion law.

## 9.2 Two descriptions of pore transport

Both material models combine transfer through the pores with bulk Darcy flow.
It is useful to write their shared structure first:

$$
J_j=M_j n_j^D+\rho_j^g v_D,
\qquad
v_D=-\frac{\kappa}{\mu}\nabla P.
$$

The constitutive choice determines $n_j^D$. The second term advects every gas
species with the same Darcy velocity $v_D$, using permeability $\kappa$ [m²]
and the material's `gas_viscosity`, $\mu(T)$ [Pa s]. Darcy velocity is
superficial: it is volume flow per bulk area. Multiplying it by the intrinsic
pore density $\rho_j^g$ therefore gives mass flow per bulk area. Using the
bulk concentration $\xi_j$ in this term would miss the factor $1/\phi$.

A permeability given per material axis (§4.4.11) makes the Darcy velocity on a mesh of
more dimensions

$$
\mathbf v_D=-\frac1\mu\sum_{a=1}^{3}\kappa_a\,\hat{\mathbf e}_a(\hat{\mathbf e}_a\cdot\nabla P),
$$

$\kappa_a$ the mixture's permeability along material axis $a$ and $\hat{\mathbf e}_a$ that
axis at the position (the problem's orientation, §7.1.3): a tensor permeability whose
principal axes are the material's, as the conductivity of §7.1.1 is. A line takes the
entry along its own axis.

### 9.2.1 Lumped transfer

`LumpedTransfer()` uses a single superficial transfer coefficient $\Lambda$
[m²/s] for all gas species:

$$
\boxed{
J_j=-\frac{\Lambda M_j}{RT}\nabla p_j
    +\rho_j^g v_D.
}
$$

The first term moves a species down its own partial-pressure gradient. The
second moves the mixture down the total-pressure gradient. These drives can
reinforce or oppose one another; equal total pressures do not imply zero
species exchange when the compositions differ. A transfer coefficient given per
material axis is a tensor in the same way: on a mesh of more dimensions the first term
is $-\frac{M_j}{RT}\sum_a\lambda_a\,\hat{\mathbf e}_a(\hat{\mathbf e}_a\cdot\nabla p_j)$,
one tensor shared by every gas.

The connection to concentration diffusion follows by substituting the pore
equation of state:

$$
J_j^D=-\frac{\Lambda}{T}\nabla\!\left(\frac{\xi_jT}{\phi}\right).
$$

At constant temperature and porosity this reduces to
$J_j^D=-(\Lambda/\phi)\nabla\xi_j$. Thus the diffusion coefficient for **bulk
concentration** is $\Lambda/\phi$, an important distinction when choosing
coefficients or comparing with a diffusion benchmark. When temperature or
porosity varies, the full partial-pressure potential must be retained.

The effective $\Lambda$ comes from the condensed components' $\lambda$ properties
(§9.3). It is shared by the gases, so this closure does not resolve
species-dependent wall resistance. Either $\Lambda$ or $\kappa$ may be
exactly zero: zero permeability removes Darcy flow, while zero transfer
coefficient removes the partial-pressure transfer term. Both zero gives a
closed pore path.

Writing $p_j=x_jP$ separates the two roles of $\Lambda$ in the molar flux
$n_j=J_j/M_j$:

$$
n_j=-\frac{x_j}{RT}\left(\Lambda+\frac{\kappa P}{\mu}\right)\nabla P
    -\frac{\Lambda P}{RT}\nabla x_j.
$$

The first term is Darcy flow with a Klinkenberg slip correction, an apparent
permeability $\kappa(1+b/P)$ with $b=\mu\Lambda/\kappa$. The second is equimolar
diffusion with diffusivity $\Lambda$. One coefficient therefore stands for
both. Where the flow-limiting openings are sub-micron, $\Lambda$ is the
Knudsen coefficient, $\Lambda=\kappa b/\mu$; the measured $b$ of spruce is
0.5–1.1 bar (Ai et al. 2017). Where the pores are large, $\Lambda$ is the
effective molecular diffusivity $(\phi/\tau)D_m$. The Bosanquet sum
$1/\Lambda=\tau/(\phi D_m)+1/K$, with $D_m$ and the Knudsen coefficient $K$ as
in §9.2.2, joins the two limits.

With $\kappa=0$ only the partial-pressure term remains. Each species then
relaxes its own partial pressure, the product gas does not displace the
resident gas, and the pressure needed to carry a given release scales as
$1/\Lambda$. That pressure is a transfer potential, and the pore composition
is meaningful only with $\kappa>0$.

**Wet wood.** Across the grain moisture crosses the cell walls as bound water, in
series with the vapour in the lumens (Siau 1984, ch. 6). Under the phase change of §6.7
the water and its vapour stay near sorption equilibrium, so a moisture diffusion
coefficient $D_X$ carries the same flux as a vapour transfer coefficient
$\Lambda_{\text{eq}} = \xi_{\mathcal S}\,D_X\,(\partial X/\partial a)/\rho_{v,\text{sat}}$.
With the slope of `CAST_SPRUCE`, the measured sizes are, in $10^{-6}$ m²·s⁻¹:

| source | 5 % | 10 % | 12 % | 15 % | 18 % |
|:---|:---|:---|:---|:---|:---|
| Siau's model (his eqs 6.14, 6.22), specific gravity 0.5, 25–120 °C | 0.05–0.09 | 0.17–0.23 | – | 0.56–0.87 | – |
| Choong 1965, western fir, 40–60 °C (Keey et al. 2000) | 0.07 | – | – | 1.0–1.3 | – |
| Biggerstaff 1965, eastern hemlock, 50 and 120 °C (Keey et al. 2000) | – | – | 0.6–0.7 | 1.1 | 1.6–1.9 |
| Stamm and Nelson 1961, loblolly pine, 50–120 °C (Keey et al. 2000) | – | – | 0.6–1.2 | 1.0–2.2 | – |

The last two are single coefficients fitted to drying from near fibre saturation and
set against a moisture content by assignment. The coefficient hardly changes with
temperature and rises about thirtyfold from 5 to 18 % moisture, and Siau notes that his
equations tend to give low values for drying. The transfer coefficient $\lambda$ of the
virgin wood in a wet deck stands for this flux, as a constant: $5\times10^{-7}$ m²·s⁻¹
suits about 10–12 % moisture and is two to four times low at 15–20 %. Along the grain
the coefficient is 50–100 times larger at 5 % and 2–4 times larger at 30 % (Siau 1984),
so the end grain of a small block vents more than its one-dimensional path across the
grain does, a path that a section of two dimensions with $\lambda$ given per material axis carries
(§9.6). The LEMTA blocks dried along the grain lose the measured water at ten times
the across-grain coefficient, Siau's ratio near 20 % moisture, and fall short at the
across-grain value by as much as the blocks dried across it (§18.6.3); the drying is set
by $\lambda$ in both directions, not by the permeability. A
vapour-pressure gradient is also not quite the driving force of bound water: in sealed
specimens under a temperature gradient the steady state keeps a higher vapour pressure
on the warm side (Siau 1984), so this form overstates the hot-to-cold flux there. A
coefficient that rises with the moisture content would be a property law on this
transport.

### 9.2.2 Dusty-gas friction

`DustyGas(...)` distinguishes collisions of molecules with pore walls from
interactions between gas species. Wall resistance depends on molecular mass,
so light and heavy gases can move differently through the same pore geometry.
Molecular friction couples their fluxes. The implemented model uses one
common molecular diffusivity, rather than a separate binary diffusivity for
every species pair.

The required reference data are positive `D_ref`, `T_ref` and `P_ref`, together
with `tortuosity ≥ 1` and a pore-diameter prescription. With tortuosity $\tau$
and pore diameter $d_p$, the molecular diffusivity and superficial Knudsen
coefficients are

$$
D_m=D_{\mathrm{ref}}
    \left(\frac{T}{T_{\mathrm{ref}}}\right)^{7/4}
    \frac{P_{\mathrm{ref}}}{P},
\qquad
K_j=\frac{\phi d_p}{3\tau}
    \sqrt{\frac{8RT}{\pi M_j}}.
$$

Both have units m²/s. The factor $\phi/\tau$ accounts for pore availability
and tortuosity in the superficial transport coefficients. To write the
molecular resistance without dividing by pressure near vacuum, define

$$
\eta=\frac{\tau}{\phi D_{\mathrm{ref}}P_{\mathrm{ref}}}
     \left(\frac{T_{\mathrm{ref}}}{T}\right)^{7/4},
\qquad
\eta P=\frac{\tau}{\phi D_m}.
$$

The implementation calls this pressure-independent resistance factor `t`;
$\eta$ is used here to distinguish it from time. With
$g_j=-\nabla p_j/(RT)$, the wall/molecular molar flux satisfies

$$
\boxed{
\left(K_j^{-1}+\eta P\right)n_j^D
-\eta p_j\sum_{k\in G}n_k^D=g_j.
}
$$

The first contribution is resistance to motion through the stationary pore
walls. The molecular terms describe coupling to the other species. For a
single gas, $p_j=P$ and these molecular terms cancel exactly, leaving
$n^D=Kg$. If a wall coefficient is zero, that species' wall/molecular channel
is closed in the limiting law. These limits are evaluated without imposing a
minimum composition or opening a zero coefficient artificially.

Darcy advection is then added as in the shared flux equation. In both models,
it is this **total species flux** that must remain continuous along a path,
including across a change in material. The way that requirement determines a
face state is developed in §9.6.

A permeability given per material axis reaches the dusty-gas law twice. Its Darcy
mobility is per axis as in §9.2, and where the pore diameter is the capillary one of
§9.3.2 that diameter is formed along each axis from that axis's mixed permeability, so the
wall coefficients $K_j$ differ between the axes as $\sqrt{\kappa_a}$; an explicit pore
diameter gives the same $K_j$ along every axis. The resistance factor $\eta$, of the
scalar tortuosity and porosity, is the same along every axis. On a mesh of more
dimensions each face reads every coefficient along its normal (§9.6).

## 9.3 Transport properties as the material changes

### 9.3.1 Coefficients of the condensed matrix

During pyrolysis, virgin material can be replaced by char, liquid or void.
The transport coefficients must follow the condensed matrix that remains.
The transport matrix $\mathcal T$ is every solid component plus each liquid
that declares a transfer coefficient $\lambda$ or a permeability that is not
identically zero (`participates_in_transport`). For each of its components,
define the bulk occupancy and the normalized matrix weights by

$$
q_j=\frac{\xi_j}{\rho_{b,j}(T)},
\qquad
q=\sum_{j\in\mathcal T}q_j,
\qquad
w_j=\frac{q_j}{q}\quad(q>0).
$$

Here $\rho_{b,j}$ is the component's bulk density. These weights describe
participation in the transport matrix; they serve a different purpose from
the skeletal occupancies that determine $\phi$ in §9.1. A liquid outside
$\mathcal T$ has zero matrix weight but still occupies physical volume. Gas
components have zero matrix weight and carry neither $\lambda$ nor $\kappa$.

For every component of $\mathcal T$, the lumped model requires explicit
$\lambda$ data; $\kappa$ defaults to zero. Both may be given per material axis
(`PerAxis`, §4.4.11), and the column then uses their entries along its line's axis.
Membership in $\mathcal T$ follows those entries: a liquid whose permeability is zero
along the line's axis and positive across it, with no $\lambda$, takes no part in the
transport of a column along that axis and does in one across it. On a mesh of more
dimensions under the material's frame (§7.1.3), the coefficients along each axis are mixed
with the membership and the weights of the material along that axis, so such a liquid takes
part in the transport along the axes where its permeability is positive and not along the
others, and a face reads the results along its normal (§9.6). In wet wood the virgin component's
$\lambda$ stands for the bound-water diffusion along the column, across the grain or along
it, with the measured sizes
of §9.2.1; the char's is its own. For either coefficient $a_j$, the mixture
rules are

$$
a_{\parallel}=\sum_jw_ja_j,
\qquad
a_{\mathrm{series}}=\left(\sum_j\frac{w_j}{a_j}\right)^{-1},
\qquad
a_{\mathrm{weighted}}=\beta a_{\parallel}
                     +(1-\beta)a_{\mathrm{series}}.
$$

These correspond to `PARALLEL`, `SERIES` and `WEIGHTED`. A positive-weight
constituent with zero coefficient closes the series channel exactly. This
represents a barrier in series with the other constituents. If that barrier
can disappear completely, the exact series law can jump when its weight
reaches zero; setup checks reachable changes in the participating components
and rejects unsupported paths. `CARMAN_KOZENY` provides a separate
porosity-based permeability closure (§5.7).

None of these rules is derived for a matrix in transition. With three or more
decades between the permeability of virgin wood and of its char, the rule and
its $\beta$ set $\kappa$ at intermediate conversion and are fitted quantities.

The component values are effective as well. Softwood measured intact across
the grain has $\kappa=5\times10^{-20}$–$2.5\times10^{-14}$ m², some four decades
below its value along the grain (Comstock 1970). A burning specimen also vents
through drying checks, through cracks, and through the longitudinal component
that any slope of grain gives a face. The one model found that was set against
pressures measured in burning spruce kept its virgin value, $0.9\times10^{-16}$
m², near laboratory measurements across the grain ($1.2$–$2.2\times10^{-16}$ m²
for pine and spruce, Tveit 1966) and fitted only the rise toward char, a factor
$e^{11}\approx6\times10^{4}$ that stands for cracks as well as pore growth
(Fredlund 1988). Other laboratories put transverse spruce up to three decades
lower (Comstock 1970). A pore pressure computed from tabulated
or assumed permeabilities is therefore a calibrated quantity (§9.4.3).

### 9.3.2 Pore geometry for the dusty-gas model

The dusty-gas model can take an explicit `pore_diameter` law, independent of
permeability. Alternatively, it infers an effective capillary diameter from
the mixed matrix permeability:

$$
d_p=\sqrt{\frac{32\tau\kappa_{\mathrm{eff}}}{\phi}}.
$$

The permeability is mixed first and the diameter is calculated from that
result. Averaging component diameters would define a different constitutive
law. This geometry then supplies the $K_j$ values in §9.2.2.

The square root has an unbounded derivative at zero permeability. The exact
capillary closure is therefore supported for paths that stay positive or
remain identically closed. A path that crosses zero requires an explicit
diameter or positive `capillary_regularization=ε`, which uses

$$
d_p=\sqrt{\frac{32\tau}{\phi}}\,
    \frac{\kappa_{\mathrm{eff}}}
         {\sqrt{\kappa_{\mathrm{eff}}+\varepsilon}}.
$$

This preserves an exactly closed channel at zero permeability, but changes
the physical closure near the scale $\varepsilon$ [m²]. Sensitivity to that
choice must be checked for the problem being modeled.

### 9.3.3 When the matrix disappears

A cell that remains in the computational domain after its modeled matrix
vanishes still needs a transport law. Its coefficients cannot be inferred
from normalized matrix weights once $q=0$. `LumpedEndpoint` supplies finite
transfer and permeability data for this limit; `DustyEndpoint` supplies pore
diameter, permeability and tortuosity. These are physical inputs, independent
of cell size.

The model blends to the endpoint over the declared `blend=(lo,hi)` interval.
The matrix weight is one for $q\geq hi$, zero for $q\leq lo$, and
$s^2(3-2s)$ in between, where $s=(q-lo)/(hi-lo)$. Lumped coefficients are
blended directly. For dusty gas, permeability, the geometric factor in $K_j$,
and the tortuosity factor in $\eta$ are blended with their endpoint values.

Endpoint data also declare `max_skeletal_occupancy`, the largest remaining
condensed volume fraction they support. This check matters because $q=0$
alone does not establish an empty pore path: a liquid outside the transport
matrix may still occupy space. A matrix that converts continuously never
leaves exactly nothing: where $q$ reaches $hi$ a single solid of porosity $\phi$ holds the
skeletal occupancy $(1-\phi)\,hi$, which the declared value must cover for the
endpoint to take over. Without an endpoint, the supported domain is $q\geq hi$.

The solve ends where a live cell reaches the end of its supported domain, at
the crossing, with return code `:Terminated` and outcome `:matrix_exhausted`
(no endpoint) or `:unsupported_endpoint_occupancy`. The crossing is a
root of the smallest margin over the live cells, inside the step at whose end
it has turned negative,

$$
\mu=\min_i\begin{cases}(q_i-hi)/hi & \text{without an endpoint,}\\
\max\big(q_i-hi,\;s_{\max}-s_i\big)/hi & \text{with one,}\end{cases}
$$

with $s_i$ the skeletal occupancy and $s_{\max}$ the endpoint's
`max_skeletal_occupancy`. On a line $q_i$ is read along the line's axis. On a mesh of
more dimensions under an orientation each axis mixes its coefficients over its own
members of $\mathcal T$ (§9.3.1), and a cell's term is the smallest of those read on the
material along the first axis and on the material along each other axis that has a
part in the mesh's directions at some face and whose membership differs from those
before it (`domain_materials`; an axis normal to the plane of a planar section carries a
weight of zero at every face, and its coefficients enter no flux): the domain ends where
it ends along any such axis, the solve's warning naming the cell with its occupancies
along that axis, and `setup` refuses a cell that holds gas and starts outside it along
any such axis (§4.4.11). $\mu$ is continuous in the state and negative
exactly where the domain has ended (§15.5.3). The domain's end is a property of
the material and its transport model that no tolerance moves, so it is located
rather than rejected, and the saved state lies on the inside of the root. The implementation of these mixture and
endpoint rules is in `src/Properties/gas_transport.jl`.

## 9.4 Exchange with the surroundings

### 9.4.1 A complete external gas state

Interior transport redistributes gas; boundary transport determines what
enters or leaves the specimen. An open boundary therefore needs an external
pressure, composition and incoming temperature. Pressure sets the mechanical
drive, composition sets the species available for exchange, and temperature
is the state of the incoming stream: on a face without a thermal film it is
the enthalpy the incoming gas carries; with one, the gas arrives at the
surface temperature and the film accounts for its heating (§9.5.1).

`GasReservoir` packages these data. For a material that tracks a gas named
`:air`, an atmospheric reservoir can be written as

```julia
reservoir = GasReservoir(P=101325.0, T=300.0, mole_fractions=(air=1.0,))
open_surface = AmbientGasBC(reservoir)
```

`AmbientGasBC` connects the adjacent pore half-cell to this reservoir through
the mass film of §9.4.2, by default the twin of the face's convective
condition. Pressure, temperature and composition may depend on time and,
given as `AtFace`, on the position of the face as well, a function $f(\mathbf x,t)$
of the face centre (§12.7.5). Every boundary tag takes its own mass condition, on a mesh
of more dimensions as on a line: an open side of a section is a reservoir face as the
exposed top is, and a reservoir whose pressure varies along a side holds its value at
each face's centre. Mole
fractions are named, nonnegative and must sum to one; unknown species with
nonzero fractions are rejected. An explicit vacuum,
`GasReservoir(P=0.0, T=300.0)`, may omit composition. Chapter 12 gives the
full boundary-condition setup.

The reservoir is the gas at the outer edge of the boundary layer, which is
the ambient only while nothing burns above the face. Under a diffusion flame
the gas at the surface is oxygen-free: 0.65 vol % or less was measured over
burning PMMA (McCoy and Stoliarov 2021), and the oxygen-free zone adjacent to
the surface coincides with the flame's dark zone (Korobeinichev et al. 2018).
A deck whose kinetics depend on oxygen should therefore give
`mole_fractions` as a function of time that removes the oxygen after
ignition; for inert kinetics the composition at the surface reaches nothing
the test measures.

The reservoir of a wet material names the vapour of its phase change (§6.7). At a
relative humidity $\mathrm{RH}$ its mole fraction is
$x_{v,\infty} = \mathrm{RH}\,p_{\text{sat}}(T_\infty)/P$; a deck that starts in
equilibrium with its surroundings takes $x_{v,\infty} = p_{\text{eq}}(X(0),T_\infty)/P$.
A reservoir that leaves the vapour out is a perfectly dry sink for it, and `setup` warns
about it.

### 9.4.2 The external mass-transfer film

A finite external resistance allows the gas composition at the specimen
surface to differ from the reservoir. The film is isobaric and has one
conductance $g=\rho D/\delta$ [kg/(m² s)] for every species, where $\delta$
is the film thickness. For outward total mass flux $m=\sum_jJ_j$, its
integrated law is

$$
J_j=Y_{j,s}m+g\,\beta(m/g)(Y_{j,s}-Y_{j,\infty}),
\qquad
\beta(B)=\frac{B}{e^B-1},\quad \beta(0)=1.
$$

The first term carries the surface composition with the bulk flow; the second
accounts for diffusion through the film, modified by that flow. At $m=0$ the
law reduces to $J_j=g(Y_{j,s}-Y_{j,\infty})$. The signed argument also covers
inward bulk flow. At zero conductance, the limiting law retains donor bulk
flow; at infinite conductance, the surface composition is fixed to the
reservoir. One conductance for every species is not a simplification but what
the total mass balance requires: $\sum_jJ_j=m$ follows from
$\sum_j(Y_{j,s}-Y_{j,\infty})=0$ only when the coefficient of the diffusive
term is the same for every species.

By default the film is the twin of the face's convective condition
(`AnalogyFilm`): the heat–mass transfer analogy gives
$g=h/(c_{p,\infty}\,\mathrm{Le}^{2/3})$, with $h$ the bare coefficient of the
`ConvectiveBC` on the same tag (summed over the convective members of a
combined condition), $c_{p,\infty}$ the mass-weighted heat capacity of the
reservoir gas at the film temperature $(T_s+T_\infty)/2$, and a Lewis number
of one unless given. For the cone decks this is $0.004$–$0.008$ kg/(m² s). A
face without a convective condition, or facing a vacuum, has no external film:
the reservoir is then in direct contact with the pore gas and the surface
composition is the reservoir's, which `film=nothing` also selects explicitly.
An explicit `MassTransferFilm(g)` overrides the analogy.

A face whose convective condition carries `PoolingFilm` (§12.3.3) states its
own gas exchange, and its default film is that model's. The film is written in
moles, since in an ideal gas at one temperature and pressure it is the molar
concentration times the binary diffusivity, $cD$, that does not depend on
composition (Taylor and Krishna 1993):

$$
n_j=x_{j,s}\,n_t+\frac{g_{\psi}}{M_\infty}\,\beta\!\left(\frac{M_\infty n_t}{g_{\psi}}\right)(x_{j,s}-x_{j,\infty}),
\qquad
g_{\psi}=\psi\,\mathcal{G}\,s_v^{\,n_D},
\qquad
J_j=M_jn_j,
$$

with $n_j$ the molar flux of species $j$, $n_t=\sum_jn_j$ the net molar
outflow, $x_j$ the mole fractions and $M_\infty$ the reservoir's molar mass.
The conductance is the model's: $\mathcal{G}$ for a gas with the free stream's
molar mass that diffuses as fast as heat, $s_v^{n_D}$ for the volatile's own
diffusivity, and the pooling factor $\psi$ of the solved surface composition,
the same $\psi$ the heat exchange applies. The surface Newton solves the
composition and $\psi$ together, and its Jacobian carries
$\partial\psi/\partial x_{j,s}$. One molar conductance is what the molar
balance $\sum_jn_j=n_t$ requires, as one mass conductance is for the
mass-fraction film; with the moles balanced, the mass fluxes $J_j=M_jn_j$ sum
to the outflow too. For one volatile with no net free-stream flux, $n_v=n_t$
gives $x_{v,s}=1-\exp(-M_\infty n_t/g_{\psi})$, the face-gas equation of
§12.3.3; nitrogen expelled from the pores, or diffusing in against the
outflow, is the same law at nonzero free-stream flux. With lumped `volatiles`
the film counts moles with the surrogate's molar mass for every gas component
other than the free stream, so it is the model's binary whatever molar masses
the material carries for pore transport; the surface partial pressures of the
pore path keep the material's.

The pooling film is exact for one volatile. Several volatiles with
diffusivities of their own would each need a conductance of their own, with
the free-stream species closing the balance, and species data that lumped
materials do not have; the film rejects a material with more than one gas
besides the free stream unless `volatiles` lumps them. It also requires a
reservoir of the free-stream gas alone, a face whose only convective
condition carries the model, and $\mathrm{Le}=1$ on the `AnalogyFilm`. An
explicit `MassTransferFilm` is rejected on such a face, since it would leave
the gas exchange without the $\psi$ the heat exchange applies. The model is that
of an apparatus's upward sample face, and on a mesh of more dimensions `setup`
accepts it only on a fixed mesh and on a tag whose every face looks along the mesh's last
coordinate
direction, $\hat n_D\ge1-10^{-8}$ (`MIRROR_PRINCIPAL_TOLERANCE`): "the pooling film of
:… is the model of an apparatus's upward sample face: on a mesh of … dimensions it
applies on a flat tag that looks along the last coordinate direction, and the face …
does not". A face of a moving mesh turns with its nodes, and there the film is refused on
every tag: "a pooling film on a moving mesh is a line's: the mesh has … dimensions, and the
film of :… is the model of a face that keeps looking along the last coordinate direction".

The free stream is one gas. Air tracked as one component, with a `GasSpecies`
of its own as the free stream, is accepted; air written as nitrogen and
oxygen is refused by the reservoir check. Supporting a free stream of several
species, as oxidative tests with oxygen-dependent kinetics need, would take a
free stream described as a mixture (its species and reservoir fractions) with
mixture properties wherever the model reads one gas: $c_{p,\infty}$ by
mass fraction and $k_\infty$ by Wilke's rule in $B_\Gamma$ and
$\alpha_{\text{th},\infty}$, the reservoir's mean molar mass as $M_\infty$ in
$\Lambda$ (the film's molar conductance already uses it), each free-stream
species at its own molar mass in the film's mole count, and the volatile's
diffusivity into the mixture by Blanc's law. The reservoir check and the
closure without a solved film would then admit the whole set. The
one-conductance film already carries several reservoir species, with oxygen
and nitrogen at one diffusivity, and oxygen consumed at or below the face
enters against the outflow as nitrogen does. The constants $\mathcal{G}$,
$n_D$ and the switch were measured under a nitrogen purge; air's molar mass
differs from nitrogen's by 3 %, and whether they carry over is for the chamber
CFD to establish.

Whether the composition condition is felt depends on two ratios of the last
half-cell, of width $d$, to the film. Below a face Péclet number
$m\,d/(\rho_g\lambda)$ of one ($d$ and $\lambda$ along the face normal on a mesh of more
dimensions) the wall term dominates the half-cell flux, so
the surface composition sets the species split of the exit flux; and the
ratio of the interior conductance $\rho_g\lambda/d$ to the film conductance
$g$ decides whether the surface composition follows the reservoir (ratio
small) or the pore gas (ratio large). On a char-like matrix at cone fluxes the
first is $0.03$–$0.14$ and the second $3$–$120$: direct contact would let the
half-cell pass many times the mass-loss rate down to a zero surface partial
pressure, with an exit path that depends on the mesh spacing, whereas the
film keeps the surface composition close to the pore gas, as the physical
resistance does. A thin thermal-analysis sample has the second ratio near
$0.1$ and is indifferent to the choice.

The species film applies $\beta$ at every blowing rate. The thermal film of
the same face applies it only under a blowing model (§12.3.3), so under the
default `NoBlowing` the two films are not the same film; the caveat stated
there for heavy volatiles pooling over a horizontal face applies to both.

For a finite film, the surface fractions are unknowns chosen so that each
species flux through the pore path matches its film flux. Only $N_g-1$
fractions are independent; the last follows from normalization. If hydraulic
or thermal conditions also introduce an unknown surface pressure or
temperature, these quantities are solved together. A fully closed pore path
with zero film conductance leaves surface composition unobservable, so the
solver pins it explicitly to the reservoir composition.

### 9.4.3 Other mass and pressure conditions

The remaining boundary types specify different parts of the same exchange
problem:

| Condition | Physical prescription |
|:---|:---|
| `ImpermeableBC()` | Zero flux of every gas species. |
| `MassFluxBC(fluxes=(...), inflow_temperature=(...))` | Named outward species mass fluxes; negative values prescribe inflow and require incoming temperatures. Omitted species have zero flux. |
| `NeumannPressureBC(gradient=..., T=..., mole_fractions=...)` | An outward total-pressure gradient, with composition and incoming temperature completing the species and energy closure. |
| `ConvectivePressureBC(reservoir; resistance=..., flow=...)` | A hydraulic resistance relating the surface-to-reservoir pressure drop to a selected flow rate, with the mass film of §9.4.2. |

For the hydraulic condition, $P_s-P_\infty=R_h f$. The required `flow` choice
is `:darcy_velocity` or `:mass`, with respective resistance units Pa s/m or
Pa m² s/kg. Darcy velocity and total mass flux are distinct quantities because
the latter includes the wall/molecular contribution. The resistance is a
constant, a law of the surface temperature, like a film conductance, or an `AtFace`
function of position and time: a
Darcy skin of thickness $\delta_s$ and permeability $K_s$ has
$R_h=\mu(T)\,\delta_s/(\rho_gK_s)$. A bare ceramic-fibre board under a cone
sample ($K_s\approx10^{-10}$ m², $\delta_s\approx13$ mm) gives
$R_h\approx3\times10^3$ Pa m² s/kg, about 30 Pa at 10 g m⁻² s⁻¹, so an
unsealed back face is at ambient pressure for practical purposes. Likewise, a
zero total-pressure gradient can still permit counterdiffusion; it does not
impose impermeability. A nonzero prescribed gradient and a prescribed species
flux have no counterpart in cone or thermal-analysis tests; they serve
verification. Mass conditions select one closure per boundary tag and do not add
with `+`; a prescribed gradient, flux or composition may also be an `AtFace` function
of position and time (§12.7.5).

`ImpermeableBC` on the back face represents an intact foil. The standard foil
wrap is not a gas seal at the pressures pyrolysis generates: pyrolysis gas
leaking to the rear of the ISO 5660 holder and burning there is documented
(Sandinge et al. 2022). Measured pore overpressures in burning wood range from
0.3 kPa to about 190 kPa with moisture, grain direction and cracking; oven-dry
spruce under 90 kW·m⁻² reaches 70–95 kPa from pyrolysis gas alone, and wood
at 24 % moisture about 190 kPa (Lee, Chaiken and Singer 1977; Fredlund 1988,
1993). Two transducers a few centimetres apart in one specimen differ by the
whole signal when a crack reaches one of them. A predicted pore pressure is
therefore a mean over a cracked char, credible up to about 2 bar overpressure
and only while the matrix is intact. It is
also an upper bound wherever the grain lies parallel to the heated face:
softwood is $5\times10^{2}$ to $8\times10^{4}$ times more permeable along the
grain than across it (Comstock 1970), so the virgin zone vents to the specimen
edges unless they are gas-tight, a path the one-dimensional model does not
have and a section of two dimensions open at its edges, the grain along it, does (§9.6). When
pressure is compared with measurements, a leaky back is represented by
`ConvectivePressureBC` with a board or leak resistance rather than by
`ImpermeableBC`.

## 9.5 Energy carried by the gas

Gas transport also transports sensible enthalpy. Within the material, gas and
matrix share the local temperature, and the interior face flux carries
$\sum_jJ_jh_j(T^*)$ at the interface temperature defined in §9.6. At an open
boundary, incoming gas may have a different temperature from the surface,
so the energy balance must distinguish incoming and outgoing streams.

### 9.5.1 The boundary control surface

Boundary energy is assembled using a control surface that exchanges directly
with the reservoir. An outward species flux carries $h_j(T_s)$; an inward
species flux carries its specified $h_j(T_{\mathrm{in},j})$. Define

$$
H_s=\sum_jJ_jh_j(T_s),
\qquad
H_r=\sum_jJ_j
\begin{cases}
h_j(T_s), & J_j\geq0,\\
h_j(T_{\mathrm{in},j}), & J_j<0.
\end{cases}
$$

Both are signed enthalpy fluxes, positive outward. $H_s$ evaluates all species
at the wall temperature, while $H_r$ uses the temperature of each incoming or
outgoing stream. For an LTE wall heat film whose heat flux $q_s$ is positive
inward, the equivalent heat at the reservoir control surface is

$$
q_r=q_s+H_r-H_s,
\qquad
E_{\mathrm{out}}=H_r-q_r=H_s-q_s.
$$

The identity makes the two descriptions of the energy balance agree. Heating
incoming gas to the wall temperature is included once, through the conversion
between $q_s$ and $q_r$, and only if the thermal film carries it: under
`NoBlowing` the film factor is one and inflowing gas reaches $T_s$ at no
energy cost. The term dropped is $h\,[\beta(B)-1]\,(T_\infty-T_s)$ with
$B=C/h<0$, bounded by $f_{\mathrm{in}}c_p\lvert T_s-T_\infty\rvert$: a few
W m⁻² for the inflow a cooling cone sample draws, 0.2–0.3 kW m⁻² at a forced
suction of 1 g m⁻² s⁻¹. Forced-suction cases therefore use `CouetteFilm`,
whose suction branch reproduces the similarity solutions for laminar free
convection on a horizontal plate to within 1 % (Brouwers 1993, Table 1). For
an adiabatic, prescribed-flux or
prescribed-temperature boundary without a thermal film, the prescribed heat
and donor enthalpy enter directly. A convective film and its gas reservoir
must share the incoming stream temperature; radiative surroundings can have a
different temperature.

### 9.5.2 Thermal films under blowing and suction

Outflow and inflow also change heat transfer through the external gas film.
For constant conductivity and species heat capacities, the classical Couette
film gives

$$
q_s=h\,\beta(C/h)(T_\infty-T_s),
\qquad
C=\sum_jJ_jc_{p,j},
$$

where $h$ is the heat-transfer coefficient and $\beta$ is the film function
from §9.4.2. The sum $C$ is signed: outward blowing and inward suction have
different effects. `CouetteFilm` allows a factor $2\lambda$ in the argument
of $\beta$; its classical value is $\lambda=1/2$. This film parameter is
separate from the matrix transfer coefficient $\lambda$.

Temperature-dependent properties are evaluated at the surface as a
frozen-property approximation. `PoolingFilm` uses the solved surface
composition when available. Without a solved film the empirical pooling and
property-ratio closures support outward products or pure free-stream suction
and diagnose unsupported mixed counterflow. On a solved film the face
composition comes from the film, the surface Newton passes through mixed trial
fluxes on its way to a root, and the closures accept any flux pattern; they
require instead a reservoir of their free-stream gas alone, against which no
product can enter at the root. A custom `FunctionBlowing` receives the signed species
fluxes and surface state. Both supported energy states retain the package's
sensible-enthalpy convention (§7); these transport laws do not introduce a
separate pressure-work/internal-energy-storage formulation.

## 9.6 Conservative fluxes between cells

The continuum laws give one flux through each mesh face. A face between unlike
cells represents two paths in series: from the left cell centre to the interface,
then from the interface to the right cell centre. Each half retains its own
temperature, transport coefficients and centre-to-face distance $d_L$ or $d_R$.

**Meshes of two and three dimensions.** The face law is the line's on every mesh: one
kernel (`GasTransportKernel`) with one interface law serves lines, planar sections,
meridian sections and meshes of hexahedra, each face read by its area, its unit normal
$\hat{\mathbf n}$ (from the owner, the left cell, to the neighbour) and its two cells.
The distances $d_L$ and $d_R$ are measured from each cell centre to the face along the
normal (`center_to_face_distance`), and each side enters the law with its transport
coefficients along the normal. Where a cell has one set of coefficients, a scalar
material or one gas transport law and one conductivity law along every material axis,
it is the derived state's at every face. Under the material's frames (§4.4.11, §7.1.3)
each coefficient $c$ of the law, the wall coefficient $K_j$ of every gas, the molecular
resistance $\eta$ and the Darcy mobility $\kappa/\mu$, and the conductivity the
upwinding switch of §7.4.2 reads, is the cell's value along the normal,

$$
\hat{\mathbf n}\cdot\mathbf C_{i,f}\hat{\mathbf n}=\sum_{a=1}^{3}c_{i,a}\,(\mathbf p_a\cdot\hat{\mathbf n})^2,
\qquad
\mathbf C_{i,f}=\sum_{a=1}^{3}c_{i,a}\,\mathbf p_a\mathbf p_a^{\mathsf T},
$$

$c_{i,a}$ the cell's coefficient along material axis $a$, from the material along that
axis at the cell's positive-part concentrations, trial temperature and porosity
(`axis_coefficients`), and $\mathbf p_a$ the axis's part in the mesh's directions at
the face, which both cells of the face share; the weights $(\mathbf p_a\cdot\hat{\mathbf n})^2$
sum to one (`axis_weights`), and the conductivity is floored after the sum (§5.5).
Every coefficient of the law is non-negative along each axis, so its value along the
normal lies, to the frame's tolerance, between its smallest and its largest value along
the axes. A boundary
face that exchanges gas is the half path from its cell centre to the face (§9.4,
§12.2.1), with its coefficients and its distance along the normal in the same way.

The flux the law gives between the two cell centres is the two-point flux along the
line that joins them. It is the continuum law's flux through the face where, on each
side, $\mathbf C_{i,f}\hat{\mathbf n}$ of every coefficient lies along that line (for a
boundary face, the line from the cell centre to the face centre): the mesh is then
K-orthogonal for the gas transport. Elsewhere the flux that a gradient along the face
drives through it is not represented: the flux has no cross part. The K-orthogonality
defect is the angle between $\mathbf C_{i,f}\hat{\mathbf n}$ and the line, and what a face
drops is at most its tangent times the flux a tangential gradient of the same size would
drive along the normal, 1.7 % at 1°. The defect of a face is the largest over its sides and over the
tensors of the Darcy mobility and of the first gas's wall coefficient, which hold every
direction the law has: under the lumped law every gas has the one transfer coefficient,
and under the dusty-gas law every gas's wall coefficient is one geometry factor times a
constant while the molecular resistance is the same along every axis. A side whose
$\lvert\mathbf C_{i,f}\hat{\mathbf n}\rvert$ is at most $10^{-10}$ of its largest
coefficient along the axes carries nothing along the normal and has no defect
(`ALIGNED_TOLERANCE`). The faces read are those that carry gas: the interior faces
between live cells that are not closed to gas, and the boundary faces under a reservoir,
a hydraulic resistance or a pressure gradient whose cell holds gas (`exchanging_faces`;
a prescribed `MassFluxBC` is not a two-point flux and is not read). With one set of coefficients per cell every tensor is a multiple
of the identity and the defect is the angle between the normal and the line, a property
of the mesh; under the frames it can change with the state, where two groups of axes of
different transport laws have parts along the normal that are not parallel
(`steady_direction`). A fixed box of rectangles or of hexahedra and a fixed meridian section
of rectangles, under one set of coefficients per cell or under a frame whose axes lie along
the mesh's directions, have no defect at any state. `setup` refuses a problem whose
largest defect at the start is above 1°, and where the defect changes with the state on a
fixed mesh the solve ends at the first accepted step past 1° with outcome `:misaligned` (the
report and the refusal: §13.2.2, §13.6.1). On a mesh of two dimensions that the column
closure moves with the solid, the one moving mesh of more dimensions that carries gas
(§11.3.5), the rows tilt as the body shrinks: the solve ends with that outcome where a face's
two-point flux leaves out more than 0.3 of its conductance along the grain, or where the rows
alternate from one column to the next by a slope above 0.2, and neither limit bounds the
flux's error (§13.6.1). Where gas moves under the frames, a frame that
turns by more than 50° between the two cells of a face is refused (§7.1.3).

Introduce nonnegative interface partial pressures $p_j^*$. They are chosen to
satisfy

$$
n_{j,L}(\boldsymbol p_L,\boldsymbol p^*)
=
n_{j,R}(\boldsymbol p^*,\boldsymbol p_R)
=n_{j,f}
$$

for every gas species, where each half-path flux includes both wall/molecular
transfer and Darcy advection. Each half's Darcy flux carries its donor's composition and
temperature at the half's own mean pressure, the left half's donor being the left cell
and the right half's the interface for a flow from left to right (§9.7.2). For one ideal
gas at one temperature, without wall transfer, the two halves are then the exact
isothermal fluxes $\kappa(P_{\mathrm{up}}^2-P_{\mathrm{down}}^2)/(2\mu RTd)$ in series, and
the face passes

$$
n_f=\frac{P_L^2-P_R^2}{2RT\,\bigl(d_L\mu/\kappa_L+d_R\mu/\kappa_R\bigr)},
$$

the exact isothermal flux through the two halves, and otherwise the pressure-driven flux
is second order (§9.7.2); on a mesh of more dimensions $\kappa_L/\mu$ and
$\kappa_R/\mu$ are the two sides' mobilities along the normal. The interface thermal state is

$$
T^*=\frac{d_RT_L+d_LT_R}{d_L+d_R}.
$$

It supplies the gas temperature at the interface for donor transport and the
enthalpy carried by the shared face flux, to which the face adds conduction
where the gas flux outweighs conduction (§7.4.2). The wall resistance on each half
path uses that half-cell's temperature.

For an isolated linear wall channel, eliminating the interface pressure gives

$$
n_{j,f}=-\frac{p_{j,R}-p_{j,L}}
{R\left(d_LT_L/K_{j,L}+d_RT_R/K_{j,R}\right)}.
$$

The denominator is the sum of the two half-cell resistances. This recovers
the familiar series-resistance construction, including distance weighting on
a nonuniform mesh; on a mesh of more dimensions $K_{j,L}$ and $K_{j,R}$ are the two
sides' wall coefficients along the normal and $d_L$, $d_R$ the distances along it. The full constitutive law requires the more general
flux-matching equations because its mechanisms can exchange their roles
along the path. For example, a wall-only layer followed by a Darcy-only layer
can transmit gas: each half has a conducting mechanism, and their total
species fluxes can match. Averaging the two mechanisms separately would lose
that path.

Once the interface state is found, the kernel forms a single mass-flux vector
$J_{j,f}=M_jn_{j,f}$ along the face normal. Its contribution to the face's owner,
the left cell, is $-A_fJ_{j,f}$ and to its neighbour $+A_fJ_{j,f}$. The
shared enthalpy flux is assembled with the same signs. This construction is
implemented in `src/Physics/interface_transport.jl` and
`src/Kernels/gas_transport.jl`, with the coefficients along the normal in
`src/Kernels/gas_orientation.jl`; its evaluation is that of §9.7 and §9.8.

**Faces closed to gas.** Two kinds of interior face carry no gas, and the kernel
skips them: the faces of an interface declared sealed between two regions
(`Contact(a, b; gas = :sealed)`, §12.8.4), and every face beside a cell whose region
holds no gas. There $J_{j,f}=0$ and no gas enthalpy crosses; conduction still does,
through the conductivity of §7.1.2, with the contact resistance across an interface
of finite contact conductance. Across an open interface of finite contact
conductance the gas flux crosses as on any face, and the added conductivity of
§7.4.2 reads the series face conductivity (such an interface is a line's, §1.2.2). A cell that holds no gas is closed at its boundary
faces as well (§12.4), so it neither stores nor passes gas: a region holding gas meets
one holding none only across a sealed interface, which the problem's constructor
enforces. An open interface in perfect contact is an ordinary face.

## 9.7 Stable evaluation of the constitutive law

### 9.7.1 Reducing the coupled friction equations

The dusty-gas equations couple all species through the total wall/molecular
molar flux $n_t=\sum_jn_j^D$. This structure permits a direct evaluation
without a dense friction-matrix solve. For one consistent face pressure
state, define

$$
u_j=\eta PK_j,\qquad
b_j=\frac{1}{1+u_j},\qquad
a_j=K_jb_j,\qquad
c_j=u_jb_jx_j,\qquad
d=\sum_jx_jb_j.
$$

The solution is then

$$
n_t=\frac{\sum_ja_jg_j}{d},
\qquad
n_j^D=a_jg_j+c_jn_t.
$$

This separates a diagonal response to each partial-pressure gradient from a
collective contribution. The positive-sum expression for $d$ avoids
subtracting nearly equal numbers when molecular coupling is strong. At small
$u_j$, the equivalent expression $d=1-\sum_j\eta a_jp_j$ is well conditioned
and gives a finite continuation to vacuum.

Strong coupling at nearly constant total pressure needs similar care in the
numerator. When all $u_j$ are large, the equivalent form

$$
\sum_ja_jg_j=
\frac{\sum_jg_j-\sum_jb_jg_j}{\eta P}
$$

removes the common diagonal contribution analytically. Compensated summation
and a total-pressure difference formed from the original endpoint pressures
preserve the small remaining drive. These are algebraic evaluations of the
same constitutive law; they introduce no minimum pressure or composition.

### 9.7.2 Selecting the transported composition

Each half-path uses the mean total pressure
$\bar P=(P_L+P_R)/2$ consistently in the friction coefficients. Its collective
contribution takes composition from the donor endpoint, selected by the sign
of $S=\sum_ja_jg_j$: left for a nonnegative drive, right for a negative drive.
The pressure vector passed to the friction law is

$$
p_j^f=\bar P\frac{p_{j,\mathrm{up}}}{P_{\mathrm{up}}}.
$$

Thus the face has one total pressure and one normalized donor composition.
Darcy advection selects its donor independently from the sign of $v_D$, so
opposing collective and Darcy drives can select different donors. It carries
that donor's composition and temperature at the half path's mean pressure, the
downstream pressure taken at zero where it is below:

$$
n_j^{v}=v_D\,\frac{P_{\mathrm{up}}+\max(P_{\mathrm{down}},0)}{2P_{\mathrm{up}}}\,
\frac{p_{j,\mathrm{up}}}{RT_{\mathrm{up}}},
\qquad
v_D=\frac{\kappa}{\mu}\,\frac{P_{\mathrm{up}}-P_{\mathrm{down}}}{d}.
$$

For one ideal gas at one temperature this is
$\kappa(P_{\mathrm{up}}^2-P_{\mathrm{down}}^2)/(2\mu RTd)$, the exact flux through the
half path: the pressure-driven flux is exact for an isothermal profile and second
order otherwise, while the composition it carries is the donor's, first order in a
composition gradient. The factor lies in $[1/2,1]$ and the flux is continuous where
the downstream pressure crosses zero; a donor whose total pressure is not positive
carries its own concentration.

On nonnegative states, an empty collective donor implies zero collective
drive. Two-sided vacuum uses the finite wall-law continuation and its first
state derivative. Branch decisions inspect primal values when automatic
differentiation is active, with a deterministic choice at zero drive. The
implementation is in `src/Physics/constitutive_transport.jl`.

## 9.8 Solving and differentiating the interface equations

The interface pressures in §9.6 are local algebraic unknowns. For lumped
transfer and for pure-gas transport, their equations admit a stable analytic
quadratic reduction. Other cases use a scaled Newton solve restricted to
nonnegative pressures. A merit-function line search and relative trust bound
control each update. The same approach is used for the coupled surface
unknowns introduced by boundary films and hydraulic resistance.

A closed channel can leave an interface pressure or composition physically
unobservable. Such an equation is replaced by an explicit choice of that
quantity, as in the closed-boundary example of §9.4.2. This distinguishes an
undetermined state with zero observable flux from a failed solve of an active
transport path. A face of which exactly one half passes no gas at all, every wall
coefficient and the mobility of that half zero (a cell whose matrix is closed along the
face's normal), passes none: the dusty-gas law answers it before any local solve, the
flux being the closed half's from the open cell's state, zero with the derivatives of its
coefficients, and the interface pressures the open cell's.

Acceptance requires more than a small residual: the local Jacobian must be
finite and nonsingular, the pressure correction must be resolved, and the two
half-path fluxes must match. Each species' flux continuity must hold to
$2\times10^{-10}$ of the gross size of that species' flux, the sum of the
magnitudes of its wall, collective and Darcy terms on the larger half path.
The criterion bounds a backward error: the matched fluxes are exact for terms
perturbed by at most that fraction. For most species the gross size is the
transmitted flux itself, so continuity holds to that fraction of the flux. A
species carried one way by the collective flux and the other by Darcy flow, or
diffusing against the outflow, can have a net flux millions of times smaller
than its terms. Forming such a net flux in Float64 already rounds it by about
machine precision times its terms, so it cannot be resolved relative to
itself; its continuity holds to $2\times10^{-10}$ of its transport rather than
of its net flux, an error far below the time integration's tolerances. A trace
species is resolved relative to its own flux, not to the bulk, down to the
smallest normal Float64 number. Below that a flux has lost its relative
precision, and its continuity holds absolutely at that level.

This scale enters only the convergence test and the line-search merit.
Equations and unknowns are equilibrated by row and column scaling before each
Newton step and before conditioning is assessed, so the step does not depend
on it, and a small trace-species flux is not mistaken for singularity.
Scaling does not alter physical pressures, compositions or fluxes.

An unsuccessful solve raises `TransportFailure` with a reason, and its flux
is not assembled. Very strong, nearly isobaric coupling can demand pressure
corrections smaller than Float64 can resolve; that case is diagnosed rather
than accepted as converged. These checks establish a regular local solution,
not global uniqueness for arbitrary constitutive data.

The stages of an implicit step evaluate the residual at states the step only
passes through, which can lie far from any accepted state. A failure there, or
at the step's proposed end state, rejects the step. In a stage the residual is
returned as not finite, the linear solve that reads it fails (§15.9), and the
integrator refuses the step and takes it again, shorter; at the proposed end
state the domain test rejects it (§15.5.4). Every accepted state has had its
residual evaluated without failure. The solution's statistics count these
evaluations (`transport_rejections`) and the refused steps (§15.5.4); a solve
that stops after one reports the failure.

The Jacobian of a step is evaluated in dual numbers at an accepted state, and
its dual numbers can lose a face's root where the residual keeps it. That
failure is counted with the others, and the Jacobian is left with a value that
is not a number on its diagonal and zero on its other entries: the linear solve
with it fails, so the step is refused. The other entries are zero because
the structured linear solve keeps a place for every entry that has once
counted (§15.9). The default integrator keeps the Jacobian of an accepted state
across the rejections of its error test, but evaluates one that failed again at
the next attempt, no error estimate having followed it. A solve whose Jacobian
fails once therefore goes on. `KenCarp4` and `FBDF` evaluate one Jacobian at the state
a step starts from and keep it over the step's retries, so one that fails there fails
them all. A solve whose attempts from a state all fail, by the Jacobian or by a stage,
ends with the return code `DtLessThanMin`, and at a fixed step, which is not taken
again, with `ConvergenceFailure` (§15.5.4).

The linear solve that fails ends the step's attempt, so no later stage is
evaluated at the states a failure would leave not finite. The closing warning of a
solve that stops names the failure raised last. Under a linear solver that returns
a solution that is not finite as a success (`UMFPACKFactorization()`), the later
stages are evaluated, their residuals raise failures of their own, each counted, and
the last failure is such a later one (a local residual that is not finite, or under
the dusty-gas law a coefficient beyond its finite envelope) and not the first; the
step's error estimate is then infinite, and its error test rejects it.

The derivatives used by the global Jacobian follow from the converged local
equations. If $F(p^*,u)=0$ describes an interface system depending on surrounding
state $u$, then

$$
\frac{\partial p^*}{\partial u}
=-\left(\frac{\partial F}{\partial p^*}\right)^{-1}
  \frac{\partial F}{\partial u}.
$$

The implicit derivative uses the same row and column equilibration as the
Newton step. It requires a regular root and a fixed branch. At a donor switch
or degenerate channel, derivatives follow the specified limiting branch.
This construction supplies first derivatives; it does not supply higher
implicit derivatives by differentiating the Newton iteration history.

## 9.9 Conservation, positivity and dissipation

The face construction has three distinct properties. Conservation follows
from how the flux is assembled; positivity follows from its direction at an
absent species; and an isothermal dissipation inequality follows from the
pressure potential and donor choices. Their assumptions and consequences
should be kept separate.

**Conservation.** Each interior face contributes equal and opposite mass
rates to its two cells (§9.6), so internal transport cancels species by
species when the cell balances are summed. Reaction production, exchange
with the surroundings and deactivation transfers account for changes in the
total inventory. ALE fluxes and deactivation transfers have their own
conservative assembly.

**Positivity.** At an endpoint where a species is absent, the diagonal wall
term points inward, while donor contributions are inward or zero. The
transport operator therefore has semi-discrete positivity in the stated
nonnegative domain. This property does not by itself guarantee that every
trial or accepted step of a time integrator is nonnegative; accepted-state
checks and error control are addressed in §9.10.

**Dissipation.** For positive partial pressures on an isothermal, fixed
geometry with fixed pore volume, let $\Delta p_j=p_{j,R}-p_{j,L}$ and
$g_j=-c\Delta p_j$, with $c>0$. The diagonal wall term is dissipative species
by species. For a left collective donor, the logarithmic inequality gives

$$
\sum_ja_jp_{j,L}\log\!\left(\frac{p_{j,R}}{p_{j,L}}\right)
\leq\sum_ja_j\Delta p_j=-S/c\leq0.
$$

For a right donor, the reverse logarithmic inequality gives the corresponding
nonpositive contribution after multiplication by the signed collective flux.
The Darcy donor obeys the same argument. Together,

$$
\sum_j n_j\,\Delta\log p_j\leq0.
$$

At a positive interface with matched fluxes, the two log-pressure jumps
telescope, extending the inequality across the composite path. Vacuum is
handled by limiting extensions; the logarithmic proof itself requires
positive pressures. This argument establishes neither nonisothermal entropy
stability nor time-discrete positivity.

## 9.10 Pore admissibility and pressure-aware integration

### 9.10.1 Physical states and numerical trial states

The pressure closure becomes sensitive as pore volume decreases. A finite
divisor in a numerical expression is not sufficient to establish that the
material state is physically admissible. Initial states, accepted steps and
states after deactivation must retain positive pore volume:
$\phi\geq2\times10^{-12}$, together with a resolved uncertainty margin from
condensed masses, temperature and geometry. The requirement is that of a cell that
holds gas: a cell whose region holds no gas (§12.8.4) has no pore state, and the
initial pore validation, the domain test's pore and transport-domain checks, the
pressure-error norm of §9.10.2 and the transport-support check of §9.3.3 skip it, so
a substrate with no pore volume under a gas-bearing sample is admissible.

During a nonlinear solve, trial masses can be negative and trial geometry can
be distorted. Finite extensions of the property expressions allow Newton to
recover from such trials; they do not make those states acceptable physical
solutions. The matrix-occupancy and endpoint-domain checks of §9.3.3 apply
independently of this pore-volume requirement.

### 9.10.2 Controlling error in pressure

A mass error that appears small on the scale of the condensed material can
be large on the scale of the pore-gas inventory. The `pressure_tolerance`
keyword [Pa] therefore supplies an absolute local pressure-error budget,
$p_{\mathrm{tol}}$, shared among the $N_g$ gases. The ideal-gas relation
converts each species' share into an initial gas-row mass scale proportional
to

$$
\frac{M_j\phi V}{RT}\frac{p_{\mathrm{tol}}}{N_g}.
$$

As the material evolves, the proposed-state error norm also propagates
thermal, condensed-mass and geometry errors through the current pore equation
of state. This accounts for pressure sensitivity to both the gas inventory
and the volume that contains it. A cell's pore volume $W$ is its volume less the volume
its condensed components hold, the volume read from the mesh's geometry on every mesh:
at the proposed node positions where the mesh moves, the reference volume where it is
fixed. Neither budget lies below the share of the pressure that the round-off of $W$
leaves unresolved: none where no node moves, and on a moving mesh of any dimension
$16\,\mathrm{eps}(r)\,A_{\max}/W$ of the pressure (`PORE_VOLUME_ROUNDOFF`), $r$ the largest
magnitude of a coordinate of the cell's nodes and $A_{\max}$ its largest face area, the volume that face
sweeps when its nodes move by the spacing of the numbers at $r$ (§13.10.5).

The smooth positive part used to evaluate gas properties follows the same
current-state scale,

$$
\delta_j=\frac{M_j\phi Vp_{\mathrm{tol}}}{N_gRT}.
$$

For the cubic positive part, the total pressure bias is bounded by
$0.26p_{\mathrm{tol}}$: the maximum of $s(1-3s^2+2s^3)$ on $[0,1]$ is below
0.26. The smoothing transition and gas-row error scales therefore remain
commensurate during trace-gas production. Exactly absent gas still contributes
zero pressure. Prescribed reservoir pressure is used exactly; an unknown
hydraulic surface pressure uses the corresponding total-pressure trial
extension. Residual evaluation does not mutate solver tolerances.

The lumped law across an interior face does not pass through this transition.
A smooth function that is nonnegative and zero at vacuum has zero slope there,
and below $\delta_j$ the guarded pressure varies as $m_j^3$, where Newton's
method on an implicit step does not converge. The law is linear in the partial
pressures, so the face reads them from the signed inventories,
$p_j=m_jRT/(M_j\phi V)$: exact at every nonnegative mass, with slope at vacuum.
A negative inventory on a trial state draws gas back across the face, and a
negative total pressure moves no gas viscously. The dusty-gas interface solve
is posed on nonnegative pressures and the boundary solves on nonnegative
compositions, so these read the guarded pressures, as do the reported
pressures, within the bound above.

A negative inventory within its tolerance is a step's local error, and the motion
that follows does not always bring it back: beside a vacuum the boundary gives
nothing, and at a fixed $m_j$ the pressure $m_jRT/(M_j\phi V)$ falls as the cell heats
or its pores close. Across the interior faces gas flows to the cells where the
pressure is lowest, so a deficit moves away from them, from the hot cells to the cold
ones, and a viscous flow carries a species' deficit downstream to an open face, which
lets none of it out. None of this changes the deficit of the mesh,

$$
N_j=\sum_i\max(-m_{j,i},0),
$$

which no exchange between two cells raises: the species flux of a face is
$\alpha m_{j,l}-\beta m_{j,r}$ with $\alpha,\beta\ge0$, or is drawn from a donor's positive
part. An open face, the relative flux of a moving mesh, a reaction and a merge do not
raise it either. The domain test (§15.5.4) therefore refuses a gas mass past its budget
only where $N_j$ has grown by more than a hundredth of itself, or the relative tolerance
where that is larger, so that a cell heated beside a vacuum keeps an
admissible continuation, and never admits an $N_j$ above
$\sum_i\mathrm{atol}_{j,i}$. Three motions raise $N_j$ without an error of the step: a phase
change whose liquid lies below zero, whose signed activity draws the vapour down with
it (§6.7.3), a prescribed outflow, and a mass sink. The test refuses these as it refuses
an error.

This controls a local error estimate, not accumulated global solution error.
Mesh refinement and comparisons with tighter tolerances remain necessary as
pores evolve. In particular, nominal porosity in a dense melt is material
data, separate from the trial divisor guard, and its consequences must be
checked in release, temperature, pressure, conservation and solver work.

### 9.10.3 Scope of the dense-material qualification

The qualification cases illustrate these joint checks for specific material
data. The 5.8 mm PMMA cone deck uses nominal $\phi=0.01$ and varies it over
0.01–0.03, with 24/48/72 cells and pressure budgets of $10^{-4}/10^{-5}$ Pa.
It uses `reltol=1e-9` and temperature `abstol=1e-11` K in both energy
formulations. Temperature and escaped-product differences contract with mesh
refinement; this qualifies that deck and its coefficients.

The calorically passive-gas burnout fixture separately covers
$\phi=0.003$–0.03 on 15/30/60 PMMA cells, with pressure budgets of
$10^{-3}/10^{-4}$ Pa. The heterogeneous burnout fixture uses $\phi=0.1$ and
qualifies 0.1–0.15 on the same mesh and pressure-budget ladder. Its moving-mesh
redistribution produces maximum matrix occupancies of 1.091/1.036/1.016 at
15/30/60 cells. This finite occupancy error is why the actual pore-volume
check matters even when nominal porosity is positive. Thermal independence
of the calorically passive gas and a separate species ledger qualify that
fixture. These results do not establish a general bound for arbitrary dense
melts.

In a dense polymer the pore state is a numerical device. The melt has no pore
network; PMMA vents through bubbles up to about a millimetre across (Kashiwagi
and Ohlemiller 1982). With $\kappa=0$ the computed pressure scales as
$1/\Lambda$ and does not depend on the nominal $\phi$, and neither coefficient
changes the release or the temperature. The porosity, pressure and pore
composition of such a deck are not physical quantities.

## 9.11 Reading and verifying the transport solution

`sol.gas.porosity`, `sol.gas.pressure`, `sol.gas.partial_pressure`,
`sol.gas.intrinsic_density` and `get_gas_composition` read the saved pore
states. Gas arrays follow the species ordering in `sol.gas.species`. These
cell arrays, and the face arrays `sol.gas.peclet` and `sol.gas.numerical_diffusion`, are a line's; on a mesh of more dimensions
they are empty, and the pore state of every cell is read from the solution's
snapshots: `snapshot(sol, k)` holds the pore pressure `P` [Pa], the porosity `φ` and
the partial pressures `p` [Pa] ($N_C\times n_{\text{cells}}$, zero for a condensed
component) of the derived state the residual reads at the kept state, on a line from
the saved arrays. They are `NaN` in a dead cell and in every cell of a material without
gas, so two snapshots are compared field by field with `isequal`. `probe` reads them
as `:P`, `:φ`, `:p` and `:pj`, and `write_vtk` writes them as the cell arrays `P`,
`phi` and `p_<gas>`. On every mesh `sol.gas.pressure_min` and `sol.gas.pressure_max`
hold the smallest and the largest pore pressure over the live cells at each saved time
[Pa], `sol.gas.orthogonality` the K-orthogonality defect of the gas transport at
each saved time [rad], the largest over the faces that carry gas (§9.6), and
`sol.gas.dropped_conductance` the largest share $\eta_{\text{dr}}$ of a face's conductance
along the grain that the two-point flux leaves out, over the same faces (§13.6.1): both
zero on a line with gas transport and `NaN` without gas transport.

`get_boundary_exchange(sol, tag)` returns current-area averaged outward
species fluxes, surface pressures, Darcy velocity, carried enthalpy, heat,
total energy and local-solve diagnostics. Its heat is positive inward at the
reservoir control surface, while enthalpy and total energy are positive
outward, with `energy = enthalpy - heat` (§9.5). Dead-cell fields and absent
live-boundary fields are `NaN`. The reported velocity is Darcy velocity,
the boundary half cell's $(\kappa/\mu)\,\Delta P/d$, the velocity at the half's mean
pressure; total mass or molar flow must be obtained from the species fluxes.

`sol.gas.peclet` and `sol.gas.numerical_diffusion` (faces × saved times, on a line)
give every interior face's cell Péclet number and the conductivity the face adds to its gas
enthalpy flux over the face conductivity (§7.4.2); they are `NaN` on boundary faces and
beside dead cells. `numerical_diffusion` is zero wherever conduction outweighs the gas
flux and the face is second-order accurate; a positive value marks a face the mesh does
not resolve, where the flux is upwind and first order.

For an integrated check, `gas_species_audit(sol, recorder)` separates reaction
production, escape, ingress and deactivation venting by species. This makes
it possible to distinguish gas accumulating in the pores from gas that has
actually escaped. The end-to-end example `examples/08_gas_transport.jl`
compares the two constitutive choices on a charring slab and reports these
quantities.

Verification tests the transport laws against independent references as well
as their limiting behavior:

| Case | Independent behavior tested |
|:---|:---|
| V-GT-01 | Gaussian spreading with $\sigma^2=\sigma_0^2+2\Lambda t/\phi$, checking the bulk-concentration diffusion scale. |
| V-GT-02 | The steady compressible Darcy pressure-squared profile. |
| V-GT-03 | Integrated single- and two-layer pressure potentials, including changes in the conducting mechanism. |
| V-GT-04 | Graham's binary flux relation and its logarithmic continuum integral. |
| V-GT-09 | Passive trace species in that isobaric binary: the exponential steady trace profile and flux, the multicomponent Graham relation, a trace scaled by $10^{-12}$ staying proportional to its twin and an absent species staying absent. |
| V-GT-10 | Steady Darcy flow of a uniformly produced gas through a rectangle whose permeability is given per material axis, at ratios 1, 1000 and 10 between the axes, against the exact series of $u=p^2$: pressures at second order, each coefficient reaching the faces it belongs to; under a grain tilted by 0.0833°, which turns $\mathbf K\hat{\mathbf n}$ up to 0.75° off the normal, each side's outflow misses the cross flux the two-point form leaves out, has no order, and is held to 2 % of itself at every resolution. |
| V-GT-11 | The same on the meridian section of a cylinder, its permeability along the axis 1000, 1 and 10 times the radial, against the radial parabola and the Bessel series: pressures at second order, no flux through the faces on the axis, and the axial permeability absent from a flow that has no axial part. |
| V-GT-12 | Two gases carried obliquely by a uniform Darcy flow across a square, a linear $u$ that the two-point Darcy flux holds exactly: the sharp front between them, which the upwind composition smears over a layer of width $\sqrt{hL}$, converging at order 1/2. |
| V-GT-13 | Boxes and meridian sections that move gas, under the lumped law with and without Darcy flow and under the dusty-gas law, against their line: within $10^{-8}$ under the lumped law, and within the integrator's tolerance under the dusty-gas law. |
| V-GT-14 | Steady Darcy flow through a slab whose mesh has shrunk with it, the grain along the mesh lines, against finite elements on twice the mesh: what the two-point flux leaves out on rows that tilt or zigzag (§18.2.6). |

Further checks compare the reduced friction evaluation with high-precision
full matrices, evaluate vacuum and strong-coupling references from the
original inputs, and test donor inequalities, interface continuity and
implicit derivatives. Manufactured cases exercise the coupled pressure
potential and carried energy on fixed and moving meshes. Chapter 18 and the
verification reports give the broader convergence evidence.

## 9.12 Comparison with reference solvers

The practical question when transferring a pyrolysis model is whether generated
gas can accumulate, what drives its escape, and how that escape changes the
energy balance. The solvers below all account for gas production by reactions,
but they make different choices about storage and transport. Matching a heat
flux and a reaction scheme alone therefore does not establish the same
gas-release problem.

This comparison uses the versions in §1.6.5: one-dimensional ThermaKin2Ds,
Gpyro V2 with its pressure and gas-species solvers enabled, and the standard
solid-wall model in FDS 6.11.0. It uses a common gas and solid temperature
and omits gravity. FDS's surrounding gas flow enters the comparison through
its coupling to the solid surface. The equations below use this guide's
notation and flux orientation.

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Gas storage and pressure | species masses; pressure from the ideal-gas law | gas component inventories; defining-density/volume relation | pore-gas mass and species; pressure equation derived from continuity | instantaneous gas release; no pore-gas inventory |
| Interior transport drive | partial-pressure transfer or dusty-gas friction, plus total-pressure Darcy flow | gradient of gas volume fraction, with a pressure interpretation | gas mass-fraction diffusion plus Darcy flow | no resolved pore-transport path |
| Pore-wall resistance | common lumped coefficient, or species-dependent Knudsen coefficients | effective transfer coefficient shared by gases | common diffusivity with a tortuosity multiplier; no separate Knudsen term | no pore-wall transport law |
| Surface exchange | complete reservoir state; optional mass film and hydraulic resistance | component-specific linear or exponential surface law | species and pressure/flow boundary conditions | gas release coupled to the surrounding gas flow |
| Gas energy | shared temperature, gas heat storage and conservative carried enthalpy | shared temperature, gas heat storage and convection | shared temperature; gas heat storage depends on the exchange option | gas enthalpy included in solid and external-flow energy accounting |
| Match before comparing | transport model, Darcy term, reservoir and film | uniform porosity, $\Lambda=\phi\lambda_{\mathrm{TK}}$ and zero Darcy term; boundary law | mixture molar mass, viscosity `D12`, boundary coefficient `HM0` and exchange option | negligible accumulation and release delay; energy accounting and surface mass flux |

### 9.12.1 ThermaKin2Ds

ThermaKin2Ds and the lumped model both use a common effective transfer
coefficient, but the coefficient multiplies a different potential. TK Eq. 13
uses the gas component density at its defining pressure, denoted
$\rho_j^{\mathrm{def}}$ here to distinguish it from our intrinsic pore density:

$$
J_j^{\mathrm{TK}}
=-\rho_j^{\mathrm{def}}\lambda_{\mathrm{TK}}
  \nabla\!\left(\frac{\xi_j}{\rho_j^{\mathrm{def}}}\right).
$$

With an ideal-gas defining density
$\rho_j^{\mathrm{def}}=M_jP^{\mathrm{def}}/(RT)$ at fixed
$P^{\mathrm{def}}$, and the same bulk concentration and pore volume in both
models, TK Eq. 14 becomes

$$
J_j^{\mathrm{TK}}
=-\frac{\lambda_{\mathrm{TK}}M_j}{RT}\nabla(\phi p_j),
\qquad
J_j^{\mathrm{lumped},D}
=-\frac{\Lambda M_j}{RT}\nabla p_j.
$$

These continuum fluxes are **equivalent under the stated assumptions** when
porosity is spatially uniform, $\Lambda=\phi\lambda_{\mathrm{TK}}$, and our
separate Darcy term is zero. For varying porosity, the TK potential also
produces a term proportional to $p_j\nabla\phi$. Copying a numerical $\lambda$
value therefore does not generally reproduce the same transport law. Even
in the uniform-porosity limit, the effective coefficients must match as the
material changes; the component mixing bases and volume laws require the
checks in §§5.15 and 10.11.

TK describes a Darcy-like rigid-material limit of its own Eq. 14. That
interpretation does not prescribe the additional mixture Darcy term of
§9.2, nor the species-dependent wall friction of `DustyGas`. Its Eq. 19
also gives a separate component-specific boundary law. Matching an interior
flux does not automatically match our reservoir and film exchange. The
shared LTE gas-storage and convection terms provide an energy correspondence,
but boundary enthalpy, reaction-heat conventions and radiation still need to
be matched (§§7.8.1 and 12.11.1). The physical consequence is that transport
delay and gas-carried heat can differ even with identical reaction parameters.

### 9.12.2 Gpyro V2

With `SOLVE_PRESSURE` and `SOLVE_GAS_YJ` enabled, Gpyro V2 combines
ideal-gas storage, Darcy flow and diffusion driven by gas mass fractions.
Its pore-gas storage maps to ours as $\xi_j=\phi\rho_gY_j$, where
$\rho_g$ is total intrinsic gas density and Gpyro V2's porosity $\bar\psi$
is identified with $\phi$. Substituting the ideal-gas law into gas continuity
gives a pressure equation (GP Eqs. 58 and 75; V2 user guide §§4.3–4.4),
implemented by [`PRESSURE_SOLVER`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_gas.f90#L15-L233).
Our pressure is instead evaluated from evolving species masses. This choice
of dependent variable does not remove gas storage from either formulation.
With pressure transport disabled, V2 instead provides an instantaneous
gas-release path; that is a different comparison configuration
([driver](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_pyro.f90#L85-L105)).

For mixtures, the pressure-to-density conversion needs an additional check.
With mass fractions $Y_j$, the ideal-gas mixture molar mass is
$\overline M=(\sum_jY_j/M_j)^{-1}$. V2's
[`GET_MEAN_MOLECULARE_WEIGHT`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_gas.f90#L386-L440)
instead uses $\sum_jY_jM_j$ for both pressure and
[gas density](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_gas.f90#L972-L1006).
These expressions agree for a pure gas or equal species molar masses,
but differ for a mixture of unequal molar masses. The ideal-gas equation
mapping therefore does not establish identical mixture-pressure behavior.

The Darcy contributions correspond when permeability, gas density and
viscosity match and gravity is omitted. With kinematic viscosity
$\nu=\mu/\rho_g$, GP Eq. 71 then gives

$$
\dot m_{\mathrm{GP}}''=-\frac{\kappa}{\nu}\nabla P=\rho_gv_D.
$$

V2's [Darcy coefficient](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_gas.f90#L1102-L1244)
uses the common molecular diffusivity `D12` as $\nu$, consistent with
V2 user guide §10.6. That value must also agree with $\mu/\rho_g$ for
the mapping to hold. Although the guide equations include gravity, the
gravity contribution is commented out in the inspected
[`DARCIAN_MASS_FLUX`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_gas.f90#L299-L382).
The comparison here does not rely on that contribution.

GP Eq. 60 specifies diffusion down gas **mass-fraction** gradients.
Including V2's implemented tortuosity multiplier gives

$$
j_j^{\mathrm{GP}}=-\phi\rho_gD_{\mathrm{eff}}\nabla Y_j,
\qquad D_{\mathrm{eff}}=\tau_{\mathrm{GP}}D_{12}.
$$

Here $\tau_{\mathrm{GP}}$ is the input `TORTUOSITY_FACTOR`. The
[interface coefficient assembly](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_gas.f90#L1102-L1244)
uses this common coefficient. The continuum diffusive fluxes then sum to
zero because $\sum_jY_j=1$. Our wall-transfer fluxes need not sum to zero.
A pure gas illustrates the distinction: V2's mass-fraction diffusion is
zero because $Y_1=1$, while our lumped or Knudsen wall law can carry a
pressure-driven flux in addition to Darcy flow. Matching diffusivity values
alone therefore does not establish equivalent pressure relaxation or release.

The boundary conditions must be matched on the same basis. V2's pressure
solver selects a prescribed pressure or mass flux. Its
[species boundary routine](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_gas.f90#L628-L675)
combines `HM0` with advective transport and an external mass fraction
(GP §§5.3–5.4). It uses `HM0` directly; the input flag
`USE_TORTUOSITY_FACTOR_FOR_FLUX` does not scale it in this active path.
Our mass film includes the signed bulk-flow correction of §9.4.2.
Match the actual coefficient, flow direction and external composition;
matching input names or units is insufficient.

Energy depends on the selected equilibrium exchange. The default omits gas
heat storage and conduction terms that `FULL_QSG` retains (GP Eq. 65;
[`GAS_SOLID_THERMAL_EXCHANGE`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_thermal.f90#L579-L713)).
Our model always includes gas heat storage and uses the carried-enthalpy
convention of §9.5. V2's separate gas-energy equation has no corresponding
solve in the pinned driver, and the user guide's `QSG_MODEL` names do not
match its input controls (§7.8.2). Align these choices before attributing a
temperature difference to the mass-transport discretization.

The direct condensed-species update and directional thermal solver affect
finite-step error and stability even when the gas-flux laws are matched
(GP §§6.5, 6.8; §§13.11 and 15.13 here). A reproducible comparison must
therefore record the source revision, transport and thermal options, boundary
conditions and time-step controls. No V2 speedup or matched-run accuracy
claim follows from these equation and source correspondences.

### 9.12.3 FDS

The FDS standard solid-wall model assumes that generated gas is released
immediately. It has no evolving pore-gas inventory, internal pressure field
or resolved pore-diffusion path, consistent with the
[FDS 6.11.0 assumptions](https://github.com/firemodels/fds/blob/FDS-6.11.0/Manuals/FDS_Technical_Reference_Guide/Solid_Chapter.tex).
This is a different formulation from either of our finite-rate transport
models.

Setting our transport coefficients to zero traps generated gas; it does not
reproduce immediate release. A comparison using rapid transport must instead
demonstrate negligible accumulation and release delay for the chosen problem.
Gas enthalpy still matters in FDS: its
[`PYROLYSIS` routine](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90)
accounts for the enthalpy change between solid and external gas temperatures,
including `Q_DOT_G_PPP`. Consequently, rapid mass release alone does not
establish equivalent thermal behavior. Compare the energy accounting (§7.8.3)
and the reported surface mass flux as well as total gas production.

### 9.12.4 Sources and numerical evidence

TK Eqs. 13–14 give the transfer law and its pressure interpretation,
Eqs. 15–18 storage, transport and thermal-equilibrium energy, and Eq. 19
boundary mass exchange. GP Eqs. 16, 58–60, 63–65 and 71–75 and §§5.3–5.4
give the gas state, balances, energy exchange, Darcy pressure and gas
boundaries; V2 user guide §§4.2–4.5 and 10.6 clarify thermal options, gas
transport and viscosity. These are checked against the linked pressure,
gas-species, boundary and thermal routines, which establish the executable
behavior, including the mixture molar-mass formula and its differences from
the guides. FDS's gas-release assumptions are checked against
`Source/wall.f90`, especially gas-production accumulation and `PYROLYSIS`
enthalpy accounting. Our pore state is in `src/Physics/pressure.jl`, the
fluxes in `src/Physics/constitutive_transport.jl` and
`interface_transport.jl`, and mass and carried energy in
`src/Kernels/gas_transport.jl` and `gas_boundary.jl`.

The verification cases provide a separate kind of evidence. V-GT-01–04
(§9.11) test our transport against analytical solutions and integrated
constitutive laws; V-GT-05 tests nonisothermal wall resistance, and V-GT-06
tests coupled mass and energy transport with a thermal film, and V-GT-10–14 test the
transport on planar and meridian sections against exact series, a sharp front, the
line and, on a slab shrunk with its mesh, finite elements (§9.11). Their case
definitions are in `test/verification/cases/`. The high-precision friction
checks in `test/physics/test_transport_constitutive.jl` independently test
the reduced constitutive evaluator. These checks verify the implemented laws;
they are not matched runs of the three external solvers.

Numerical agreement between the complete gas-transport models is **not
established** by the retained reference datasets. The pinned Gpyro V2
GT-07/08 runs check the specified diffusion and Darcy reductions. Gpyro V2's
solution of the steady Darcy problem of V-GT-10c, a rectangle whose permeability along
$x$ is ten times that along $z$, on four grids, is recorded with the decks that produced
it and compared there with the same exact series the case uses, each code at its own
points (`test/verification/reference/gpyro/README.md`, its `vgt10c` section); no page
reads it and nothing is gated on it. The
ThermaKin2Ds 7 GT-01 and GT-07a/b runs check sealed and film-bounded
diffusion; its volume-fraction law has no pressure or Darcy term, so GT-02–06
and GT-08 have no ThermaKin2Ds counterpart. No gas-transport case is compared
with FDS, and its other overlays in §18.6.4 use FDS 6.11.1, which differs
from the 6.11.0 formulation examined here. These distinctions keep a source-based
correspondence separate from agreement demonstrated by a numerical experiment.

The species diagnostics and `gas_species_audit` described in §9.11 account
for gas accumulation and boundary exchange. For practical model setup, User
Guide §7.5 covers the transport model, pore state and endpoint data;
§§5.3–5.5 cover reservoir, film and pressure conditions. When comparing
results, use the output definitions in User Guide §9.5 to distinguish gas
generation from escaped mass, and §9.8 for the conservation-recorder setup.
