# 12. Boundary and Initial Conditions

This chapter specifies how Pyrolysis.jl closes the coupled energy, species, and
gas-pressure equations at the boundary faces of the mesh, tag by tag (on a line the
$z=0$ substrate, tagged `:bottom` by default, and the $z=L$ exposed surface, tagged
`:top` by default; on a mesh of more dimensions every boundary tag the generator or
the caller gives) and how it seeds the initial state. It derives the surface energy balance and the Newton iteration
that solves for the surface temperature $T_s$ in a cell-centered
finite-volume scheme, and the closed forms of the adiabatic, prescribed-flux and
prescribed-temperature faces; documents every concrete thermal, mass, pressure, and
mesh-motion boundary condition with its exact flux law, temperature derivative,
and sign convention as implemented; explains the tag-keyed
`BoundaryConditionSet` and the per-tag boundary patches of the kernels; and treats the
initial fields at the cell centres and their defaults. Throughout, the equations are
checked term-by-term against the source so that the math and the code agree
exactly — including the outward boundary normals, the surface balance evaluated at
the trial clamp of the surface temperature, the Kirchhoff emissivity coupling, the
material emissivity evaluated from the boundary cell, and the common energy
control surface for incoming/outgoing gas and thermal-film heat (§9.5).

This chapter conforms to the unified nomenclature of §2, Nomenclature, and uses
the binding sign conventions: an interior face flux is positive along the face
normal, from its owner cell to its neighbour (on a line in the $+z$ direction,
bottom$\to$top), and a boundary face flux is positive along the
face's **outward** normal, on every boundary face; each face flux leaves its
owner cell and enters its neighbour, so a positive boundary flux removes the
quantity from the domain; and for heats of reaction $h>0$ is endothermic
with $Q_{\text{rxn}}=-\sum_r h_r r_r$. In this chapter the index $i$ denotes the
cell index and $j$ the component index, consistent with the discretization
chapters.

---

## 12.1 Overview and design philosophy

### 12.1.1 Boundary control volumes

The finite-volume rows share one outward mass vector and one outward energy
flux at every live boundary. Thermal flux laws use the inward-positive
convention, and assembly converts them to outward energy. A boundary may
couple pore transport, external mass transfer, hydraulic resistance and a
thermal film. Their interface state is solved jointly (§12.2); adiabatic and
prescribed-heat conditions use the direct donor-enthalpy balance.

Surface temperature is an interface variable distinct from the adjacent
cell temperature. Conduction through the current half-cell distance matches
the supplied heat law. This captures nonlinear radiation and temperature-
dependent blowing without evaluating the heat law at the cell center.

---

### 12.1.2 Type hierarchy and dispatch

Thermal conditions subtype `AbstractThermalBC` and may be combined additively.
Mass conditions subtype `AbstractMassBC`: `ImpermeableBC`, `MassFluxBC`,
`AmbientGasBC`, `NeumannPressureBC` and `ConvectivePressureBC`. Each mass
condition supplies one complete closure and is not additive. `GasReservoir`,
`AnalogyFilm` and `MassTransferFilm` supply its thermodynamic state and film
data.
Typed boundary bindings retain gas indices, molar masses and species names.

---

### 12.1.3 The boundary-face sign convention

Every face of the mesh has an owner and a neighbour, and its normal points from
the owner to the neighbour; a boundary face has no neighbour, so its normal points
out of the domain (`src/Meshes/topology.jl`). On a line, cell $i$ lies between
nodes $i$ and $i+1$, face $f$ sits at node $f$, and the generator tags the two end
faces (`line_mesh`, `src/Meshes/generators.jl`), with the tags its `top` and
`bottom` keywords name:

| Tag (default) | Position | Face | Its cell | Outward normal |
|---|---|---|---|---|
| `:top` | $z=L$, exposed surface | last node ($n+1$) | $n$ | $+\hat z$ |
| `:bottom` | $z=0$, substrate | first node ($1$) | $1$ | $-\hat z$ |

On a line a tag carries no meaning of its own: the conditions are read by tag
through the condition set (§12.7), and what depends on an end reads it by its
position, the line's first or last face. The names `:top` and `:bottom` are
defaults only, of the generators' tags and of the faces the solution's surface
and back series read (§12.9).

Every boundary flux — energy and mass — is stored per unit area along the outward
normal, so it is positive when the quantity leaves the domain, at both ends; the
row assembly removes $F_fA_f$ from the face's cell like any other owner. A condition
whose law gives the flux *into* the domain, $q_{\text{in}}$, therefore stores
$-q_{\text{in}}$, at the top and at the bottom alike; there is no per-boundary sign
flip and no integer boundary identifier. Fluxes in this chapter are written as the
condition laws define them: inward for heat and outward for mass. Assembly
converts heat and the live-face orientation to the stored outward convention.

A patch applies on the **live face** of its tag (`Meshes.live_face`): the boundary
face itself while its cell is live, and after cells beyond it are deactivated
(Chapter 14), the face of the outermost live cell — an interior face whose stored orientation may differ from the outward
normal of the remaining live cell. Assembly applies that orientation explicitly.

---

## 12.2 Coupled surface balance

### 12.2.1 Signed energy balance

Heat $q_s$ is positive into the material and species fluxes are positive
outward. Conduction uses $k(T_s-T_{cell})/d$ with the current centre-to-face
distance $d$ along the normal (§13.2.3). On a line $k$ is the cell's conductivity
and $T_{cell}$ its temperature. On a mesh of more dimensions $k=\hat{\mathbf n}\cdot\mathbf K\hat{\mathbf n}$
is the normal conductivity of the cell's tensor at the face (§7.1.3), and the cross
part $\chi=\mathbf t\cdot\nabla T_i$ of the flux the face conducts into its cell is
folded into the cell temperature, $T_{cell}=T_i-\chi d/k$, so that the balance conducts
$k(T_s-T_i)/d+\chi$ as the thermal condition alone does; on the two-point path of a
K-orthogonal fixed mesh $\chi=0$ (§13.7.1). A face that exchanges gas conducts in the
same way, its $k$ smoothly floored at $10^{-6}$ W·m⁻¹·K⁻¹ (`CONDUCTIVITY_FLOOR`); a
gas-free face whose $k$ vanishes conducts nothing and takes its cell's temperature.
For a wall thermal film, its heat correlation equals this conductive flux.
The sensible enthalpy the outgoing gas carries, $\sum_g J_g h_g(T_s)$, cancels
between the gas and solid sides of the surface, both evaluating it at $T_s$
with the same caloric laws; it belongs to the cell's enthalpy-flux divergence
and never to the $T_s$ balance, where it would double-count
$\dot m''c_{p,g}(T_s-T_{\text{ref}})$, about $5$ kW·m⁻² at
$10$ g·m⁻²·s⁻¹.
Boundary assembly converts to the direct-reservoir energy control surface:
$q_r=q_s+H_r-H_s$ and $E_{out}=H_r-q_r$. Inflow carries the specified incoming
enthalpy even under adiabatic or prescribed thermal conditions (§9.5).

![Radiation, convection and conduction at the surface, with donor carried enthalpy and the conversion from thermal-film heat to the reservoir energy control surface.](../../assets/figures/06_surface_energy.svg)

### 12.2.2 Local residuals and qualification

The unknowns are $T_s$, $N_g-1$ independent surface fractions when a finite
mass film is present, and $P_s$ for a hydraulic resistance. Coefficients,
the Darcy flux's donor composition and mean pressure, and blowing corrections are
reevaluated together. The
species residual matches pore and film flux; the hydraulic residual matches
pressure drop and the selected flow; the thermal residual matches conduction
and applied wall heat, or the prescribed surface temperature.

Residuals and unknowns are scaled. Newton trials preserve nonnegative pressure
and the composition simplex, with line search and a relative trust bound.
Temperature-dependent properties use the finite trial-temperature extension;
physical accepted states are checked separately. A converged residual, resolved
correction and nonsingular local Jacobian are required. Failure is explicit;
no exhausted Newton iterate supplies a flux. The initial guess is independent
of diagnostic `BoundaryState` contents.

Behind a hydraulic resistance the search over all the unknowns together can
end without a root that exists, by its line search or its iteration count,
near where the half cell's flux passes through zero and its donor changes. The
solve then starts again from a bracketed surface pressure. With $P_s$ held the
other unknowns are solved, and the hydraulic residual alone is a function of
$P_s$ that rises through its root: it is bracketed from the reservoir's
pressure and the cell's, the bracket taken down to vacuum or doubled upward
where the root lies outside them, and reduced to the solve's tolerance by a
regula falsi that bisects every third iteration. That supplies a start and
nothing more: the root is the one the Newton solve qualifies from it by the
tests above. A hydraulic residual that changes sign nowhere on the extended
bracket, and a solve of the other unknowns that fails, are failures as
explicit as the first.

The thermal residual of a gas-free face is the balance divided by its local
scale: the largest of the applied and conducted fluxes at the iterate, of
1 W m⁻², and of the round-off of the conduction difference at $T_s$. Where
conduction is weak against the boundary flux ($k/d$ of order
$10^{-2}$ W m⁻² K⁻¹ or below under a temperature-dependent heat law), that
scale is the applied flux itself on either side of the root, so the scaled
residual stays near $\pm1$ away from it and no line-search step decreases
it. The solve then converges first on the balance divided once by its scale
at $T_{cell}$, and finishes on the local scale raised to the round-off of the
applied flux, $64\,\epsilon\,|T_s|\,|\partial q_{\mathrm{BC}}/\partial T_s|/\mathrm{tol}$:
near the root of a face heated at 1 MW m⁻² the applied flux is a difference
of absorbed and emitted fluxes near $9\times10^5$ W m⁻². A root the first
solve reaches is used as it is.

### 12.2.3 Derivatives and output

First derivatives are obtained from the implicit function theorem at the
qualified primal root. They include species/temperature coupling and blowing
properties, with deterministic primal branch choices. Degenerate channels and
vacuum branches have their stated explicit continuations (§9.7–9.8).
`get_boundary_exchange` reports the assembled fluxes, energy and local residual
and iteration counts; `BoundaryState` records thermal diagnostics.

---

## 12.3 Thermal boundary conditions

This section derives each concrete thermal BC, its physical meaning, and how it
plugs into §12.2. All flux laws are signed **positive into the domain**; the kernel
stores their negative along the outward normal (§12.1.3). A parameter written below
as a constant or a function of time may also depend on the face's position,
$p(\mathbf x_f,t)$, given as `AtFace` (§12.7.5).

### 12.3.1 `AdiabaticBC`

Perfect insulation: $q_{\text{BC}}=0$, $dq_{\text{BC}}/dT_s=0$. The surface energy
balance reduces to $q_{\text{cond}}=0$, hence $T_s=T_{\text{cell}}$ — the surface
floats to the temperature through which the cell conducts nothing across the face.
A bare `AdiabaticBC` is applied in closed form, without the Newton solve: the
outward energy flux is zero and the face temperature is $T_i-\chi d/k$ (§12.2.1), the
one a zero `HeatFluxBC` takes. On a line, and on the two-point path of a K-orthogonal
fixed mesh (§13.7.1), $\chi=0$ and it is the cell's temperature; elsewhere on a mesh of
more dimensions it departs from the cell's by the cross part, where the line from the
cell centre to the face centre is not along the normal. A face of a symmetry tag
(§12.7.6) reports its temperature by the same rule.
Typical for the substrate face in a cone-calorimeter idealization with a
well-insulated back. (`boundary_energy_flux`, `src/Kernels/thermal_boundary.jl`.)

### 12.3.2 `HeatFluxBC`

A prescribed flux $q_{\text{BC}}=q(t)$, constant (`HeatFluxBC{<:Real}`) or a
function of time (`HeatFluxBC{<:Function}`), independent of $T_s$ so
$dq_{\text{BC}}/dT_s=0$. Sign: positive $q$ heats the material. A bare `HeatFluxBC`
is applied in closed form: the balance $q(t) = k\,(T_s-T_{\text{cell}})/d$ is linear,
so the outward energy flux is $-q(t)$ and the face temperature is

$$
T_s = T_{\text{cell}} + \frac{q(t)\,d}{k},
$$

with $T_{\text{cell}}=T_i-\chi d/k$ on a mesh of more dimensions (§12.2.1).

(On a 1 cm slab of 10 cells with $k=0.2$ W·m⁻¹·K⁻¹ and the surface cell at 490 K,
`HeatFluxBC(3e4)` gives $T_s = 565$ K $= 490 + 3\times10^4\cdot 5\times10^{-4}/0.2$
and an outward flux of $-3\times10^4$ W·m⁻².) Inside a `CombinedThermalBC` it enters
the Newton solve with the pair $(q(t), 0)$.

> **$T_s$ is a half-cell extrapolation.** For a pure prescribed-flux boundary
> the face temperature is the linear extrapolation
> $T_s = T_{\text{cell}} + q''\,d/k$, which assumes
> the *entire* prescribed flux crosses the boundary half-cell by conduction.
> When a volumetric consumer sits inside that half-cell (a reaction zone under
> MW-scale flux, in-depth absorption), the reported $T_s$ is biased by up to
> tens of K at coarse resolution — a real but $n$-shrinking effect. It enters
> the Landau traveling-wave identity of V-CPL-02 through
> $v_{ss}(\text{measured}\ T_s)$: with the reaction zone under-resolved
> ($\Delta z \approx 2\delta_r$) the identity misses by ≈1.3 %, falling to
> ≈7×10⁻⁴ at $\Delta z \approx \delta_r$. (A *mesh-independent* residual
> of about 0.9 % has a different source, the wave-development transient of
> a uniform-$T_0$ start; the case measures after at least six development time
> constants to exclude it.) Interpret surface-temperature outputs under `HeatFluxBC`
> accordingly, and refine the near-surface mesh when $T_s$ itself is a target
> quantity.

---

### 12.3.3 `ConvectiveBC` (Newton's law of cooling)

$$
q_{\text{BC}} = h_{\text{conv}}(t)\,\bigl(T_\infty(t) - T_s\bigr),
\qquad
\frac{dq_{\text{BC}}}{dT_s} = -h_{\text{conv}}(t).
$$

Both $h_{\text{conv}}$ and $T_\infty$ may be constants, functions of $t$, or `AtFace`
functions of the face position and $t$ (§12.7.5), evaluated through `evaluate_param`;
the analogy film of the face's mass condition reads the coefficient bound at that face
(§12.4). The flux is positive (heating) when
$T_\infty>T_s$ and negative (cooling) otherwise, so for a hot surface in a cool
ambient this is a convective loss. Because the derivative is the constant
$-h_{\text{conv}}$, the contribution to the Newton residual is linear and exactly
resolved in a single step. (`surface_balance.jl`.)

**Blowing.** Each `ConvectiveBC` carries a model, default `NoBlowing()`.
The coupled boundary solve supplies signed outward species fluxes, surface
temperature and, when available, the solved surface composition. The model
returns $R_b=h_{eff}/h$, giving wall-film heat
$q_s=hR_b(T_\infty-T_s)$. Reservoir-control-surface heat then follows the
enthalpy conversion in §9.5. Relative mesh transport is handled separately.

For `CouetteFilm(λ)`,

$$
C=\sum_gJ_gc_{p,g}(T_s),\qquad
B=2\lambda C/h,\qquad R_b=\beta(B),\qquad
\beta(B)=\frac{B}{e^B-1},\quad\beta(0)=1.
$$

The classical factor is $\lambda=1/2$. The signed sum remains well defined
for counterflow, and suction enhances heat transfer. Zero net mass flow
need not give $C=0$ when species heat capacities differ. Surface heat
capacities give a frozen-property approximation for temperature-dependent
properties. The stable Taylor/exponential branches of `blowing_factor`
avoid cancellation at zero and overflow under strong blowing.

**Validity.** The bare coefficient is the inert-surface value. On an
outgassing face with $B=\dot m''c_{p,g}/h$ it overstates the exchange by the
factor $1/\beta(B)$: cone and gasification tests run at $B\approx1$–$4$
($\dot m''=10$–$30$ g·m⁻²·s⁻¹, $h=7$–$15$ W·m⁻²·K⁻¹), where
$\beta=0.05$–$0.6$ and the difference is $1$–$5$ kW·m⁻², $10$–$35\,\%$ of
the net surface flux and $10$–$30$ K in $T_s$; a coefficient fitted to one
phase of a test is wrong in the other, since $B\approx0$ before pyrolysis and
$B>1$ during it. The Couette film is itself validated only for light gases
over flat plates: within $8\,\%$ of the similarity solutions for laminar free
convection on a horizontal plate up to $B\approx1.2$ (Brouwers 1993), and
overstating the residual exchange by $1.2$–$1.7\times$ at $B=0.7$–$2$ in
forced laminar flow (Kays, Crawford and Weigand 2005, Table 19-1); beyond
$B\approx1$ the term is below $2\,\%$ of the incident flux and only its
suppression matters. No film law is validated for heavy volatiles pooling over
a horizontal face in a quiescent chamber, the regime the pooling model
approximates with constants fitted to a chamber CFD. `NoBlowing` is the
default because no blowing law is validated for these faces; its error is the
bounded quantity above, to be read with the uncertainty of $h$ itself
(§12.12). The mass film of the same face (§9.4.2) applies $\beta$ regardless,
so under `NoBlowing` the two films are not the same film; the suction branch
of the Couette factor is validated (Brouwers 1993) and is what pays for the
heating of gas drawn in (§9.5.1).

`PropertyRatioFilm(free_stream; n_Γ)` modifies the free-stream Couette
parameter using $(\Gamma_\infty/\Gamma_g)^{n_\Gamma}$, where $\Gamma=k/c_p$.
The outgoing mixture uses mass-weighted heat capacity and Wilke conductivity.
`PoolingFilm(free_stream; n_Γ,n_D,g,ψ0,Λc,Λw)` additionally applies a pooling
factor $\psi$, the share of the no-outflow exchange the face keeps, and returns
$R_b=\psi\beta(B_\Gamma/\psi)$:

$$
\psi=\psi_0+\frac{1-\psi_0}{1+\exp[-(\Lambda-\Lambda_c)/\Lambda_w]},
\qquad
\Lambda=\frac{1-(M_{\text{face}}/T_s)(T_\infty/M_\infty)}{1-T_\infty/T_s},
$$

with $M_{\text{face}}$ the molar mass of the gas on the face. $\Lambda$ is 1
for the free stream alone on the face, where the default constants give
$\psi=0.999$, and 0 for face gas as dense as the incoming free stream; a face
no hotter than the free stream keeps $\psi=1$. On a face with a solved mass
film the composition, and $\psi$ from it, come from the model's own molar film
(§9.4.2): heat and gas exchange share $\psi$, and $R_b$ is continuous through
zero net outflow, where it equals $\psi$, while the property ratio in
$B_\Gamma$ changes its slope there. Without a solved film each leaving species
is taken to cross the film on its own, through stagnant free-stream gas:

$$
x_k=\frac{J_k/M_k}{n_t}\left[1-\exp\!\left(-\frac{M_\infty n_t}{\psi\,\mathcal{G}\,s_k^{\,n_D}}\right)\right],
\qquad
n_t=\sum_l\frac{J_l}{M_l},
\qquad
s_k=\frac{D_{k,\infty}\,(\rho c_p)_\infty}{k_\infty},
$$

with $M_{\text{face}}=\sum_kx_kM_k+(1-\sum_kx_k)M_\infty$ and every property at
$T_s$, held inside the ranges of the gas data, $D_{k,\infty}$ and
$\alpha_{\text{th},\infty}$ at one common temperature; $D_{k,\infty}$ is the
species' own or the Fuller correlation in its original form (Fuller, Schettler
and Giddings 1966), the form of the chamber CFD. $\psi$ and the face fractions
are solved together, the mean of the
ratios at the extreme roots is taken where two are self-consistent, and the
free-stream species must not cross the face. For one volatile with no net
free-stream flux the two forms are the same equation. The defaults are the
CAPA chamber's, from its CFD: $\mathcal{G}=0.0109$ kg·m⁻²·s⁻¹, measured with
tracers at 1.13–1.22 times the analogy value $h/\bar c_{p,\infty}$ because the
insulation ring warms the purge gas at the face edge and lowers the heat
exchange there without changing the gas exchange; $n_D=0.6$, measured 0.58,
between the surface-renewal exponent 1/2 and the Chilton–Colburn 2/3; and
$\psi_0=0.577$, $\Lambda_c=0.383$, $\Lambda_w=0.102$, fitted to 43 runs.
$\mathcal{G}$ and the switch belong to the apparatus, as $h$ does, and so does the face:
the model is that of the flow over the apparatus's upward sample face. On a mesh of
more dimensions `setup` applies a pooling film only on a tag whose every face looks
along the mesh's last coordinate direction, the outward normal's last component at
least $1-10^{-8}$, and refuses it elsewhere ("the pooling film of :… is the model of an
apparatus's upward sample face: on a mesh of … dimensions it applies on a flat tag that
looks along the last coordinate direction, and the face … does not"), and on every tag of
such a mesh that moves (§9.4.2); on a line either
end may carry it. `volatiles`
gives the outflow as one lumped `GasSpecies`, whose molar mass and diffusivity
stand for every gas component other than the free stream in $M_{\text{face}}$
and in the film. The empirical extensions of the film balances are the
property-ratio interpolation in $B_\Gamma$, each species diffusing through the
free stream alone, one $\psi$ for heat and gas, and the logistic switch.

Without a solved film both empirical models support outward products or pure
free-stream suction and diagnose unsupported mixed counterflow; on a solved
film they accept any flux pattern against a reservoir of their free-stream gas
alone (§9.5.2). Their fitted parameters describe the external apparatus, not
pore transport. The signed Couette model supplies the counterflow closure
without those empirical composition assumptions.

`FunctionBlowing(f)` evaluates `f(face,h,T_inf)` with signed species fluxes,
surface temperature, material properties and the available surface composition.
Each convective member of a combined condition applies its own model. The
coupled root's Jacobian and implicit derivatives include the full dependence
of mass flux and film response on the solved state (§12.2).

`BoundaryState` records `blowing_mcp`, `blowing_ratio`, `pooling_factor`,
`face_fraction` and `face_buoyancy`. Saved solution fields include
`surface_blowing_ratio`, `surface_pooling_factor`, `surface_face_fraction`,
`surface_face_buoyancy` and per-tag `boundary_blowing_ratio`. Inspect
`get_boundary_exchange` for the actual transmitted species and energy fluxes.
The types and gas data are in `src/Materials/blowing_models.jl`; evaluation
is in `src/BoundaryConditions/blowing.jl`.

### 12.3.4 `RadiativeBC` (gray surface exchange with surroundings)

$$
q_{\text{BC}} = \varepsilon\,\sigma\,\bigl(F\,T_\infty^4 - T_s^4\bigr),
\qquad
\frac{dq_{\text{BC}}}{dT_s} = -4\,\varepsilon\,\sigma\,T_s^3,
$$

with the Stefan–Boltzmann constant $\sigma=5.670374419\times10^{-8}$ W·m⁻²·K⁻⁴
(`src/Materials/constants.jl`, exported as `STEFAN_BOLTZMANN`). The fields are: the
**view factor** $F\in[0,1]$ from the surface to the surroundings at $T_\infty$
(default $1$), which scales the irradiation received from them and never the
emission — the surface emits $\varepsilon\sigma T_s^4$ into its whole hemisphere
whatever it faces, and a source filling the rest of the hemisphere (a heater)
is supplied through a `RadiativeFluxBC` with its own view factor folded into
the flux; a cone flux set with a water-cooled gauge at ambient already reads
$G-\sigma T_\infty^4$ over the full hemisphere, so the cone calorimeter is
modelled with $F=1$ — the **emissivity** $\varepsilon$
(either a supplied constant or function of the surface temperature, evaluated at the
trial clamp of the iterate, an `AtFace` of the face position and time (§12.7.5), or,
when `nothing`, the composition-weighted $\varepsilon_{\text{eff}}$ of §5.8.1), and the surroundings temperature
$T_\infty$. This term is the surface's own re-radiation to and absorption from a
gray environment; it is the dominant cooling mechanism for a hot pyrolyzing
surface. Its quartic temperature dependence is why the face temperature, not the
cell-center temperature, must enter it (§12.1.1). This is the condition under
`SURFACE_ABSORPTION` (`surface_balance.jl`). Under `RADIATIVE_TRANSFER` it contributes
zero to the surface balance: the surroundings' $F\sigma T_\infty^4$ enters the diffuse
radiation arriving at its face, which crosses the interface at the cell's
$\varepsilon_{\text{eff}}$, and the solid's emission leaves through the same interface
from the radiation rows; a `RadiativeBC` with its own `ε` is refused there (§8.4.1,
§8.5.1).

The displayed slope holds emissivity fixed. If emissivity depends on surface
temperature, the full derivative additionally contains
$\sigma\varepsilon'(T_s)(F\,T_\infty^4-T_s^4)$. The surface-root Jacobian and
its implicit derivative include that term by differentiating the flux residual.
The low-level flux helper also returns a frozen-coefficient slope; this slope
is not used to differentiate the qualified surface root.

### 12.3.5 `RadiativeFluxBC` (external incident radiation; model-dependent)

This BC represents incident radiation from an *external* source (cone heater,
furnace, radiant panel) — not the surface's own emission. The absorbed fraction is
$a_s\,q_{\text{inc}}$, where $q_{\text{inc}}=$ `flux` (constant or $q(t)$) and
the absorptivity $a_s$ (keyword `absorptivity`) is either supplied (a constant or a function of $t$) or,
when `nothing`, the mixture surface absorptivity $a_{\text{eff}}$, which equals
$\varepsilon_{\text{eff}}$ by Kirchhoff's law unless a component sets its own
`absorptivity` (§5.8.2).

Its behavior is **dispatched on the `radiation_model`** passed to `solve` or
`setup` (default `SURFACE_ABSORPTION`; Chapter 8). The crucial design point is that
incident radiation must be deposited exactly once:

- **`SURFACE_ABSORPTION`** treats the radiation as a *surface* heat flux. The
  Newton solve receives
  $$q_{\text{BC}} = a_s\,q_{\text{inc}}(t), \qquad dq_{\text{BC}}/dT_s = 0,$$
  so the absorbed flux enters the surface energy balance and raises $T_s$ above
  $T_{\text{cell}}$ when there is net heating. A direct call of
  `solve_boundary_temperature!` defaults its `radiation_model` keyword to
  `SURFACE_ABSORPTION`.
- **`RADIATIVE_TRANSFER`**: the radiation crosses the exposed face and is absorbed
  *in depth* by `RadiativeTransferKernel`, through face fluxes that are algebraic
  unknowns of the state (§8.3). How it enters is set by the condition's
  `distribution`: `Diffuse()` (the default) adds $q_{\text{inc}}$ to the diffuse
  radiation arriving at the face, which crosses at the first live cell's
  $\varepsilon_{\text{eff}}$; `Collimated()` and `Cone(θ₁, θ₂; directions)` enter as
  beams with the absorbed flux $a_s\,q_{\text{inc}}(t)$, $a_s$ the condition's own
  absorptivity or that of the first live cell (§8.4.2). To avoid double-counting, the
  condition contributes nothing to the surface balance,
  $$q_{\text{BC}} = 0, \qquad dq_{\text{BC}}/dT_s = 0 .$$

Under `RADIATIVE_TRANSFER` the diffuse members of a condition add to the arriving
diffuse radiation and each collimated or cone member adds its own beams.
`setup` refuses, under `RADIATIVE_TRANSFER`: an `absorptivity` on a diffuse member, and
any diffuse member on a material where a component sets `absorptivity` (diffuse
radiation enters at the emissivity, §8.4.2); collimated or cone members on both
ends of the line; cylindrical and spherical coordinates (§8.4.4). The beams enter at
the end whose condition carries them, the column's entry (§8.4.1); a diffuse member
on the other end, the back, makes it an open gray interface (§8.4.3).

A note on consistency. The surface balance applies $a_s q_{\text{inc}}$ as a
boundary flux under `SURFACE_ABSORPTION`, and no volumetric source exists under that
model, so the energy enters once, through the face; only `RADIATIVE_TRANSFER` routes
it through the volume, and only then is the boundary flux suppressed. The diagnostic
decomposition `compute_boundary_heat_fluxes` follows the *same* dispatch: its `net`
is the flux the balance actually applies — $a_s q_{\text{inc}}$ is inside `net`
under `SURFACE_ABSORPTION` and absent under `RADIATIVE_TRANSFER`, where the radiation
crossing the faces is reported separately as `extras.radiation_absorbed`,
`radiation_emitted` and `radiation_back` (§8.5.2, §12.9.1). The number called
absorptivity means two things: under `SURFACE_ABSORPTION` it is the absorptivity of an
opaque face to the heater's spectrum (§5.8.2); under `RADIATIVE_TRANSFER` it is the
fraction of a beam that enters the medium, $1-\rho_s$ with $\rho_s$ the surface
reflectance ($0.04$–$0.08$ for PMMA, $n\approx1.49$), the absorption coefficient of
§5.8.3 doing the absorbing.

> **Implementation note.** `RadiativeTransferKernel(topology, geometry, bc_set,
> material)` (`src/Kernels/radiative_transfer.jl`) collects the entry condition's
> diffuse members (`incoming_radiation`) and its beam members (`BeamSource`, one row
> per direction) and evaluates them at the time of each residual evaluation, bound at
> the exposed face (§12.7.5). The
> surface balance receives the radiation model from the thermal boundary kernel, which
> `setup` builds with the solve's `radiation_model`.

### 12.3.6 `DirichletThermalBC` (prescribed surface temperature)

A prescribed surface temperature $T=T_{\text{bc}}(t)$ is enforced by one of two
mechanisms, selected by how the BC appears, rather than by an algebraic
constraint:

1. **Bare, in closed form** (`boundary_energy_flux`,
   `src/Kernels/thermal_boundary.jl`): a bare `DirichletThermalBC` bypasses the
   Newton solve. The surface temperature is the prescribed value,
   $T_s = T_{\text{bc}}(t)$, and the conducted flux follows directly,
   $$q_{\text{cond}} = k\,\frac{T_{\text{bc}} - T_{\text{cell}}}{d},
   \qquad F^E_f = -q_{\text{cond}} = k\,\frac{T_{\text{cell}} - T_{\text{bc}}}{d}$$
   along the outward normal, with the same distance $d$ as the Newton path. (A face
   held at 600 K over a 490 K cell, $k = 0.2$ W·m⁻¹·K⁻¹, $d = 0.5$ mm, conducts
   $44\,000$ W·m⁻² inward: outward flux $-44\,000$ W·m⁻².) The saved solution reports
   $T_{\text{bc}}$ as the surface temperature and the conducted flux as the net
   surface flux. On a mesh of more dimensions the conducted flux carries the cross part
   of §7.1.3 (none on the two-point path of a K-orthogonal fixed mesh, §13.7.1, where
   $k$ is the normal conductivity alone), read with the cell's gradient; under the
   material's frames it reads the
   derivative of the prescribed temperature along the face in its place, and the cell's
   gradient is fitted to second order (§7.1.3, §13.6.4).
2. **Nested inside a `CombinedThermalBC`**, in the Newton solve
   (`surface_balance.jl`): a penalty "flux" with a very large conductance,
   $$q_{\text{BC}} = h_{\text{large}}\,(T_{\text{bc}} - T_s),\qquad
   dq_{\text{BC}}/dT_s = -h_{\text{large}}, \qquad h_{\text{large}}=10^{8}
   \;\text{W}\,\text{m}^{-2}\,\text{K}^{-1}.$$
   The large slope drives $T_s\to T_{\text{bc}}$ in one step, with the face missing
   the prescribed value by $q_{\text{cond}}/h_{\text{large}}$: in the example above,
   with a convective member of zero coefficient added, $T_s = 599.99956$ K, a miss of
   $4.4\times10^{-4}$ K at 44 kW·m⁻². The value $10^8$ pins $T_s$ to $T_{\text{bc}}$
   within that margin while keeping the iteration well conditioned (a still-larger
   penalty would degrade conditioning with no accuracy benefit).

The penalty is less clean than a direct constraint; it is used only where the
prescribed temperature is combined with other conditions, and it is robust in
practice because the prescribed temperature pins the boundary tightly.

### 12.3.7 `CombinedThermalBC` (additive superposition)

Real surfaces experience several mechanisms at once. The `+` operator builds an
additive composite, e.g. the canonical cone-calorimeter top BC

```julia
bc = RadiativeFluxBC(50e3) +              # absorbed incident cone flux
     RadiativeBC(ε = nothing, T_inf = 300.0) +   # surface re-radiation loss
     ConvectiveBC(h = 10.0, T_inf = 300.0)       # convective loss
```

Fluxes and derivatives sum termwise,

$$
q_{\text{BC}} = \sum_m q_{\text{BC},m}(T_s,t),\qquad
\frac{dq_{\text{BC}}}{dT_s} = \sum_m \frac{dq_{\text{BC},m}}{dT_s}.
$$

The sum is built by a `@generated` function that unrolls the tuple at compile time
for type stability (`surface_balance.jl`). Because the radiation model can affect a
`RadiativeFluxBC` member, the combined evaluator threads `radiation_model` through
to every child, and each convective child applies its own blowing model. The `+`
operator overloads handle every nesting case (BC+BC, combined+BC, BC+combined,
combined+combined) so associativity holds (`boundary_conditions.jl`). A combination
always goes through the Newton solve, even when every member is one of the
closed-form conditions of §12.3.1, §12.3.2 and §12.3.6.

---

## 12.4 Mass and reservoir boundary conditions

`ImpermeableBC()` gives zero species flux. `MassFluxBC(fluxes=(gas=...,...),
inflow_temperature=(gas=...,...))` prescribes named outward mass fluxes in
kg/(m² s); each negative flux needs its incoming temperature.

`GasReservoir(P=...,T=...,mole_fractions=(gas=...,...))` defines pressure [Pa],
incoming temperature [K] and normalized named gas mole fractions. Values that
depend on the time, or on the face position and the time (`AtFace`, §12.7.5; one
`AtFace` returns the whole named tuple of mole fractions), are permitted and
checked when evaluated, at the start of the time span at each face of the tag. Only an explicit vacuum
`P=0` may omit composition. `AmbientGasBC(reservoir;film=AnalogyFilm())`
connects the complete state to the pore path through the mass film of §9.4.2
and permits both ingress and escape.

`AnalogyFilm(;Le=1.0)`, the default, takes the film conductance from the
face's `ConvectiveBC` by the heat–mass transfer analogy; where the face has no
convective condition, or the reservoir is a vacuum, it is absent and the
reservoir is in direct contact. `MassTransferFilm(g)` gives the conductance
explicitly in kg/(m² s), as a number, a temperature law, or an `AtFace` of the
face position and time: zero conductance
permits only donor bulk flow, infinite conductance fixes composition.
`film=nothing` selects direct contact. Pressure, species and thermal equations
are solved consistently. These conditions do not combine with `+`; one closure
is assigned to each tag.

For a material with a phase change the film exchanges its vapour in both directions:
the face dries toward a reservoir drier than the pores and takes up vapour from a
wetter one. A humid reservoir names the vapour at
$x_{v,\infty} = \mathrm{RH}\,p_{\text{sat}}(T_\infty)/P$ (§9.4.1); `setup` warns when the
reservoir of an open condition (`AmbientGasBC`, `ConvectivePressureBC`) on such a material
does not name it, since the face is then a perfectly dry sink. A reservoir that names it
at a mole fraction of zero is dry on purpose.

A boundary face whose cell holds no gas (§12.8.4) exchanges none, whatever its mass
condition: it takes its thermal condition alone, as an impermeable face does, and
solves no surface composition (`solved_surface_fractions` returns `nothing` there).
A tag may therefore span cells that hold gas and cells that do not, its open faces
exchanging and its closed ones not.

These conditions apply on every boundary tag of a mesh, as the thermal conditions do:
one gas binding per tag (§12.7.3), a tag the set does not name being impermeable. On a
mesh of more dimensions that carries gas, a fixed one or one of two dimensions that the
column closure moves, the sides of a box, the circles of an annulus and the
outer face of a meridian section exchange gas as the end of a line does, each face
through the half path from its cell's centre over the centre-to-face distance along the
normal, its parameters bound at the face (§12.7.5). Under the material's frames each
transport coefficient of the boundary cell is its coefficient along the face normal,
$\sum_a c_a(\mathbf p_a\cdot\hat{\mathbf n})^2$ over the material axes (§13.7.2), and the
face conducts as §12.2.1 states.

---

## 12.5 Pressure-gradient and hydraulic-resistance boundaries

`NeumannPressureBC(gradient=...,T=...,mole_fractions=...)` sets the outward
pressure gradient [Pa/m] and provides the species composition and incoming
energy state. The surface pressure is the cell pressure plus gradient times
the current centre-to-face distance along the normal, and physical accepted
pressures must be nonnegative.

`ConvectivePressureBC(reservoir;resistance=...,flow=:darcy_velocity,film=AnalogyFilm())`
solves $P_s-P_\infty=R_h f$. The flow is Darcy velocity [m/s] or total mass
flux [kg/(m² s)] for `:mass`. Resistance is finite and nonnegative, a constant,
a law of the surface temperature, or an `AtFace` of the face position and time,
with units pressure divided by the chosen flow. A zero resistance fixes surface pressure. The complete reservoir and
the film provide species and energy closures in either direction. These
pressure conditions are valid with either transport model.

---

## 12.6 Mesh-motion boundary conditions (ALE)

On a moving mesh (`use_ale = true`; Chapter 11) the node positions $z_n$ are
differential unknowns and the node velocities algebraic ones (where a closure moves a mesh
of more dimensions, one multiplier per cell in their place, §11.3.5), and the mesh-velocity
boundary treatment is **fixed by the formulation, not user-configurable**: the
mesh's pinned node — on a line the back node, $z=0$ — is at rest, $0=w_1$, and on a line
every other node velocity follows from the balance rows of the cells,
$0 = A_{i+1}(w-c)_{i+1} - A_i(w-c)_i - (\theta_i-\theta_A)V_i$ (`BalanceRowClosure`,
§11.3.2), which on a planar line without a correction is the recursion
$w_{i+1} = w_i + (\theta_i - \theta_A)\,\Delta z_i$ (Chapter 10). The exposed surface
node is an end node, where the correction vanishes (§11.7.4), so it is always
material-following (Lagrangian) — it recedes or expands with the integrated strain.

Mesh motion has no condition types of its own. `BoundaryConditionSet` holds thermal and
mass conditions and symmetry tags (§12.7.6); a symmetry tag is a declaration of the thermal
problem that also keeps its plane in place on a moving mesh. What a user chooses is
`use_ale` (without it every node is pinned and the geometry never changes), the mesh itself
(`line_mesh` pins its first node; the meshes of more dimensions pin the nodes of the tags in
`pinned`: by default a box those of the side its columns start from, unless that is the
axis, `cell_mesh` those of `:bottom` where the mesh has it, and the polar meshes none
(§13.9.6, §13.9.7); `fixed = true` pins every node), the `lagrangian` nodes that always
move with the solid (layer interfaces; §11.7.4), and on a mesh of more dimensions `closure`
and `slip` (§11.3.5); `PrescribedCorrection` prescribes every node's velocity for verification
(§11.7.7). On a mesh of more dimensions the radial component of each node on the axis of a
meridian section and the normal component of each node of a symmetry tag are held at zero,
under either closure, whatever the plane's angle, and under a prescribed velocity; under the
column closure every node keeps to its column besides, and every line of nodes along the
columns is held at one end (§11.3.5). On a line the balance rows need exactly one pinned
node, at an end of the line.
See Chapter 11 for the full mesh-velocity derivation and the geometric conservation law.

---

## 12.7 The `BoundaryConditionSet` container

### 12.7.1 Structure and tag keying

All boundaries are bundled into a single type-stable container
(`boundary_conditions.jl`):

```julia
struct BoundaryConditionSet{TT<:NamedTuple,MT<:NamedTuple}
    thermal::TT                 # NamedTuple{tags, Tuple{<:AbstractThermalBC,...}}
    mass::MT                    # NamedTuple{tags, Tuple{<:AbstractMassBC,...}}
    symmetry::Vector{Symbol}    # the tags of planes the solution is even across
end
```

Each boundary tag the set names maps to exactly one thermal BC and one mass BC;
the set holds exactly the tags it names. A boundary tag of the mesh that it does
not name under `thermal` or `mass`, a symmetry tag among them, is adiabatic and impermeable:

$$
\texttt{thermal\_condition}(\mathcal B,\tau) =
\begin{cases} \mathcal B.\texttt{thermal}[\tau] & \tau \text{ named},\\ \texttt{AdiabaticBC()} & \text{otherwise},\end{cases}
\qquad
\texttt{mass\_condition}(\mathcal B,\tau) =
\begin{cases} \mathcal B.\texttt{mass}[\tau] & \tau \text{ named},\\ \texttt{ImpermeableBC()} & \text{otherwise}.\end{cases}
$$

The kernels read a tag's conditions through these two functions, so a tag's name
decides nothing of its conditions: a line tagged `:front` and `:rear`, a
quadrilateral mesh tagged `:hot` and `:cold`, and a line with the default
`:bottom` and `:top` are keyed the same way. Two kinds of tag are read apart from
their conditions, both on meshes of two or three dimensions: a symmetry tag of the
set, whose cells take the mirror datum in their gradient fits, and the axis of a
meridian section, the faces `cell_mesh` tags `:axis`, which take no condition at
all, their area being zero (§12.7.6). Storing the BCs in a typed `NamedTuple` (rather than, say, a
`Dict`) means a symbol lookup compiles to a direct field read and every
condition's type is known statically; the lookup of an unnamed tag returns a
constant of a known type as well.

### 12.7.2 Constructor, defaults, and validation

The keyword constructor (`boundary_conditions.jl`),
`BoundaryConditionSet(; thermal = (;), mass = (;), symmetry = ())`, stores the given
NamedTuples as they are. It **validates** that every thermal payload is an
`AbstractThermalBC` and every mass payload is an `AbstractMassBC`, throwing an
`ArgumentError` if a BC was placed in the wrong slot. `symmetry` is a tag or a
collection of tags, each a `Symbol`, kept once each; a symmetry tag that is also named
under `thermal` or `mass` is refused, a symmetry plane being adiabatic and impermeable.
The positional `BoundaryConditionSet(thermal, mass)` holds no symmetry tag. The empty set is the inert
closure: every face adiabatic and impermeable, a column that neither gains
energy nor loses mass. The set is checked against the mesh by
`check_condition_tags` in `validate_problem` and in `setup` (the thermal boundary
kernel's constructor): a tag either kind or the symmetry list names that is not a
boundary tag of the mesh is refused, the message naming it and the mesh's tags
(`:interior`, the tag of the interior faces, is not a boundary tag). No tag is
required of a mesh. On a meridian section `setup` refuses a set that names the axis
tag under `thermal` or `mass` ("its faces have no area") or as a symmetry tag (the
axis is a symmetry line of the mesh already).
`validate_problem` also binds reservoir species names to the material's gas
components and checks every gas boundary complete at the start of the time span,
a condition with face parameters at each face of its tag (§12.7.5).

### 12.7.3 Typed bindings and patches

The thermal boundary kernel holds one patch per boundary tag of the mesh, with
the condition `thermal_condition(bc_set, tag)`, and, for a material with gas, one
gas binding per tag with `mass_condition(bc_set, tag)`, on every mesh. Setup binds the gas
species names and molar masses once and, where the gas transport reads the material's
frames (§13.7.2), the frames and the material along each axis, from which each face of the
tag takes its coefficients along its normal. Boundary patches follow the live face of
each tag after deactivation; flux orientation is converted to the stored
mesh-face orientation before the row scatter.

---

### 12.7.4 Constructor parameter validation

Individual BC constructors optionally validate their physical parameters at build
time (`validate_bc_params`, `boundary_conditions.jl`): $h\ge0$, $T>0$ K,
$\varepsilon\in[0,1]$, $F\in[0,1]$, $a_s\in[0,1]$. Gas boundary constructors
validate their own nonnegative pressure and conductance, positive temperature,
and normalized composition; positive-pressure reservoirs require composition.
Function-valued parameters cannot be checked at construction and are skipped
(`_get_scalar_value` returns `nothing` for functions, property functions and
`AtFace` parameters).

### 12.7.5 Parameters of position and time

A boundary parameter may depend on the position of its face as well as on the
time: `AtFace(g)` (`src/BoundaryConditions/face_parameters.jl`) holds a function
$g(\mathbf x,t)$ of the face centre $\mathbf x$ at the current node positions (a
number on a line, an `SVector` on a mesh of more dimensions, $(r,z)$ on a meridian
section; on a polar mesh the centre of a face on a circle is its chord's midpoint,
inside the circle) and the time $t$. It
is accepted wherever a parameter may be a number or a function of time:
`HeatFluxBC`'s `flux`; `ConvectiveBC`'s `h` and `T_inf`; `RadiativeBC`'s `ε`,
`T_inf` and `F`; `DirichletThermalBC`'s `T`; `RadiativeFluxBC`'s `flux` and
`absorptivity`; `GasReservoir`'s `P`, `T` and `mole_fractions` (one `AtFace`
returning the whole named tuple); `NeumannPressureBC`'s `gradient`, `T` and
`mole_fractions`; the entries of `MassFluxBC`'s `fluxes` and
`inflow_temperature`; a `MassTransferFilm`'s conductance; and
`ConvectivePressureBC`'s `resistance`. An emissivity, a film conductance or a
hydraulic resistance given as `AtFace` depends on the face and the time in place
of the surface temperature $T_s$, which their plain laws read, so its
$\partial/\partial T_s$ in the surface balance is zero.

**Binding.** At every face $f$ a condition applies on, the kernel binds it before
evaluating it: `bind_face(bc, x_f, t)` rebuilds the condition with every `AtFace`
replaced by a `FaceValue` holding $g(\mathbf x_f,t)$, which `evaluate_param` and
`evaluate_param_T` (§4.7) return as they return a number. Whether a condition
holds an `AtFace` is a constant of its type (`face_dependent`), so a condition
without one is passed on unread and its residual is the plain one, bit for bit.
On a fixed mesh $\mathbf x_f$ is the plain centre of the face at the reference
positions. On a moving mesh it is the centre the state's node positions give
(guarded on a collapsing face, §13.2.4),
so in the Jacobian passes it carries the derivatives of the node positions, and
the derivative of the bound value,

$$
\frac{\partial g(\mathbf x_f,t)}{\partial x_k}
= \nabla_{\mathbf x} g(\mathbf x_f,t)\cdot\frac{\partial \mathbf x_f}{\partial x_k},
$$

enters the face's rows with every other dependence on the node positions $x_k$.
The local surface solves (§12.2) find their primal root with the condition's
plain values (`primal_face`) and differentiate the converged equations with the
dual ones, so the implicit derivative of §12.2.3 holds this term too. The
diagnostic heat-flux decomposition of the solution binds each face the same way
(§12.9.1). Where the conduction takes the material's frames (§7.1.3), on a moving mesh and on
a fixed one off the two-point form, the prescribed
temperature of a `DirichletThermalBC` given as `AtFace` is also differentiated in position
at the face centre, by forward-mode differentiation of $g$, for its derivative along the
face, so its function must accept dual numbers in $\mathbf x$.

Under radiative transfer the entry's condition and its beam sources are bound
at the exposed face, and an open back's condition at the back face (§8.4); the
tolerance scale of the radiation rows samples them at the faces' initial
centres (§8.7.3).

**Validation.** A mass condition with `AtFace` parameters is checked face by
face: `mass_conditions_at(mesh, bc_set, tag, t)` binds it at each face of the tag,
at the face's reference centre and the start of the time span, and
`validate_problem` and `setup` validate each binding as they validate a constant
condition (a complete reservoir, a non-negative pressure, named species of the
material). The warning for a reservoir that does not name the vapour of a phase
change reads each face too.

**Time.** A condition that holds an `AtFace` counts as reading the time
(`reads_time`), whether or not $g$ reads $t$: the time derivative of the
right-hand side is then the finite difference of §15.5.1, not zero.

### 12.7.6 Symmetry faces and the axis

**Symmetry tags.** `BoundaryConditionSet(…; symmetry = (:left,))` declares the boundary
tags of planes the solution is even across, a half domain's mid-plane for one. Such a tag
takes no condition: `thermal_condition` and `mass_condition` return `AdiabaticBC()` and
`ImpermeableBC()` for it, as for a tag the set does not name, so the thermal boundary
kernel writes zero flux through its faces and, as each face's temperature, the one through
which the cell conducts nothing (§12.3.1): the cell's own on the two-point path of a
K-orthogonal fixed mesh (§13.7.1), where no cross part is formed. What it adds is in the
gradient fits, where the conduction fits gradients (off the two-point path): on a mesh of
two or three dimensions every cell with a face of the tag takes its mirror neighbour's
datum $\hat{\mathbf n}\hat{\mathbf n}^{\mathsf T}$, with no right-hand side (§7.1.3,
§13.6.4). The mirror image of the cell across the plane has
the cell's temperature and, where $\hat{\mathbf n}$ is a principal direction of the cell's
tensor at the face, the cell's tensor, so the datum is the one the full domain's neighbour
across the plane would give, and the half domain's rows are the full domain's. With one
conductivity per cell every direction is principal. Under the material's frames `setup`
therefore requires, in either form of the conduction, each face's normal to be a principal
direction of the frame there,
of the in-plane projector of every group of axes that share a conductivity law or, where
gas moves, a gas transport law within
the absolute tolerance $10^{-8}$, and of the tensor at the start within $10^{-8}$ of
$\lvert\mathbf K_{i,f}\hat{\mathbf n}\rvert$, and refuses the problem otherwise, naming the
face and its tag (§7.1.3): a plane normal to an axis of the material passes, one oblique
to two axes of different laws does not. On a moving mesh the tag keeps its plane: its
faces must share one normal, and the velocity component along it is held at zero at each of
its nodes. The plane may lie at any angle under either closure (§11.3.5), but under a lateral
shrinkage law (§11.3.3) and under a prescribed mesh velocity (§11.7.7) its normal must be a
coordinate axis. On a line, where no gradient is fitted, a symmetry tag is an adiabatic,
impermeable tag like one the set does not name, on the same code path.

**The axis.** On a meridian section (§13.2.6) `cell_mesh` tags `:axis` every boundary face
whose nodes all lie at $r=0$, without calling `tag` for it, and refuses a `tag` that returns
`:axis` for another face; `box_mesh` with its first radius at zero tags its side there
`:axis` in place of `:left`. `axis_faces(topology)` lists these faces, and is empty on
every other mesh, where `:axis` is an ordinary tag name. An axis face has area and sweep
vectors exactly zero and the normal of its edge, $(-1,0)$, all finite with finite
derivatives (§13.2.6). It takes no condition: `setup` refuses a set that names the axis
tag under `thermal` or `mass`, or as a symmetry tag, the axis being a symmetry line of the
mesh already. The thermal boundary kernel keeps the axis faces under the adiabatic closed
form, zero flux and the face temperature of §12.3.1, so no surface balance is solved
there and every flux times the zero area is exactly zero. The cells on the axis take the
mirror datum in their fits where the conduction fits gradients; under the material's
frames the radial direction must be a
principal direction at the axis faces, of every group's projector (of the gas transport's
groups too, where gas moves) and of the tensor at
the start, by the tests and tolerances of a symmetry face, and the azimuth one at every
face of the section (§7.1.3). The relative fluxes of a moving meridian section carry
nothing through an axis face (§11.6.5), and the radial component of every axis node is
held at zero (§11.3.5).

**What the axis reports.** `sol.boundary_area[:axis]` is zero at every time, and the
per-tag means over the axis take the plain mean of its faces (§12.9.1): `boundary_T[:axis]`
is the mean of the axis faces' temperatures (§12.3.1), on rectangles the mean temperature
of the cells on the axis, each at its centre, at $r=\Delta r/2$ rather than on the axis,
from which it differs by $T''\Delta r^2/8$ for a field
even in $r$. `boundary_distribution(sol, :axis; snapshot)` gives those cells' temperatures
face by face, each with zero `area`, and `boundary_position[:axis]` reads $-0$. The surface
series divide by the surface's area, so `solve` and `series_tags` refuse `surface = :axis`;
the back series are means, so `back = :axis` is accepted and reads the axis cells'
temperatures.

---

## 12.8 Initial conditions

### 12.8.1 The state seed

The initial state is specified by a temperature closure $T_{\text{initial}}(z)$
and per-component concentration closures $\xi_{j,\text{initial}}(z)$ on the problem,
evaluated at each cell center $z_i^c$ of the mesh's reference positions by
`initial_fields(problem)` (`src/Problem/initial_conditions.jl`):

$$
T_i(0) = T_{\text{initial}}(z_i^c), \qquad
\xi_{j,i}(0) = \xi_{j,\text{initial}}(z_i^c), \quad j=1,\dots,N_C .
$$

On a line $z_i^c$ is the scalar midpoint of the cell (on meshes of more dimensions
the centroid, an `SVector`; on a meridian section the centroid of the cell's section,
not weighted by the radius, so a field that varies with $r$ is sampled there and a
cell's initial inventory is that sample times the cell's volume of revolution, which
differs from the field's integral over the cell at second order, §13.2.6). The mesh holds no state: `setup` (which `solve` calls)
evaluates the fields of the problem every time, forms the initial inventories
$m_{j,i}(0) = \xi_{j,i}(0)\,V_i(0)$ from the reference cell volumes and the energy
state from $T_i(0)$ (the temperature, or the inventory $H_i=\sum_j m_{j,i}h_j(T_i)$
under `energy_state = :enthalpy`), writes the history pair under a lateral law
(§12.8.3) and the node positions on a moving mesh, and then sets the algebraic
unknowns consistent with them (`consistent_state!`: the area and lateral rate,
the radiative face fluxes, the node velocities or the cells' multipliers; §15.4). For
example:

```julia
using Pyrolysis
using Pyrolysis.Problem: initial_fields, linear_profile

slab = SolidComponent(:slab, ρ = 1000.0, c = 1500.0, k = 0.2, ε = 0.9)
problem = PyrolysisProblem(
    mesh = uniform_mesh(0.01, 4),
    material = Material(name = :inert, components = (slab,), reactions = ()),
    bc_set = BoundaryConditionSet(thermal = (top = HeatFluxBC(1e4), bottom = AdiabaticBC())),
    T_initial = z -> linear_profile(z; z_min = 0.0, z_max = 0.01,
                                    value_min = 300.0, value_max = 400.0),
    tspan = (0.0, 1.0),
)
T0, ξ0 = initial_fields(problem)
```

gives $T_0 = (312.5,\ 337.5,\ 362.5,\ 387.5)$ K at the four cell centres, and the
default concentration $\xi_0 = 1000$ kg·m⁻³ of §12.8.2 in every cell.

### 12.8.2 Auto-defaults

If the user supplies no initial conditions, the `PyrolysisProblem` constructor
synthesizes them (`pyrolysis_problem.jl`):

- $T_{\text{initial}}(z)=300$ K uniformly;
- $\xi_{1,\text{initial}}(z)=\rho_1(300\,\text{K})$ if the first component is a
  solid (the virgin solid at its reference density), and $\xi_{j,\text{initial}}=0$
  for all other components.

This "first solid at reference density, everything else zero" default models a
fresh, uniform virgin slab at room temperature — the standard cone/TGA starting
point. A single function given as `ξ_initial` is used for every component. When no
`output_times` are given, the constructor saves at
$\min(101,\max(11,\mathrm{round}((t_{\text{end}}-t_{\text{start}})/(100\,\Delta t_{\text{initial}}))))$
equally spaced times from $t_{\text{start}}$ to $t_{\text{end}}$. Profile helpers
(`step_profile`, `linear_profile`, `gaussian_profile`, `tanh_profile`, in
`Pyrolysis.Problem`, not exported at the top level) are provided for non-uniform
seeds (e.g. a pre-heated layer).

A wet material's pore gas is not defaulted: a deck gives the vapour of each phase change
in equilibrium with its liquid and the background gas at the rest of the pressure,
with `equilibrium_vapour_concentration`, `equilibrium_vapour_pressure` and
`background_gas_concentration` of the material and the condensed composition (§6.7.6).
`setup` warns when the start is more than 1 % off equilibrium; such a start relaxes in
about $1/K_{\text{pc}}$.

### 12.8.3 The dry-solid mass denominator $m_{\text{dry},i}$

A second quantity is fixed at initialization under a lateral shrinkage law: the
per-cell initial dry-solid mass, the second member of the conversion-history pair
and the denominator of the pyrolysis progress $\chi_i = G_i/m_{\text{dry},i}$ used by
the variable cross-section law (§10.3). `setup` writes it into the cell's history row
of the initial state, with $G_i(0)=0$:

$$
m_{\text{dry},i} = V_i(0)\,\sum_{j\in\text{solid}} \xi_{j,i}(0),
$$

summing only the solid components (the `is_solid` predicate — not liquids, not
gases) at the initial state. It is a differential unknown with no source: it changes
only when the mesh moves relative to the solid (the relative fluxes carry it with the
solid) and at deactivation events (it goes to the receiver), and its column total is
conserved (§10.3.2, §10.3.4). Like every unknown it is differentiated by the colored
Jacobian.

### 12.8.4 Regions, interfaces and held components

A problem may give its initial composition by **regions** in place of
$\xi_{j,\text{initial}}$ (`src/Problem/regions.jl`). A region,
`Region(; cells, ξ_initial, components)`, is the set of cells whose reference
centre satisfies the predicate `cells`$(\mathbf x_i^c)$; every cell lies in
exactly one region, which the constructor checks. Its `ξ_initial` gives
concentrations by component name, each a number or a function of the position,
zero for a component it does not name. The problem's initial concentration of
component $j$ at $\mathbf x$ is that of the region containing $\mathbf x$, and
the seed of §12.8.1 applies to it unchanged; `problem.ξ_initial` holds these composed
functions, and a problem with regions takes no `ξ_initial` of its own.

**Held components.** `components` names the set $\mathcal H_R$ of components the
cells of region $R$ hold (all of them by default); `held_components(problem)`
returns $H_{ji}=[\,j\in\mathcal H_{R(i)}\,]$, components × cells, or `nothing`
when every cell holds every component. The constructor requires $\mathcal H_R$ to
be closed under the material's changes:

1. $\xi_{j,\text{initial}}=0$ in $R$ for every $j\notin\mathcal H_R$;
2. a held reactant's products are held: $j_r\in\mathcal H_R$ implies
   $k\in\mathcal H_R$ for every product $k$ of reaction $r$ with a positive yield;
3. the liquid and the vapour of each phase change are held together;
4. every gas of the material is held, or none is.

A reaction contributes nothing in a cell that does not hold its reactant, and a
phase change nothing in a cell that does not hold its liquid, whatever their
rates at zero reactant or moisture (§13.5.1–§13.5.2). With rules 2 and 3 no source
of a cell creates a component it does not hold; with rule 4 and the closed faces
beside a cell that holds no gas (§9.6) no transport carries one in; and under a
correction the nodes between cells that hold different components move with the
solid (§11.7.4), so no relative flux crosses them. The masses
$m_{j,i}\equiv0$, $j\notin\mathcal H_{R(i)}$, are therefore an invariant of the
equations. The solver makes them exact: the state mapping reads them as zero, their
rows are identity rows, and the Jacobian pattern keeps only their diagonals
(§13.10.2, §15.3.2, §15.10). A cell that holds no gas has no pore state: the
initial pore-volume validation, the domain test's pore and transport-domain checks,
the pressure-error norm and the transport-support check skip it (§9.10), so a
sample on a substrate with no pore volume is a supported deck. Held components that
differ between regions are refused with deactivation, under a prescribed mesh
velocity (§11.7.7) and with external mass sources; `integrate` refuses an initial
state with mass in a row a cell does not hold.

**Interfaces.** `Contact(a, b; conductance = Inf, gas = :open)` is the interface
between regions $a$ and $b$, keyed in the problem's `interfaces` by its name. The
constructor tags the interior faces between a cell of $a$ and a cell of $b$ with
that name (`retag_interior`), so the problem's mesh is the given one with its
interfaces tagged (§13.1.2), and refuses an interface named as a boundary tag or
`:interior`, one naming a missing region, two between the same regions, regions
that share no face, and interfaces without regions. A finite conductance $h$ adds
the contact resistance $1/h$ in series with the two half cells (§7.1.2); `gas =
:sealed` closes the faces to gas (§9.6). Faces between regions no interface names
are in perfect contact and open, as are the faces of an interface with
$h=\infty$ and `gas = :open`, whose kernels take the plain path. A region that
holds gas and one that holds none meet only across a sealed interface: the
constructor refuses them otherwise, naming the `Contact(…; gas = :sealed)` to
declare. A finite conductance and a seal are supported on a line only, and refused there
with deactivation and under a prescribed mesh velocity; on a mesh of more dimensions
`setup` refuses them ("an interface with a finite contact conductance or a seal is
supported on a line only"), so there a region that holds gas meets no region that holds
none.

A problem rebuilt from the fields of another passes `regions = problem.regions`
and `interfaces = problem.interfaces` in place of `ξ_initial`. Its mesh already
carries the interface tags, and `setup` refuses a mesh whose interior faces carry
a tag that names no interface of the problem, the tagged mesh of a problem
rebuilt without them.

---

## 12.9 Boundary-flux diagnostics

### 12.9.1 Flux decomposition

For auditing and post-processing, `compute_boundary_heat_fluxes(bc, T_s, t,
ε_eff, radiation_model[, face]; a_eff)` decomposes the boundary flux into named
components (`boundary_fluxes.jl`). The optional trailing `face` is the
`BlowingFace` at the converged $T_s$ (outward species fluxes, surface
temperature, material); when supplied, the convective component is reported
with the same ratio $R_b$ its blowing model gave the surface Newton
(§12.3.3), keeping the decomposition consistent with `net`. Components:

- `absorbed` — incident radiation absorbed *at the boundary face* [W·m⁻²];
- `reradiation` — re-radiation loss (positive = leaving);
- `convection` — convective loss (positive = leaving);
- `prescribed` — prescribed flux;
- `net` — the flux the surface energy balance actually applies at the face
  (positive into the domain).

For `ConvectiveBC` and `RadiativeBC`, the loss components are reported with the
*opposite* sign to the into-domain convention (so a hot surface re-radiating shows
a positive `reradiation`). Per component, `net` matches
`evaluate_bc_flux_and_derivative` — the applied flux — for both
radiation models, `DirichletThermalBC` excepted (its decomposition is all zero; the
saved extras report the conducted flux as its net flux), so the ledger identity
$\texttt{net} = q_{\text{cond}}$ holds at convergence (§12.9.2, §16.6). For combined
BCs the components **and** `net` are summed over children; `net` is never recomputed
from the components. Consequences of the model dispatch:

- `SURFACE_ABSORPTION`: a `RadiativeFluxBC` contributes
  `absorbed = net` $= a_s q_{\text{inc}}$ ($a_s$ the explicit BC absorptivity or $a_{\text{eff}}$) — the
  flux is applied at the face.
- `RADIATIVE_TRANSFER`: a `RadiativeFluxBC` and a `RadiativeBC` contribute zero to
  every component and to `net` — the radiation crosses the faces through the radiation
  rows (§8.4) and is reported separately, per unit face area:
  `extras.radiation_absorbed`, the radiation crossing the exposed face inward;
  `radiation_emitted`, crossing it outward; and `radiation_back`, the net radiation
  leaving through the back (§8.5.2; §8.8 works the numbers for a slab).

The solution evaluates the decomposition at every saved time
(`src/Outputs/solution.jl`): at the face temperature of each live surface face,
with its condition bound at the face (§12.7.5), the boundary cell's emissivity and
absorptivity and the face's outward mass fluxes, area-weighted over the faces, into
`sol.extras.surface_heat_flux_net`, `surface_heat_flux_absorbed`,
`surface_heat_flux_reradiation` and `surface_heat_flux_convection`, and the
conducted flux $k(T_s - T_{\text{cell}})/d$ (`conducted_flux`) into
`surface_heat_flux_conduction`; on a mesh of more dimensions the conducted flux is the
boundary kernel's of §7.1.3, its cross part included, and at a held face under the
material's frames, read under the condition bound at the face, the flux the residual
conducts there. The face temperatures are `sol.surface_T` (the
surface faces) and `sol.boundary_T[tag]` per tag (after deactivation, of the live
face), with `sol.extras.back_temperature` and `sol.extras.back_heat_flux` for the
back condition.

**The surface and the back.** The surface and back series read the faces of two
declared tags: `solve(problem; surface, back)` and `integrate(cp; surface, back)`
name them, `series_tags(topology; surface, back)` resolves them, and the solution
keeps them as `sol.surface` and `sol.back`. By default they are `:top` and
`:bottom` where the mesh has them and `nothing` where it does not, as on the polar
meshes; a given tag that is not a boundary tag of the mesh is refused, and on a
meridian section the axis is refused as the surface, whose per-area series divide by
its area, zero there, and accepted as the back, whose series are means (§12.7.6). The surface series are
`surface_T`, `mass_loss_rate`, `extras.surface_mass_flux`, the heat-flux
decomposition above, the surface blowing diagnostics, `surface_emissivity` and
`surface_conductivity`, and the area that normalises the per-area series:
`mass_loss_rate` divides the outflow through the live faces of the tags `outflow`
names (`solve(problem; outflow)`, every boundary tag by default) by the
current area of the live surface faces, `MLR_gauge`, `total_mass`,
`gas_generation_rate`, `evaporation_rate` and `condensation_rate` by their initial
area $A_{s,0}$; on a mesh of two dimensions the flows and the areas are of the same
cross-section measure, so the measure (the depth, the wedge angle) cancels from these
per-area series. The back series are `back_temperature` and `back_heat_flux`. Without
a surface tag or a live face of it they read `NaN`, as do the back series without a
back. The two keywords change nothing in the solve. A line heated at both ends,
tagged `:front` and `:rear`, solved with `surface = :front, back = :rear` reports
its `:front` end as the surface; with the two swapped, the surface and back series
swap and the fields $T$, $m$ are unchanged. On a line the node positions `z`, the
corrections `correction_velocity` and `extras.thickness_history` are masked
(`NaN`) beyond the outermost live node of the line's last face, the face at its
last node, in node order whatever its tag; on a moving mesh of more dimensions that
declares its columns `thickness_history` is the mean of their lengths, and on every
other mesh of more dimensions `NaN`.

**Every tag.** Each boundary tag has, at every saved time, the current area of its
live faces, $A_t=\sum_{f\in t}A_f$ (`sol.boundary_area[tag]`); the per-tag means
(`boundary_T`, `boundary_mass_flux`, `boundary_blowing_ratio`, the exchange series
`sol.gas.boundary[tag]`) are means over it, weighted by $A_f$ (plain means where
$A_t=0$), so a mean's integral over the tag is its product with $A_t$. The heat-flux
decomposition above is taken on every tag, `sol.boundary_heat_flux[tag]` with its `net`,
`absorbed`, `reradiation`, `convection` and `conduction`, and the surface's and back's
series are its entries for their tags; the five per-face surface diagnostics
(the pooling factor, face fraction, buoyancy, emissivity and conductivity) are area
means by the same rule, a one-face tag reading its face's value. The tag's outward mass flow
is $\dot m_t=\sum_{f\in t}\sum_jF_{j,f}A_f$ [kg s⁻¹] (`sol.boundary_outflow[tag]`),
whose sum over the tags `outflow` names is the numerator of `mass_loss_rate` and
`MLR_gauge`; `extras.mass_outflow` sums every tag (§16.3.2). The tag's position is
`sol.boundary_position[tag]`, the area-weighted mean, least and greatest over its live
faces of $\mathbf x_f\cdot\bar{\mathbf n}_t$, with $\mathbf x_f$ the face centre and
$\bar{\mathbf n}_t$ the tag's area-weighted mean outward unit normal at the reference
positions; it is signed (a line's back at the origin reads $-0$) and `NaN` for a tag that
closes on itself ($|\sum_fA_f\mathbf n_f|<10^{-12}\sum_fA_f$), as the circles of a full
annulus do. On a meridian section an area is that of the surface the tag's edges sweep
within the wedge, so the means are weighted by the radius; the axis faces have none, and
its series are the plain means of §12.7.6. There the position of a side is its radius and
of an end its height. The smallest extent of a
live cell (§15.5.6) is `extras.min_cell_thickness`, on a meridian section a length of the
section.

**The shape of a moving mesh.** On a moving mesh of more dimensions `extras.corner_fraction`
is the smallest corner fraction of a live cell, $\min_i\varsigma_i$ (§11.8), `NaN` on a line
and on a fixed mesh; the solve ends where it falls to 0.05. Where the moving mesh declares
its columns (§13.9.6), the solution also reports the lines of nodes along them and the faces
across them, the rows (on every other mesh `sol.columns` is empty and the two series of the
rows are `NaN`):

- `sol.columns` has one row per line of nodes: `base`, the reference coordinates of the node
  $n$ the line starts from, the one at rest where the closure holds one, and `thickness`, at
  every saved time the chord from that node to the line's far one, projected on the unit
  vector $\hat{\mathbf d}_n$ between the two at the reference positions: the length the
  thickness stop reads (§14.6).
- `extras.thickness_history` is the mean of those lengths, each weighted by the part of the
  base its line stands on, $\sum_f\lvert\mathbf s_{q(n),f}\cdot\hat{\mathbf d}_n\rvert$ over the
  faces $f$ of the base at the node $n$, with $\mathbf s_{q,f}$ their sweep vectors at the
  reference positions, and by equal shares of each face where the base has no area, the axis
  of a meridian section. Under the column closure, which keeps every line of nodes along its
  column, that mean is the body's volume over its base on a slab and on a meridian section
  whose columns run along the axis; under the potential closure and under a prescribed mesh
  velocity, where a line may leave its column, it is the mean of the columns' lengths and
  not that volume.
- `extras.row_tilt` is the largest tilt $\vartheta_{\text{row}}$ of a row [rad], the angle
  between the normal of a face across the columns and its normal at the reference positions,
  over every such face, and `extras.row_alternation`, on a mesh of two dimensions, how far
  the rows alternate from one column to the next, a slope (§13.6.1), with gas transport or
  without.

The solve's stops read every accepted step and these series the saved times alone, and the
tilt of the rows is a transient that two saved times can miss. On the Douglas fir section
with open sides and its grain along its width, moving with its solid on $20\times10$ cells
over 600 s at a pressure tolerance of 10 Pa
(`douglas_fir_section(20, 10; grain = true, fixed = false, t_end = 600.0)`), the tilt read
at 60, 120, 300 and 600 s is 1.3°, 3.4°, 8.6° and 3.3°, and its largest over the accepted
steps 20.3°, at 413 s; on $40\times20$ cells that largest is 31.2°, at 423 s, on
$100\times50$ cells 30.6°, at 428 s, and on $200\times100$ cells 30.8°, at 430 s.
`saveat = Float64[]` records the series at every accepted step.

**On a mesh of more dimensions** the series are not reconstructed afterwards. The
integrator keeps the state it ends on, and an observer of each accepted step, run after
the step's callbacks, takes the state at each output time the step reached (the time
grid of `saveat` read as on a line; `Float64[]` the start and every accepted step; the
end always) as the line's saving would take it: the method's interpolant on an intact
step, the integrator's on one an event ended, the step's end state at its end. It
evaluates the residual there once, in a definition whose thermal boundary kernel holds
boundary states of its own and in a workspace of its own, so nothing it writes is read
by the integrator and the steps are those of a solve without outputs, and appends one
entry to every series; a residual that raises a transport failure leaves that entry
`NaN`, with a warning naming the time. The states at the times of `snapshots` are kept,
in memory or written to a file as they are taken (`SnapshotStore`), and the fields are
derived from them on demand (`snapshot`). On a mesh of two dimensions the areas, the
flows and the extensive series (the outflows, the inventories and the ledger, a
snapshot's masses) are those of the mesh's cross-section measure: of its depth on a
planar mesh, 1 m by default, and of its wedge on a meridian section, the full turn by
default, whose areas are those of surfaces of revolution (§13.2.5, §13.2.6). Under a
lateral shrinkage law the depth is the one in force at each time, $A_0\lambda_A$
(§10.6.2), in every series and in a snapshot, whose `cross_section` gives it; so
`mass_loss_rate` is per unit of the present area of the surface faces, the depth's change
included, and `extras.MLR_gauge` per unit of their initial area (§10.8.2).

**The gas monitors.** On a mesh of more dimensions the gas crosses the faces of
the tags whose mass conditions let it (§12.4), and `boundary_outflow`, `mass_loss_rate`
and the per-tag exchange series read it as on a line. On a mesh of two dimensions that the
column closure moves the boundary faces move with the solid, and the gas is all that
crosses them (§13.6.1). The gas diagnostics `sol.gas`
(`src/Outputs/gas_diagnostics.jl`) hold on every mesh the per-tag series
`sol.gas.boundary[tag]` (the species fluxes, the surface partial pressures, the Darcy
velocity, the carried enthalpy, heat and energy, and the surface solve's residual and
iterations), the species ledger's inventories, production, escape and ingress (§9.11),
and four series per saved time: `pressure_min` and `pressure_max`, the smallest and the
largest pore pressure of the derived state over the live cells [Pa], `NaN` where the
material holds no gas; `orthogonality`, the largest K-orthogonality defect of the
faces that carry gas [rad]; and `dropped_conductance`, the largest share $\eta_{\text{dr}}$
of such a face's conductance along the grain that its two-point flux leaves out, reported
on a fixed mesh too, where no stop reads it (§13.6.1). Both are zero on a line with gas
transport and `NaN` without it.
The per-cell and per-face arrays (the porosity, the pressures and the
fractions of every cell, `peclet` and `numerical_diffusion` of every face) are
a line's and are empty on a mesh of more dimensions; there the pore pressure `P`, the
porosity `φ` and the partial pressures `p` of every cell are a snapshot's, `NaN` in a
dead cell and in every cell of a material without gas, so that two snapshots are
compared field by field with `isequal`.

**Without gas transport** (a material without gas, or one whose gas cannot move, which runs
on the moving meshes where `setup` refuses gas transport as well, §11.3.5) a gas a
reaction produces stays in its cell and stores its heat there. On a fixed mesh and on a
mesh that moves with the solid no mass then crosses a boundary face:
`boundary_outflow` is zero on every tag and `mass_loss_rate` zero where the mesh has a
surface tag (`NaN` where it has none). Under a prescribed mesh velocity the relative
fluxes carry every component through a boundary face the mesh crosses, at $-\mathbf w$
(§11.6.5, §11.7.7), and the outflow series are not zero.

### 12.9.2 Energy-balance check

The saved surface fluxes are a direct self-check of the surface energy balance
$q_{\text{BC}}=q_{\text{cond}}$: at every saved time
`surface_heat_flux_net − surface_heat_flux_conduction` is at round-off for a condition
that goes through the balance and zero by construction for the closed forms (in the
worked example of §12.10, $7\times10^{-12}$ W·m⁻² against fluxes of
$4.5\times10^4$ W·m⁻²), and
`surface_heat_flux_absorbed − surface_heat_flux_reradiation −
surface_heat_flux_convection = surface_heat_flux_net` for a condition built from
those members. The per-face `BoundaryState` records whether each Newton solve
converged (§12.2.3). The balance of the whole column over a solve — the boundary
fluxes integrated over each accepted step against the inventories and the events —
is the conservation audit (`ConservationRecorder`, `conservation_audit`; §16.8).

---

## 12.10 Example: an atmospheric heat and mass film

A material with an `:air` gas can exchange with this complete reservoir:

```julia
reservoir = GasReservoir(P=101325., T=300., mole_fractions=(air=1.,))
bcs = BoundaryConditionSet(
    thermal=(top=HeatFluxBC(30e3) + ConvectiveBC(h=10., T_inf=300., blowing=CouetteFilm()),
             bottom=AdiabaticBC()),
    mass=(top=AmbientGasBC(reservoir),
          bottom=ImpermeableBC()))
```

The mass film is the twin of the convective film, with its conductance from
`h` by the analogy; an explicit `MassTransferFilm(g)` in kg/(m² s) overrides
it. The common incoming stream temperature is 300 K in both films. Other gases in the material have zero reservoir mole
fraction and can escape; air can enter. Initialize the pore gas inventories
from the declared initial pressure, temperature and physical porosity.
See the executable cone-calorimeter examples for complete material data.

---

## 12.11 Comparison with reference solvers

A shared nominal heat flux or ambient temperature does not guarantee a
shared boundary problem. Compare the incident, absorbed and net fluxes,
the temperature at which losses are evaluated, and the composition of any
incoming gas. The configurations below follow §1.6.5; radiation and interior
transport are compared separately in §§8.9 and 9.12.

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Thermal exchange | composable flux, convection and radiation laws | external heating and empirical feedback laws | thermal conditions at boundary cells | wall exchange coupled to external CFD gas |
| Boundary temperature | one-sided surface balance | boundary-element center, $\Delta x/2$ inside the face (measured) | active half-cell thermal path | surface/ghost-temperature treatment in wall solve |
| Gas exchange | reservoirs, films, prescribed flux and pressure conditions | component surface-loss laws | pressure/flux and species boundary conditions | generated gas released to external flow |
| Match before comparing | incident, absorbed and net fluxes; loss temperature; reservoir composition | incident flux after reflection; surface-absorption limit; element-center boundary | loss temperature at the boundary cell; pressure/flux conditions and external composition | no `NET_HEAT_FLUX` with `MATL_ID`; surface versus in-depth radiation |

### 12.11.1 ThermaKin2Ds

TK §2 defines time- and position-dependent external heating and empirical
flame feedback. Eq. 19 permits a linear gas-transfer boundary law and an
exponential surface-loss law. These are broader than the boundary models
used in our usual cone example. TK's $\alpha_i$ is a mass-specific absorption
coefficient, not dimensionless surface absorptivity. $I_{ex}^0$ denotes the
incident flux **after reflection**, not the reflected component.

TK Eqs. 12 and 23 and its MAX/RAND algorithm use absorption-weighted or
selected-element radiation properties. Only an appropriate surface-absorption
limit resembles our `RadiativeFluxBC + RadiativeBC + ConvectiveBC` balance;
the general TK model is not exactly that surface equation (§8.9.1).
The manual does not establish a separate surface-temperature solve or
surface-node construction like ours. In the matched
ThermaKin2Ds 7 runs, fixed temperatures, films and fluxes act at the boundary
element's center, $\Delta x/2$ inside the face, and the reported surface
temperature is that center value (§18.1.3). Fixed-temperature and film cases
therefore carry a first-order boundary offset that halves under refinement.

### 12.11.2 Gpyro V2

GP §5 and V2 user guide §8 describe convective/radiative thermal boundaries
and alternative pressure, flux and gas-species conditions. The default
`HALF_CELLS_AT_BC=.TRUE.` places boundary temperature nodes at the exposed
and back surfaces, as in GP §4.1.1. The [V2 grid generator](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_mesh.f90#L437-L593)
also contains an experimental full-cell/ghost-cell option. However, the
active [`BC_FOR_SOLID_ENTHALPY_SOLVER`](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_thermal.f90#L1041-L1087)
unconditionally calls `BC_FOR_HALF_CELLS`; dispatch to `BC_FOR_FULL_CELLS`
is commented out. A full-cell surface solve is therefore not an established
alternative in this revision merely because the option and routine exist.
Our boundary temperature is recovered from a one-sided surface balance.

In the active V2 boundary routine, convection and re-radiation use the
boundary-cell temperature. Absorptivity is included in the entering radiation,
and positive net radiation can be attenuated in depth (§8.9.2). Under surface
absorption our incident radiation and surface emission are accounted for separately at
the face; under radiative transfer both cross the face through the radiation rows. An impermeable back
is one configuration, not a property of every V2 deck; match the actual
pressure/flux conditions and external gas composition (§9.12.2).

### 12.11.3 FDS

The FDS solid-phase chapter imposes conducted flux equal to convective plus
net radiative surface flux for opaque material. It sets the surface radiation
source to zero when in-depth radiation carries that exchange. Our radiative
transfer does the same, its surface balance holding no radiation; its two-stream
rows differ from FDS's two-flux model in angular factor, cell integration and
coupling in time (§8.9.3).
FDS's Newton iteration for surface oxygen in oxidative reactions is separate
from our Newton solve for surface temperature.

For FDS 6.11.0, `READ_SURF` rejects `NET_HEAT_FLUX` or
`CONVECTIVE_HEAT_FLUX` combined with `MATL_ID` (error 306). This explains
the retained V-HC-03 overlay choice; it is a version-specific input
restriction, not a claim that all possible FDS configurations or later
versions cannot impose a net flux.

### 12.11.4 Sources and numerical evidence

TK §§2–3 support the documented heating and surface-loss laws; the
boundary location is measured in the matched runs. GP §§4.1.1,
5 and V2 user guide §8 are checked against the linked grid and boundary
routines. FDS's solid-phase boundary equations are checked against the
[wall thermal solve](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90#L2849-L2936) and
[input validation](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/read.f90#L8290-L8300).
Our surface, species and energy assembly is described in §§12.2–12.5.

V-HC-01–03 exercise specified thermal boundaries, while §9.11's gas cases
exercise our transport closures. Those checks do not establish equivalence
of arbitrary combined boundary models; §18.1.3 documents the scope of the
numerical comparisons. User Guide §§5.2–5.6 gives the corresponding setup
choices.

---

## 12.12 Boundary-model domain and numerical qualification

Mass films assume isobaric transport with one common diffusivity. Their
conductance follows from the face's convective coefficient by the heat–mass
analogy, or is explicit data, a constant, a temperature law or an `AtFace` function
of the face position and time. Mass conditions and films apply on every boundary tag
of a mesh, one closure per tag, their parameters bound and validated face by face
(§12.4, §12.7.5); on a mesh of more dimensions a pooling film applies only on a tag
of a fixed mesh that looks along the last coordinate direction (§12.3.3). A hydraulic
resistance specifies whether it relates Darcy velocity or mass flux to the
pressure drop. A single surface temperature represents
LTE at the wall; incoming enthalpy uses the complete reservoir state.

The local nonlinear solve requires a physical, nonsingular root. Its
residual, correction and implicit derivative are qualified numerically;
there is no global uniqueness claim for arbitrary constitutive laws.
Failures report `TransportFailure`. Vacuum and closed channels use explicit
continuations, and empirical blowing laws reject mixtures outside their
stated composition domain. Refine the boundary half-cell when a reaction
zone or in-depth absorption makes its temperature variation significant.

The surface energy balance (§12.2) describes an opaque, gray, diffuse face in
an inert or flaming atmosphere, its gas-side exchange reduced to a
coefficient; under radiative transfer the face is instead a gray interface whose
radiation the rows of §8.4 carry, and the balance keeps the rest. Outside that: there is no flame feedback (§1.8.1); the incident
flux is not attenuated by the pyrolysate plume, which absorbs $6$–$14\,\%$ of
it before ignition and $20$–$27\,\%$ at steady outgassing in a cone-type
geometry without extraction (Zhou et al. 2009, 2010), up to $35\,\%$ under a
coil heater (Kashiwagi 1979), so a fitted $h$ or $a_s$ carries the apparatus
it was fitted in; there is no surface reaction, so a char face in air after
flame-out, where oxidation doubles to triples the mass flux and raises $T_s$
by $150$–$200$ K (Kashiwagi et al. 1987; Lautenberger and Fernandez-Pello
2009), is outside the model; and $h$ is the least certain input — reported
cone values span $7$–$34$ W·m⁻²·K⁻¹, $14$–$31$ rising with surface
temperature on a steel plate (Staggs 2009), $6$–$10$ in CAPA II (Swann et al.
2017) — and at ignition, before the face outgasses, the convective loss is
$15$–$65\,\%$ of the radiative net, so the ignition time, which scales as
$q_{\text{net}}^{-2}$, is the quantity most exposed to it. The blowing
treatment has its own limits (§12.3.3).
