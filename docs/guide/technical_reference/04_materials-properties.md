# 4. Materials, Components, and Property Functions

This chapter specifies the *constitutive layer* of Pyrolysis.jl: how a pyrolyzing
substance is decomposed into discrete phase-typed **components**, how each
component carries its thermophysical **property functions**, how those functions
are evaluated and differentiated, and how components and reactions are assembled
into the static `Material` object that every physics kernel reads. The governing
PDE system (Chapter 3, *Governing Equations*) closes only once these laws are
supplied; the homogenization of per-component properties into mixture (effective)
properties is the subject of Chapter 5, *Effective Properties and Mixing Rules*,
to which this chapter forwards repeatedly. Throughout, the spatial coordinate is
$z$ (axial, through-thickness, $z=0$ substrate / bottom, $z=L$ exposed surface),
the constitutive species variable is the **mass concentration** $\xi_j$ [kg·m⁻³],
derived from the integrated component cell mass $m_j$. The heat-of-reaction
sign convention is $h>0$ endothermic with the volumetric
source $Q_\mathrm{rxn} = -\sum_r h_r r_r$ (overload note H1 of Chapter 2). In the
kinetics passages of this chapter the index $i$ denotes a **reaction** and $j$ a
**component** (overload note I1); elsewhere $i$ is a cell index.

---

## 4.1 The phase model: solids, liquids, and gases

### 4.1.1 Why phase is a *type*, not a field

A pyrolyzing material is a heterogeneous mixture of condensed-phase species
(virgin polymer, char, moisture) and gaseous species (pyrolyzate, water vapor,
oxidizer). The three phases obey structurally different conservation laws
(Chapter 3): condensed species are **Lagrangian** — they do not transport
relative to the matrix, so the mass of a condensed component in a cell that
moves with the skeleton changes only through reaction — whereas gaseous species
flow through the porous matrix and therefore carry a flux divergence in addition
to a reaction source. The gas-vs-condensed dispatch appears in the species
balance, written in the frame of the skeleton ($\mathbf v_s$ its velocity, zero
on a fixed mesh; §3.2.3):

$$
\partial_t\xi_j + \nabla\!\cdot(\mathbf v_s\,\xi_j) =
\begin{cases}
-\,\nabla\!\cdot\mathbf{J}_j \;+\; \omega_j
   & j \text{ is gas},\\[1.2ex]
\omega_j
   & j \text{ solid or liquid,}
\end{cases}
\tag{4.1}
$$

with $\omega_j = \sum_r\nu_{r,j}r_r$ the net production by reaction and
$\mathbf J_j$ the gas flux relative to the skeleton.

Because this branch is taken for every face and every component, it must not
incur a runtime type check. Pyrolysis.jl encodes the phase **at the type
level**: there are three concrete subtypes of `AbstractComponent`, and the phase
predicate is a method that dispatches on the component's type. The predicates
are resolved once, when the problem is set up: the gas-transport kernel stores
the flags `map(is_gas, material.components)`, a tuple of `Bool`s, and forms face
fluxes only for the components it marks, so its inner loop reads a stored flag,
never a type. Where a predicate is called inside an unrolled loop over the
concrete component tuple (a `@generated` or recursive tuple function), the
compiler folds it to a constant. The runtime `Phase` enum (`SOLID=1`,
`LIQUID=2`, `GAS=3`) exists only for printing, logging, and comparison; it is
*not* consulted in hot paths.

```julia
@enum Phase begin SOLID = 1; LIQUID = 2; GAS = 3 end
```

> **Implementation note.** Phase types and predicates are defined in
> `SolidComponent`, `LiquidComponent`, `GaseousComponent`, and `is_solid` /
> `is_liquid` / `is_gas` / `phase` in `src/Materials/components.jl`. Eq. (4.1)
> is realized by `GasTransportKernel` (`src/Kernels/gas_transport.jl`), whose
> `gas` field holds the gas flags, and by the row assembly, which adds each
> component's face fluxes and reaction source to its mass row
> (`src/Assembly/residual.jl`). The matrix phases cross faces only with the
> skeleton, where an equidistribution correction moves the mesh relative to it
> (`RelativeFluxKernel`, §11.6).

### 4.1.2 Component storage

`SolidComponent` and `LiquidComponent` store bulk and intrinsic density,
heat capacity, conductivity, optional superficial matrix transfer,
permeability, emissivity, incident absorptivity and absorption.
Property laws have concrete type parameters. Every participant in the lumped
transport matrix requires explicit transfer (§4.1.5). The conductivity, the
transfer coefficient and the permeability may each hold one law per material
axis (`PerAxis`, §4.4.11); every other field holds one law.

`GaseousComponent` stores molar mass, reference-density law, heat capacity,
conductivity, emissivity and absorption. It has no matrix transfer,
permeability or intrinsic-density field. Its local intrinsic pore density is
derived from the conserved inventory and pore volume, separately from its
reference-density law. Concrete property types preserve specialization through
the heterogeneous component tuple.

---

### 4.1.3 Compile-time phase accessors

All cross-phase property access goes through dispatched accessors that return
phase-appropriate defaults, so a kernel may ask any component for any quantity
without a runtime field-existence test:

| Accessor | Solid / Liquid | Gas |
|---|---|---|
| `is_solid(c)` | `true` / `false` | `false` |
| `is_liquid(c)` | `false` / `true` | `false` |
| `is_gas(c)` | `false` | `true` |
| `phase(c)` | `SOLID` / `LIQUID` | `GAS` |
| `molar_mass(c)` | `0.0` | `c.molar_mass` |
| `get_permeability(c, T)` | `c.permeability(T)` | `0.0` |
| `get_intrinsic_density(c, T)` | `c.intrinsic_density(T)` | `0.0` |
| `participates_in_transport(c)` | `true` / declares $\lambda$ or a $\kappa$ not identically zero | `false` |

Each is `@inline` and resolves at compile time on the component's concrete type, except
that a liquid's `participates_in_transport` tests its stored permeability law for an
identical zero. The gas's `get_permeability` and `get_intrinsic_density`
return exactly `0.0`, which is the algebraically correct value for the matrix
mixing rules (a gas contributes nothing to permeability or to the solid
skeleton).

> **Implementation note.** Accessors `get_intrinsic_density`, `get_permeability`,
> `get_emissivity`, `get_absorptivity`,
> `is_solid/is_liquid/is_gas`, `phase`, `molar_mass`, `participates_in_transport`, all in
> `src/Materials/components.jl`. Kernels read the remaining property fields
> (`density`, `heat_capacity`, …) directly.

### 4.1.4 Bulk versus intrinsic (skeletal) density

The single most important constitutive distinction at the component level is
between two densities (overload note A7 of Chapter 2):

- **Bulk density** $\rho_j$ [kg·m⁻³] — the apparent density of component $j$: its
  mass per unit of the *bulk volume it occupies in the mixture*, its own pores
  included, so a char's bulk density counts the char's pores. This is the density
  used to form thermal and matrix transport weights and by the volume-
  change kernels (Chapter 10), where it is a constant on a moving mesh. Field
  `density`.

- **Intrinsic / skeletal density** $\rho_{i,j}$ [kg·m⁻³] — the density of the
  cell-wall material itself, ignoring any pore volume internal to the component.
  This is used by **one formula only**, the porosity (Chapter 5, §5.3):

  $$
  \varphi = 1 - \sum_{j\in\{S,L\}} \frac{\xi_j}{\rho_{i,j}} .
  \tag{4.2}
  $$

  The formula carries no clamp: the state mapping floors it smoothly at
  $10^{-12}$ where the pressure divides by it, and the integrator's domain test
  reads it unguarded (§3.4.2, §4.2.3). Field `intrinsic_density`.

When a component is constructed without an explicit intrinsic density, the field
defaults to the bulk density, $\rho_{i,j}=\rho_j$: the pure phase is assumed to
have no internal pores. The resolution logic enforces that a
caller pass *either* `ρ_intrinsic` *or* a pure-phase porosity $\varphi$ (from which
$\rho_{i,j}=\rho_j/(1-\varphi)$ is computed, requiring a constant bulk $\rho_j$),
never both:

```
1. both ρ_intrinsic and φ given        → ArgumentError
2. ρ_intrinsic given                    → to_property(ρ_intrinsic)
3. φ given (requires ρ::Real, 0≤φ<1)    → ConstantProperty(ρ / (1 − φ))
4. neither                              → fall back to bulk ρ
```

> **Implementation note.** `_resolve_intrinsic_density`, `src/Materials/components.jl`.
> The $\varphi$ path requires `raw_ρ isa Real` and $0 \le \varphi < 1$, throwing an
> `ArgumentError` otherwise. Gas components do not store an intrinsic density;
> `get_intrinsic_density(::GaseousComponent, ::Real) = 0.0`, which is consistent
> with Eq. (4.2) summing only over solid/liquid.

### 4.1.5 Condensed volume and matrix participation

A condensed component holds the bulk volume $\xi_j/\rho_j$ of its bulk density;
a gas holds none. This one occupancy enters three places:

- the volumetric strain rate $\theta=\sum_{j\in S\cup L}\rho_j^{-1}\,\omega_j$
  (Chapter 10): depletion of a solid shrinks the bulk volume, and a product of
  lower bulk density than its reactant swells it, so expansion and intumescence
  are a light condensed product (char or foam). A complete conversion gives
  $V_f/V_0=\sum_{j\in S\cup L}y_j\rho_A/\rho_j$; a char that keeps the virgin
  volume has $\rho_{\text{char}}=y_{\text{char}}\,\rho_{\text{virgin}}$;
- the thermal and optical mixing weights (Chapter 5): every condensed
  component, a liquid such as bound moisture included, conducts and emits by its
  volume share; a gas carries no weight while condensed volume remains;
- the transport matrix (Chapter 9): every solid, plus each liquid that declares
  a transfer coefficient $\lambda$ or a permeability that is not identically
  zero (`participates_in_transport`). The lumped model requires explicit
  $\lambda$ on every participant.

Every condensed component also occupies skeletal volume $\xi_j/\rho_{i,j}$
(§4.1.4), whether or not it is part of the transport matrix.

---

## 4.2 Component property fields and their roles

### 4.2.1 Inventory

Each property field of a component, its symbol, its SI units, and where it is
consumed downstream:

| Field | Symbol | Units | Phase | Primary consumer |
|---|---|---|---|---|
| `density` | $\rho_j$ | kg·m⁻³ | all | mixing rules, $\rho$ (§4.2.2), volume change (Ch. 10) |
| `intrinsic_density` | $\rho_{i,j}$ | kg·m⁻³ | S, L | porosity $\varphi$ (§4.2.3, Eq. 4.2) |
| `heat_capacity` | $c_{p,j}(T)$ | J·kg⁻¹·K⁻¹ | all | heat-capacity sum $C_i$ and sensible enthalpies $h_j(T)$ (§4.4.10): energy rows, gas enthalpy fluxes, deactivation transfer, energy ledger (Ch. 5, 7, 14, 16) |
| `thermal_conductivity` | $k_j(T)$ | W·m⁻¹·K⁻¹ | all | $k_\mathrm{eff}$ (Ch. 5), Fourier flux (Ch. 7) |
| `gas_transfer_coeff` | $\lambda_j(T)$ | m²·s⁻¹ | S, L | $\lambda_\mathrm{eff}$ (Ch. 5), gas diffusion (Ch. 9) |
| `permeability` | $\kappa_j(T)$ | m² | S, L | $\kappa_\mathrm{eff}$ (Ch. 5), Darcy velocity (Ch. 9) |
| `emissivity` | $\varepsilon_j(T)$ | – | all | $\varepsilon_\mathrm{eff}$ (Ch. 5), radiative BC (Ch. 12) |
| `surface_absorptivity` | $a_j$ (or `nothing` ⇒ $\varepsilon_j(T)$) | – | S, L | $a_\mathrm{eff}$ (§5.8.2), incident-flux BC (Ch. 12), the beams of a collimated or cone heater under radiative transfer (Ch. 8) |
| `absorption_coeff` | $\alpha_j$ | m²·kg⁻¹ | all | $\alpha_\mathrm{eff}=\sum_j\xi_j\alpha_j$ (Ch. 5, 8) |
| `molar_mass` | $M_j$ | kg·mol⁻¹ | G | $\rho_g$ (§4.3), $P$ (Ch. 9), Chapman–Enskog estimate (§5.10) |

Note that $\alpha_j$ is a **mass-basis** absorption coefficient [m²·kg⁻¹]; it is
multiplied by concentration to give the volumetric (extinction) absorption
coefficient $\alpha_\mathrm{eff}=\sum_j\xi_j\alpha_j$ [m⁻¹] used by the radiative transfer rows
radiation (Chapter 8), at the positive-part concentrations. Condensed
superficial transfer is explicit under the lumped model and uses condensed
matrix weights. Its value is constitutive data, independent of gas loading.

A phase change (§4.6.6) reads these fields and no others of its own: the liquid's and
the vapour's heat capacities through their sensible enthalpies (its latent heat at the
local temperature, §6.7.4), the vapour's `molar_mass` and the sorbents' concentrations.
Its activity law, saturation curve, latent heat and exchange rate belong to the
declaration, not to a component.

### 4.2.2 Bulk density, matrix occupancy and gas loading

The bulk mixture mass density is $\rho_{tot}=\sum_j\xi_j$. Matrix transport
uses $q_j=\xi_j/\rho_{b,j}$ of the transport matrix's components (§4.1.5) and
normalizes by their sum. Gas loading cannot alter these weights. Thermal mixing
and the volume-change law use the bulk occupancy of every condensed component.
Skeletal occupancy is a separate sum using intrinsic densities.

---

### 4.2.3 Pore volume

$\phi=1-\sum_{S\cup L}\xi_j/\rho_{i,j}(T)$ enters the pore EOS, intrinsic
densities, dusty-gas geometry and physical admissibility. For condensed
species, $\partial\phi/\partial\xi_j=-1/\rho_{i,j}$; for gas this derivative
is zero. Temperature dependence of skeletal density is differentiated too.
A condensed component outside the transport matrix still occupies this skeletal volume.
Chapter 9 specifies the common trial extension and accepted-state margin.

---

## 4.3 Gas reference density and the local pore EOS

The gas component's reference density is
$\rho_{ref}(T)=P_{ref}M_j/(RT)$, with $P_{ref}=101325$ Pa. It enters only the
all-phase occupancy that property mixing falls back to in a depleted cell
(§5.1.3). It is independent of the local pressure. The actual pore density is $\rho_j^g=\xi_j/\phi$ and the
partial pressure is $p_j=\rho_j^gRT/M_j$ (Chapter 9).

Gas reference density never enters the volume-change law or the matrix
transport weights. `GaseousComponent(name;M,c,k,ε=0,α=0)` declares caloric and thermal
properties; matrix transfer belongs to the gas model and condensed components.

---

## 4.4 Property-function types

A *property function* is a callable object $p$ such that $p(T)$ (or, for
state-dependent properties, $p(T,\xi)$) returns the property value at the given
state. The eight concrete laws below subtype `AbstractPropertyFunction` and implement
both the `(p)(T)` and `(p)(T, ξ)` call signatures (the latter ignoring $\xi$ for
all but `StateDependentProperty`); a ninth subtype, `PerAxis`, holds one law per
material axis and is never evaluated itself (§4.4.11). This uniformity lets a single component field
hold any property law, and lets the kinetics evaluator pass $\xi$ to a heat-of-
reaction property without knowing whether it is composition-dependent.

**The property bracket.** Every temperature-dependent law evaluates on the
clamped argument $\tilde T = \operatorname{clamp}(T, T_{\min}, T_{\max})$ with
$[T_{\min}, T_{\max}] = [200, 3000]$ K (`property_temperature`;
`T_PROPERTY_MIN`, `T_PROPERTY_MAX` in `src/Materials/constants.jl`). Inside the
bracket the clamp is the identity with unit derivative, so nothing changes for
any physical state; outside it the law sees the nearest bracket end. The kernels
do not hand a law the raw cell temperature: they pass the **trial temperature**
$T_{\mathrm{trial}}$, the cell temperature smoothly clamped into the same bracket
with cubic joins 1 K wide (`trial_temperature`,
`src/Materials/guards.jl`), so the composite $p(T_{\mathrm{trial}}(T))$ is C¹ in the
state. A trial state with a nonphysical (even negative) temperature therefore
gives a finite residual with a finite derivative, not a `DomainError` out of a
fractional power or a fitted polynomial's far extrapolation, and the
integrator's domain test rejects the state (§15.5.4). The surface energy balance
evaluates its condition at the trial temperature of its Newton iterate and never
clamps the iterate itself (§12.2). No derivative is hand-coded: the colored
Jacobian evaluates each law on `ForwardDiff.Dual` arguments (§4.5), so the
derivatives quoted below are what automatic differentiation of the law returns —
and, through the clamp, zero outside the bracket.

The component constructors sample every law on the bracket at 1 K steps and
reject a component whose bulk or intrinsic density, heat capacity or thermal
conductivity is not positive there (a gas may have $c_p = 0$), whose gas
transfer coefficient or permeability is negative, or whose emissivity leaves
$[0, 1]$. The error names the first offending temperature: a linear fit
$k = 0.3 - 4.2\times10^{-4}\,T$ is rejected at 715 K because it turns a cell
into a perfect insulator once it reaches that temperature. Hold a fit constant
outside its measured range (`T -> law(clamp(T, T_lo, T_hi))`) or pass
`validate_properties = false` for laws built programmatically from search
parameters, where an unphysical value should reach the objective function
instead of throwing. A per-axis law (§4.4.11) is validated along each axis, the error
naming the axis ("thermal conductivity along axis 2").

### 4.4.1 `ConstantProperty`

$$
p(T) = \texttt{value}, \qquad \frac{\mathrm{d}p}{\mathrm{d}T}=0.
$$

The workhorse for properties given a single number. It has a *fast path* in the
parameter-evaluation interface (§4.7) that bypasses the dynamic-dispatch hop.

### 4.4.2 `LinearProperty`

$$
p(T) = a + bT, \qquad \frac{\mathrm{d}p}{\mathrm{d}T}=b.
$$

Fields `a` (intercept at $T=0$) and `b` (slope). Constructed automatically from a
two-tuple via `to_property((a,b))`.

### 4.4.3 `PolynomialProperty`

$$
p(T) = \sum_{m=0}^{N-1} c_m\, T^{m} = c_0 + c_1 T + c_2 T^2 + \cdots,
$$

evaluated with `evalpoly` (Horner's scheme) for numerical stability and to avoid
recomputing powers. Forward-mode AD through Horner's scheme returns the exact
derivative

$$
\frac{\mathrm{d}p}{\mathrm{d}T} = \sum_{m=1}^{N-1} m\,c_m\,T^{m-1}
= c_1 + 2c_2 T + 3c_3 T^2 + \cdots .
\tag{4.6}
$$

### 4.4.4 `ArrheniusProperty`

$$
p(T) = A\,\exp\!\left(-\frac{E}{R_g\,T}\right),
\qquad
\frac{\mathrm{d}p}{\mathrm{d}T} = p(T)\,\frac{E}{R_g\,T^2}.
\tag{4.7}
$$

Fields `A` (pre-exponential), `E` (activation energy [J·mol⁻¹]), and `T_ref` (a
reference temperature, defaulting to $T_\mathrm{ref}=298.15$ K, carried for
normalization purposes but not used in the value itself). The law shares its
functional form with the reaction-rate constant (§4.5.3, Chapter 6).

### 4.4.5 `TableProperty`

Tabulated $(T_m, v_m)$ pairs with **linear interpolation** and **flat
extrapolation**. The constructor validates that the temperatures are strictly
increasing (`error` otherwise). For a query $T_q$:

$$
p(T_q) =
\begin{cases}
v_1 & T_q \le T_1,\\[1ex]
v_m + \dfrac{T_q - T_m}{T_{m+1}-T_m}\,(v_{m+1}-v_m)
   & T_m \le T_q < T_{m+1},\\[2ex]
v_N & T_q \ge T_N.
\end{cases}
\tag{4.8}
$$

The interval search is **linear for $N\le 8$** (fewer comparisons than a binary
search on small tables) and **binary for $N>8$** (logarithmic). Under AD the
derivative is the slope of the segment containing $T_q$ (the right-hand segment at
a knot) and zero in the flat extrapolation; it jumps at every knot.

### 4.4.6 `CallableProperty`

Wraps an arbitrary callable $f(T)$. Its value is $p(T)=f(\tilde T)$ on the
clamped argument of the property bracket; its derivative is whatever AD
propagates through $f$, so $f$ must accept `ForwardDiff.Dual` arguments (no
`Float64` annotations or conversions inside). This is the type produced by
`to_property(f)` for a function `f` and is how the ideal-gas density default
(Eq. 4.5) is stored.

### 4.4.7 `SutherlandProperty`

Sutherland's law for a gas transport property, carrying its own three constants:

$$
p(T) = \mu_{\text{ref}}
\left(\frac{T}{T_{\text{ref}}}\right)^{3/2}
\frac{T_{\text{ref}}+S}{T+S}.
$$

`SutherlandProperty()` is the canonical **air** triple
($\mu_{\text{ref}}=1.716\times10^{-5}$ Pa·s, $T_{\text{ref}}=273.15$ K,
$S=110.4$ K) and is the default `Material.gas_viscosity` (§5.9), so a material
that says nothing about its pore gas uses air. Its derivative, as AD returns it, is

$$
\frac{\mathrm{d}p}{\mathrm{d}T} = p(T)\left(\frac{3}{2T} - \frac{1}{T+S}\right),
$$

(the AD-cleanliness of the type is tested in
`test/materials/test_gas_viscosity_property.jl`).

Like every property law it evaluates on the clamped argument $\tilde T$ of the
property bracket. The positivity floor `MU_FLOOR` ($10^{-12}$ Pa·s) is applied
once, centrally, by the state mapping, which forms the Darcy mobility $\kappa/\mu$
with $\mu$ = `smooth_floor(material.gas_viscosity(T_trial), MU_FLOOR)` (§5.9), so
that every curve a material may carry is protected rather than just this one.

### 4.4.8 `StateDependentProperty`

A property that depends on **both** temperature and the full concentration tuple,
$p(T,\xi)=f(T,\xi)$. Calling it with $T$ alone raises an error (state is
mandatory). Its canonical use is a heat of reaction that changes with the conversion:

$$
h(T,\xi) = f\!\left(T,\; x(\xi)\right),
$$

where $x$ is, e.g., the mass a solid has lost, reconstructed from the concentration
tuple (§6.6.2). The heat of a liquid's evaporation and sorption is not one of these: it
belongs to the phase change of §6.7, whose heat of sorption comes from its activity law.
The kinetics evaluator always passes $\xi$ to the heat
property (§4.5, Chapter 6), so a `StateDependentProperty` heat is evaluated with
the live composition.

Its derivatives in $T$ and in each $\xi_j$ are propagated by AD through $f$
(§4.5), so $f$ must accept a `Dual` temperature and a tuple of `Dual`
concentrations.

### 4.4.9 `to_property` conversions

The convenience converter normalizes user inputs to property functions, so that
component constructors and reaction constructors accept either property objects
or bare values:

| Input | Result |
|---|---|
| an `AbstractPropertyFunction` | passes through unchanged |
| a `Real` number | `ConstantProperty(Float64(x))` |
| a `Tuple{Real,Real}` $(a,b)$ | `LinearProperty(a, b)` |
| a `Function` | `CallableProperty(f)` |

> **Implementation note.** All property types, their call methods,
> `linear_interpolate`, and `to_property` are in
> `src/Materials/property_functions.jl`.

### 4.4.10 Sensible enthalpy of a heat-capacity law

The energy rows, the enthalpy the face fluxes carry, the caloric relation of the
inventory form and the deactivation transfer all read the sensible enthalpy of
each component on one datum (Chapter 3, §3.3; Chapter 7),

$$
h_j(T) = \int_{T_\mathrm{ref}}^{T} c_{p,j}(\tilde T')\,\mathrm{d}T',
\qquad T_\mathrm{ref} = 298.15\ \mathrm{K},
\tag{4.9}
$$

the integral of the law as it evaluates, on the clamped argument, so that
$c_{p,j}$ is constant outside the property bracket and $h_j$ continues linearly
there. Each component's enthalpy law is built once per problem from its
heat-capacity law (`enthalpy_law`, collected in `CaloricLaws`):

- A `ConstantProperty`, `LinearProperty`, `PolynomialProperty` or
  `TableProperty` is integrated in closed form — the antiderivative of the
  clamped law, piecewise across the bracket ends and the table knots (the
  trapezoid rule is exact on each linear piece of a table) — so
  $\mathrm{d}h_j/\mathrm{d}T$ is the law itself to round-off.
- Any other law (`ArrheniusProperty`, `SutherlandProperty`, `CallableProperty`)
  is integrated once, when the problem is set up, onto the 1 K knots $T_k$ of the
  bracket by five-point Gauss–Legendre quadrature on each interval, and is
  evaluated between knots by the cubic Hermite interpolant of the integral $h_k$
  and the law $c_k$ at the knots (`TabulatedEnthalpy`):
  $$
  h(T) = (2s^3-3s^2+1)\,h_k + (s^3-2s^2+s)\,c_k + (-2s^3+3s^2)\,h_{k+1} + (s^3-s^2)\,c_{k+1},
  \qquad s = \frac{T - T_k}{1\ \mathrm{K}} \in [0,1),
  \tag{4.10}
  $$
  which is C¹ in $T$, its derivative given in closed form (`enthalpy_slope`). The
  interpolant reproduces exactly every heat-capacity law of polynomial degree two
  or less: wrapping the linear law $c_p = 1000 + T$ in a `CallableProperty`
  reproduces its closed-form enthalpy to within $3\times10^{-10}$ J·kg⁻¹, on
  enthalpies of order $10^6$ J·kg⁻¹.
  Both the interpolant and its slope are `NaN` at a `NaN` temperature, so a wild
  trial state gives a `NaN` residual, which the integrator rejects, rather than an
  error.
- A `StateDependentProperty` needs the composition and has no temperature-only
  form, so it cannot serve as a heat-capacity law.

> **Implementation note.** `sensible_enthalpy`, `enthalpy_slope`,
> `enthalpy_law`, `TabulatedEnthalpy`, `CaloricLaws` and `component_enthalpies`
> are in `src/States/caloric.jl`.

### 4.4.11 `PerAxis`: one law per material axis

A solid's or a liquid's thermal conductivity $k$, permeability $\kappa$ and gas
transfer coefficient $\lambda$ may take one law per material axis,
`PerAxis(a₁, a₂, a₃)`, in the material's axis order (for wood: longitudinal, radial,
tangential). Each entry is anything a scalar property accepts and is converted by
`to_property` (§4.4.9); an entry that is itself a `PerAxis` is refused. A component's
density, intrinsic density, heat capacity and emissivity, and every property of a gas
component, take one law: a `PerAxis` there is refused by the constructor
("component :w: ρ takes one value"). `identically_zero` holds for a `PerAxis` whose
three entries are identically zero.

A line runs along one material axis, which its mesh declares
(`line_mesh(x; material_axis = 1, 2 or 3)`, §13.9.1), and its problem is solved with
every per-axis law replaced by its entry along that axis:

$$
k^{(a)} = k_a,\qquad \kappa^{(a)} = \kappa_a,\qquad \lambda^{(a)} = \lambda_a,
\qquad a \in \{1,2,3\}\ \text{the line's material axis}.
$$

`along_axis(material, a)` builds that material: each component with a per-axis law is
rebuilt from the same property objects with the entries along $a$, the other
components, the reactions, the mixing rules, the phase changes and the rest of the
material are kept as they are, and a material without per-axis laws is returned itself
(`per_axis(material)` says whether it has one). The material along an axis has scalar
laws only, so everything downstream (the mixing rules of Chapter 5, the transport of
Chapter 9, the Jacobian) sees an ordinary material, and a line along axis $a$ with the
per-axis material gives, bit for bit, the solution of the same line with the scalar
material of axis $a$. One material therefore serves decks along different axes, an
along-grain and an across-grain sample of one wood among them. A `PerAxis` is not a law
of temperature: calling it throws, so a material-level utility evaluated on the per-axis
material itself, rather than along an axis, is refused.

`setup` and `validate_problem` work on the problem with its material along an axis
(`resolve_axis`): on a line the axis the line declares; on a mesh of two or three
dimensions the first axis of the problem's `orientation`, the frame of the material's
axes, its columns in the order of the per-axis entries (§7.1.3). There, where the conductivity law differs between two axes in some
component, the conduction and thermal boundary kernels hold the material along each of
its three axes as well, and mix each cell's conductivity along every axis separately, by
the material's own rule (Chapter 5), into the conductivities $k_{i,1}$, $k_{i,2}$,
$k_{i,3}$ from which they form each face's tensor; the conductivity the derived state
holds, that of the material along the first axis, is the one along that axis, and those
kernels do not read it (§5.5). Where gas moves on such a mesh (§9.6) and the
conductivity, the permeability or the gas transfer coefficient law differs between two
axes in some component, the gas transport kernel and the gas-bearing boundary faces hold
the three materials too: each cell's transport coefficients (the wall coefficients of its
gases, the molecular resistance and the Darcy mobility $\kappa/\mu$) and its
conductivity are mixed along every axis separately, by the material's own rule, into
$c_{i,1}$, $c_{i,2}$, $c_{i,3}$ (`axis_coefficients`), and a face reads each along its
normal, $\sum_a c_{i,a}(\mathbf p_a\cdot\hat{\mathbf n})^2$ (§9.6); the gas transport
coefficients the derived state holds are, like its conductivity, those along the first
axis, which those kernels do not read. The axes are grouped by gas transport law as they
are by conductivity law: two axes are in one group where every condensed component has
the same permeability law and the same gas transfer coefficient law along both, compared
with `===` (`transport_groups`, beside `conductivity_groups`, §7.1.3), whichever of them
the transport model reads. A material with one law along every axis conducts with one
conductivity per cell, and transports gas with one set of coefficients per cell, as a
scalar material does (§7.1.3). The prepared problem and the solution keep the problem as
given, with its per-axis material. A box of columns along one material axis under a frame
aligned with its mesh, and a meridian section uniform along one coordinate, reproduce to
round-off the line along the axis their flux runs along, with gas moving or not, and so
does a box of hexahedra moving gas (`test/multid/test_reduction.jl`). A material with a
per-axis law is refused, the message naming the component, on a line that declares no
axis ("component :wood of material wood has a property per material axis, and the line
declares no material axis: line_mesh(x; material_axis = 1, 2 or 3)"), and on a mesh of
more than one dimension without an orientation ("…, and on a mesh of more than one
dimension the problem gives the material's orientation: PyrolysisProblem(...; orientation
= ...)"). Under an orientation the check of the transport support (§9.3.1) runs on the
material along each axis that has a part in the mesh's directions at some face, and its
message names the axis ("… (along material axis 2)"). The transport domain is read along
the first axis and along each other such axis whose transport-matrix membership differs
from it (§9.3.3): a cell that holds gas and starts outside it along such an axis is refused
("cell …: … along material axis …, matrix occupancy …, skeletal occupancy …; supply
applicable endpoint data or stay in the declared matrix domain"). A conductivity that is not
positive along some axis is refused by the component's constructor as a scalar one is
(§4.4). Under `DustyGas` without a pore diameter or a capillary regularization, the
transport matrix's permeabilities are accepted where each is a positive constant along
every axis, or each is identically zero, as scalar ones are (§9.3.2); under
`CARMAN_KOZENY` the permeability is the closure's, one value on every axis, and the
per-axis entries are not read (§5.7.2).

> **Implementation note.** `PerAxis` is in `src/Materials/property_functions.jl`,
> `along_axis`, `per_axis`, `conductivity_groups` and `transport_groups` in
> `src/Materials/materials.jl`,
> `resolve_axis` in `src/Problem/pyrolysis_problem.jl`, `grain_along`, `rings_about` and
> `material_frame` in `src/Problem/orientation.jl`, the kernels' table of frames
> (`FaceFrames`) in `src/Kernels/orientation.jl`, and the gas transport's coefficients
> along the axes (`axis_coefficients`, `axis_weights`) in `src/Kernels/gas_orientation.jl`.

---

## 4.5 Property derivatives and their role in the Jacobian

Implicit time integration (Chapter 15) requires the Jacobian
$\partial\boldsymbol f/\partial\boldsymbol u$ of the residual. Because effective
properties depend on $T$ and $\xi$, and the residual depends on effective
properties, the per-component derivatives $\mathrm{d}p_j/\mathrm{d}T$ and
$\partial p_j/\partial \xi_k$ propagate through the chain rule into the Jacobian
(Chapter 5, §5.14 for the mixing-rule chain). The property types carry no
derivative methods, and no part of the Jacobian is hand-coded: the colored
Jacobian evaluates the whole residual — the state mapping, where the property
laws are evaluated, and every kernel — on `ForwardDiff.Dual` numbers, a few
columns at a time on a sparsity pattern built from the mesh connectivity
(Chapter 15). The property derivative is therefore the derivative of the law as
written, composed with the trial-temperature clamp and the positive part of the
masses through which the state mapping reaches it (§4.4). A dense forward-mode
Jacobian of the same residual is the reference the tests compare the colored one
against.

### 4.5.1 Temperature derivative $\mathrm{d}p/\mathrm{d}T$

What forward-mode AD returns for each type, inside the property bracket:

| Type | $\mathrm{d}p/\mathrm{d}T$ |
|---|---|
| `ConstantProperty` | $0$ |
| `LinearProperty` | $b$ |
| `PolynomialProperty` | $\sum_{m\ge 1} m c_m T^{m-1}$ (Eq. 4.6) |
| `ArrheniusProperty` | $p(T)\,E/(R_g T^2)$ (Eq. 4.7) |
| `TableProperty` | slope of the active segment; $0$ in the flat extrapolation |
| `CallableProperty` | $f'(T)$, as propagated through `f` |
| `SutherlandProperty` | $p(T)\,(3/(2T) - 1/(T+S))$ |
| `StateDependentProperty` | $\partial f/\partial T$ at fixed $\xi$ |

These values are exact derivatives of the evaluated law, with no truncation
error. A `TableProperty` has a discontinuous derivative at every knot, which the
integrator sees as a kink in the Jacobian; a smooth law (polynomial, Arrhenius,
Sutherland) avoids it. A callable that holds $\max(T,T_0)$ or $\min(T,T_0)$ has a kink
at $T_0$: at a state exactly on it, as where a solve starts at $T_0$, the Jacobian takes
one of the two one-sided derivatives, chosen by ForwardDiff's rule for a tie, and the
residual is not affected.

### 4.5.2 Concentration derivative $\partial p/\partial \xi_j$

For every property type *except* `StateDependentProperty`, the two-argument call
$p(T, \xi)$ ignores $\xi$, so $\partial p/\partial \xi_j = 0$ exactly. For a
`StateDependentProperty` the derivative is $\partial f/\partial \xi_j$, propagated by
AD through $f(T, \xi)$ with the concentration tuple carrying `Dual` entries. The
kinetics evaluator passes the cell's concentrations to every heat-of-reaction
property, so a composition-dependent heat contributes its composition derivative to
the rows of the cell's energy source.

> **Implementation note.** The call methods `(p)(T)` and `(p)(T, ξ)` are in
> `src/Materials/property_functions.jl`. The heats are evaluated with the rates by
> `evaluate_reactions!` (`src/Physics/kinetics.jl`), which `ReactionKernel`
> (`src/Kernels/reactions.jl`) calls per cell; the colored Jacobian
> (`src/ColoredJacobian/`) differentiates that kernel with the rest of the
> residual.

### 4.5.3 The reaction-rate connection

The Arrhenius derivative (Eq. 4.7) is identical in form to the
temperature-derivative of the reaction-rate constant
$k(T)=A\exp(-E/(R_g T))$, since $\mathrm{d}k/\mathrm{d}T = k\,E/(R_g T^2)$; the
Jacobian obtains it by forward-mode differentiation of the reaction kernel
(Chapter 15). The full reaction-rate derivative including the depletion limiter and
temperature gates is developed in Chapter 6.

---

## 4.6 Material assembly

### 4.6.1 The `Material` type

A `Material` is the static, fully type-specialized aggregate that every physics
kernel reads. It is **immutable** and **heterogeneously typed** so the compiler
can specialize every loop over its components and reactions:

```julia
struct Material{NC,NR,C<:Tuple,RT<:Tuple,LSL,Pμ,GT<:GasTransport}
    name::Symbol
    components::C          # heterogeneous component tuple
    reactions::RT          # heterogeneous reaction tuple
    mixing::MaterialMixing # the mixing rules of k, λ and κ
    lateral_shrinkage_law::LSL   # A(t)/A₀ = law(χ̄), or nothing
    depletion_limiter::DepletionLimiter  # one-sided rate roll-off near depletion (§6.3)
    gas_viscosity::Pμ      # pore-gas μ(T), default SutherlandProperty() (§5.9)
    gas_transport::GT      # LumpedTransfer or DustyGas (Chapter 9)
end
```

The type parameters carry compile-time information:

- `NC` — number of components, a static integer driving every `@generated`
  unroll (`Val(NC)`).
- `NR` — number of reactions, likewise static.
- `C`, `RT` — the *exact* concrete tuple types of the components and reactions.
  Because these are full tuple types (not `Vector{AbstractComponent}`), iterating
  over them is type-stable and allocation-free; the cost is that each distinct
  material *shape* is a distinct compiled type.
- `LSL` — the lateral-shrinkage-law type, a concrete `Function` subtype or
  `Nothing`. Parameterizing it here lets calls through
  `material.lateral_shrinkage_law` specialize statically rather than dispatch
  through a `Union{Function,Nothing}` (Chapter 10). The inner constructor
  enforces `LSL === Nothing || LSL <: Function`.
- `Pμ` — the type of the pore-gas viscosity property function, parameterized for
  the same reason so `material.gas_viscosity(T)` stays monomorphic. The inner
  constructor probes the curve at 200, 300, 500, 800, 1200 and 1800 K and rejects
  one that is not positive and finite at any of them (§5.9).
- `GT` — the concrete type of the gas-transport model, so that the transport
  kernel specializes on it.

The `mixing` field is a `MaterialMixing`, a struct of three `MixingSpec`s — one
each for thermal conductivity ($k$), gas transfer ($\lambda$), and permeability
($\kappa$) — so that `material.mixing.k` is a direct field read. Each
`MixingSpec` carries `(rule, β, ℓ)`: the mixing rule, the WEIGHTED
blend weight $\beta$ (default 0.5), and the Carman–Kozeny characteristic length
$\ell$ (NaN unless the rule is `CARMAN_KOZENY`). The default channel rules are

$$
k:\ \text{WEIGHTED},\ \beta=0.5;\qquad
\lambda:\ \text{PARALLEL};\qquad
\kappa:\ \text{WEIGHTED},\ \beta=0.5,
$$

built by `MaterialMixing()`. The `MixingSpec` constructor validates
$0\le\beta\le1$ and, for `CARMAN_KOZENY`, requires a finite positive
`length_scale`, failing fast otherwise. The semantics of each rule (PARALLEL,
SERIES, WEIGHTED, BRUGGEMAN, CARMAN_KOZENY), the BRUGGEMAN rejection for $\lambda$
and $\kappa$, and the Newton solve for BRUGGEMAN, are all developed in Chapter 5.

A material whose components hold per-axis laws (§4.4.11) is the material of every
axis at once: `along_axis(material, a)` returns it along axis $a$, with the same
parameters and component order and scalar laws only, and `per_axis(material)` says
whether it has a per-axis law. A line's solve uses the material along the line's axis;
on a mesh of two or three dimensions under an orientation the solve uses the material
along the first axis, and where its conductivity law differs between two axes the
conduction kernels use the material along each of the three, as the gas transport
kernels do where gas moves and its conductivity, permeability or gas transfer
coefficient law differs between two axes (§4.4.11, §7.1.3, §9.6), and the end of the
transport domain is read as well along each axis whose transport-matrix membership
differs from the first's (§9.3.3).

The `depletion_limiter` field carries the material's own `DepletionLimiter`
(defaults `threshold = 1.0` kg·m⁻³, `join = 1.0`, `base_scale = 1e-8` kg·m⁻³,
`enabled = true`), set via the constructor's `depletion_limiter` keyword and read
by the reaction kernel for every reaction-rate evaluation. It is one-sided: each
reactant's rate factor is exactly zero at and below zero concentration and C¹
through it, and rises to $\tanh(\xi/\xi_\mathrm{th})$ above `join` times the
threshold (§6.3).

> **Implementation note.** `Material`, its inner/outer constructors,
> `_construct_material`, `MixingRule`, `MixingSpec`, `MaterialMixing`, in
> `src/Materials/materials.jl`. Counts via `n_components`, `n_reactions`.

### 4.6.2 `PendingReaction` and symbolic resolution

Reactions may be written against component **symbols** rather than integer
indices, which is far less error-prone for the user:

```julia
Reaction(:decomposition, :virgin => :MMA;          A=8.5e12, E=188e3, h=870e3)
Reaction(:charring,      :virgin => (:char, :gas); A=1e15,  E=2e5, h=5e5, yields=(0.2,0.8))
```

Given names, `Reaction` returns a `PendingReaction`, a small internal struct
holding the names and the options; the options are checked there, before the
components are known. `Material(...)` resolves every pending reaction against the
names of its components through `resolve_reaction`, which places each name in the
tuple and calls `Reaction` with the indices, so the numeric path validates it. The
resolution runs **only if** at least one reaction is pending, and a duplicate
component name is an error there:

```julia
function _resolve_reactions(reactions::Tuple, components::Tuple)
    any(r -> r isa PendingReaction, reactions) || return reactions
    names = map(c -> c.name, components)
    allunique(names) ||
        throw(ArgumentError("the component names of a material must differ"))
    return map(r -> resolve_reaction(r, names), reactions)
end
```

`resolve_reaction` returns a numeric `Reaction` as it is, and a name not found in
the components throws an `ArgumentError` naming the reaction and the component.

> **Implementation note.** `PendingReaction`, `resolve_reaction` and `Reaction` in
> `src/Materials/reactions.jl`; `_resolve_reactions`, called from the `Material`
> constructor, in `src/Materials/materials.jl`.

### 4.6.3 The single-reactant mass-balance convention

A `Reaction` has **one reactant** and any number of products. The mass-balance
convention (developed fully in Chapter 6) is:

- The reactant is consumed with implicit mass stoichiometry $-1$ per unit
  reaction extent.
- Each product $j$ is produced with an explicit mass yield $\nu_j > 0$.
- Mass conservation requires $\sum_{\text{products}} \nu_j = 1$.

The `Reaction` constructor enforces this at build time. Reaction orders must
be $n \ge 0$ (`_validate_reaction_order`); every product yield must be $\ge 0$
(`_validate_yield` — a negative yield consumes a species the rate law does not
see and drives its concentration negative without bound; note $(1.5, -0.5)$
sums to 1 and would pass a sum-only check); and the product yields must sum to 1
(`_validate_stoichiometry`, tolerance
$\max(10^{-10}\cdot(1+\Sigma\nu), 10^{-14})$). Each throws an `ArgumentError` on
violation, and all of them always run.

> **Implementation note.** `_validate_reaction_order`, `_validate_yield` and
> `_validate_stoichiometry` in `src/Materials/reactions.jl`.

### 4.6.4 Dry-pyrolysis-gas identification

For variable-cross-section (lateral shrinkage, Chapter 10) the cumulative gas
$G_i$ of the conversion-history pair, and with it the pyrolysis progress
$\chi_i = G_i/m_{\mathrm{dry},i}$, counts only **dry** pyrolysis gas: the gas
the solids give off. The set is read from the reaction graph. The *lineage*
$\mathcal L$ starts with every solid component; until it stops growing, every
reaction with a reactant in $\mathcal L$ adds its products of positive yield.
The dry gases are the gases in $\mathcal L$:

```
L = {solids};  repeat: for r with a reactant in L, add r's products (yield > 0) to L
dry gas j  ⇔  is_gas(c_j) && j ∈ L
```

Water released by decomposition is dry gas, whatever its name; the vapour of an
evaporating liquid (moisture) is not, whether a reaction or a phase change (§6.7)
produces it, because the liquid never enters $\mathcal L$; a gas that no reaction
produces (a background gas) is not. A gas in $\mathcal L$ that is also the vapour of a
phase change is refused, naming the gas and the phase change: pyrolysis water is then a
species of its own. A gas
in $\mathcal L$ that a reaction without a reactant in $\mathcal L$ also produces
has no single origin: the set-up throws an `ArgumentError` naming the gas and
both groups of reactions, and the gas must be modeled as one species per
lineage.

> **Implementation note.** `dry_gas_flags(material)` (`src/Materials/materials.jl`)
> returns the flags as an `NTuple{NC,Bool}`. Its only caller is the
> `LateralShrinkage` constructor (`src/Closures/lateral.jl`), so the rule is
> applied, once as the problem is set up, only when the material has a lateral
> law. `LateralShrinkage` stores the flags as `dry_gas`, and its history sources
> add the reaction mass sources of the flagged components into $G_i$.

### 4.6.5 Type-stable iteration over heterogeneous tuples

The defining performance pattern of the Materials subsystem is the use of
`@generated` functions and recursive tuple decomposition to **unroll** every
loop over the (heterogeneous) component and reaction tuples at compile time. A
naive `for c in material.components` over a heterogeneous tuple would box each
element and allocate; instead, e.g., the cell's heat-capacity sum
$C_i = \sum_j m_{j,i}\,c_{p,j}(T)$ is a recursion over the tuple of the cell's
masses and the tuple of the components' heat-capacity laws
(`src/States/caloric.jl`):

```julia
@inline _heat_capacity_sum(acc, m::Tuple, c::Tuple, T) = _heat_capacity_sum(
    iszero(first(m)) ? acc : acc + first(m) * first(c)(T),
    Base.tail(m),
    Base.tail(c),
    T,
)
@inline _heat_capacity_sum(acc, ::Tuple{}, ::Tuple{}, T) = acc
```

Each call peels the first element of both tuples, whose concrete type is known,
and recurses on the tails; the compiler inlines the recursion into $N_C$
statically dispatched terms with no runtime loop. A component whose mass is
exactly zero is skipped (its term would add an exact zero), and `iszero` of a
dual number reads its partials too, so a derivative is never dropped. The same
idiom — a recursion on tuples or a `@generated` unroll — appears in
`evaluate_reactions!`, the species sources, the partial-pressure and
skeletal-volume sums, the strain rate, and the mixing-rule sums (Chapter 5). The
net effect is that the state mapping and the kernels allocate nothing per
evaluation: all composition-dependent dispatch is resolved at compile time, all
intermediate tuples are statically sized, and there are no dictionary lookups in
hot paths. `test/jacobian/test_allocations.jl` asserts zero bytes for one
residual and one colored-Jacobian evaluation on every configuration it builds.

### 4.6.6 Phase changes

A material's `phase_changes` tuple holds its two-way phase changes, each declared as

```julia
PhaseChange(:moisture, :water => :vapour; activity = CAST_SPRUCE, sorbents = (:wood,),
            saturation = WATER_SATURATION, latent_heat = 2.4417e6, exchange_rate = 1e3)
```

with the liquid and its vapour named, or given as indices, like a reaction's
components. The declaration carries the rest of the closures of §6.7:

- **the sorbents**, the solids whose concentrations carry the liquid in the moisture
  content (6.10): a tuple of names or indices (weight one) or of `name => weight`
  pairs. There is no default, because a char, say, does not hold water as the wood it
  comes from does; at least one weight must be positive;
- **the activity law** `a(X, T)`, an `AbstractActivity`: `CASTIsotherm` with its six
  parameters and the two fitted sets `CAST_SPRUCE` and `CAST_BEECH`, `FreeLiquid` for
  a liquid the solid does not hold, or `ActivityFunction(f)` for an isotherm given as a
  function (§6.7.2). Every law answers `activity(law, X, T)` and
  `sorption_heat(law, X, T, M)`, generic in the number type;
- **the saturation curve** $p_{\text{sat}}(T)$, any property function of temperature,
  by default `WATER_SATURATION`, the vapour-pressure equation of IAPWS-95 (6.12);
- **the latent heat** at $T_{\text{ref}}$ and **the exchange rate** $K_{\text{pc}}$
  (§6.7.4, §6.7.5).

The constructor returns a pending form, resolved when the `Material` is built: the
names become indices and the vapour's molar mass is copied in. The `Material` refuses,
naming the phase change, a liquid that is not a `LiquidComponent`, a vapour that is not
a `GaseousComponent` with a positive molar mass, a sorbent that is not a
`SolidComponent` or is named twice, and two phase changes of one liquid; the
constructor refuses a negative or non-finite weight, sorbents none of which has a
positive weight, an exchange rate that is not positive and finite and a latent heat
that is not finite. A liquid may also be the reactant or a product of a `Reaction`.

The resolved tuple is the `Material` type parameter `PC`, so the kernel specialises on
it as on the reactions (§4.6.5); a material with an empty tuple builds no phase-change
kernel. `n_phase_changes(material)` counts them. Several rules read the phase changes
beside the reactions: the vapour of a phase change is not dry gas (§4.6.4), its liquid
is not reactive inventory and leaves no residue (§11.7.4, §14.3.2), and the strain rate
of a moving mesh reads its mass sources (§10.2).

> **Implementation note.** `PhaseChange` and its resolution:
> `src/Materials/phase_changes.jl`. The activity laws: `src/Materials/activity.jl`.
> `WATER_SATURATION`: `src/Materials/saturation.jl`. The rate, heat and moisture content
> forward from the resolved `PhaseChange` to functions of scalars and law objects
> (`src/Physics/phase_change.jl`), so every caller evaluates one statement of the law.

---

## 4.7 Time- and temperature-parameter evaluation

Several kernels accept "flexible" parameters that may be a constant, a function
of time, or a property function — for example a boundary heat flux $q(t)$, a
ramped convective coefficient, or a temperature-dependent property given as a
property object. Two thin, AD-preserving dispatch helpers normalize these.

**Time-dependent parameters** (`evaluate_param(param, t)`):

$$
\texttt{evaluate\_param}(p, t) =
\begin{cases}
\texttt{convert}(\mathrm{typeof}(t),\,p) & p::\text{Real},\\
p(t) & p::\text{Function}.
\end{cases}
$$

The `convert(typeof(t), p)` for a constant returns a value in the number type
of its argument, so the helper is type-stable for every argument type. In a
residual evaluation $t$ is a plain number: a dual-number time is not supported,
and the time derivative of the right-hand side is zero or a finite difference
(§15.5.1). Where a
time-dependent parameter meets the state, the kernel promotes it explicitly
(the thermal boundary kernel adds `zero` of the state's element type to a
prescribed flux it evaluates), and parameter sensitivities are finite differences of whole
solves (Chapter 17).

**Temperature-dependent parameters** (`evaluate_param_T(param, T)`):

$$
\texttt{evaluate\_param\_T}(p, T) =
\begin{cases}
\texttt{convert}(\mathrm{typeof}(T),\,p) & p::\text{Real},\\
p(T) & p::\text{Function},\\
p(T) & p::\text{AbstractPropertyFunction}.
\end{cases}
$$

with the same type-preserving `convert` for constants. Here the conversion
matters: the temperature carries `ForwardDiff.Dual` numbers in every
colored-Jacobian pass — the surface temperature of the surface energy balance,
for example, at which a `RadiativeBC` evaluates an emissivity given as a law — so
a bare `Float64` constant is promoted to the dual type and the computation stays
in the AD number type end to end. A dedicated fast-path method short-circuits the
most common case:

```julia
@inline evaluate_param_T(param::ConstantProperty, T) = param.value
```

This bypasses the `param(T)` dynamic-dispatch hop and reads the value field
directly — measurable in tight loops where the same constant property is queried
per cell per step.

**Parameters of position and time.** A boundary parameter given as `AtFace(g)`,
$g(\mathbf x,t)$, is bound at each face before either helper sees it: the kernel
replaces it by a `FaceValue` holding $g(\mathbf x_f,t)$ at the face centre
$\mathbf x_f$ (§12.7.5), and both helpers return that value as they return a
constant, so an emissivity or a film conductance given this way is not a function of
the surface temperature. On a moving mesh the value carries the dual parts of the
face position, which is how its dependence on the node positions reaches the
Jacobian.

> **Implementation note.** `evaluate_param`, `evaluate_param_T`, and the
> `ConstantProperty` fast path in `src/Materials/property_functions.jl`.

---

## 4.8 Comparison with reference solvers

A material definition distinguishes the density properties assigned to a
material from its component mass concentration $m_j/V$. FDS calls the latter
a component density, $\rho_{s,j}$; it is the same quantity as our $\xi_j$.
Total inventory densities can include different components, as shown below.
The comparison uses the version scope of §1.6.5; §5.15 covers mixing rules.

| Aspect | Pyrolysis.jl | ThermaKin2Ds | Gpyro V2 | FDS 6.11.0 solid wall |
|:---|:---|:---|:---|:---|
| Material components | solid, liquid and gas | solid, liquid and gas | condensed species and separate gas species | condensed materials; external gas species |
| Total inventory density | $\sum_{\mathrm{all}}\xi_j$, including retained gas | $\sum_{\mathrm{all}}\xi_j$, including retained gas | $\bar\rho$, condensed mass per cell volume | $\rho_s=\sum_{S,L}\xi_j$, condensed mass per cell volume |
| Property functions | constants, callables and tables | specified temperature function | power laws and optional thermal terms | temperature ramps for thermal properties |
| Match before comparing | component phases and property functions over the temperature range used | property curves and the mixture swelling law | each property law and the condensed inventory it applies to | ramp units, interpolation and enthalpy datum |

### 4.8.1 ThermaKin2Ds

ThermaKin2Ds distinguishes solid, liquid and gas components, carrying their
masses and the element temperature (TK §§1, 3). Its all-component storage
coefficient has the same form as ours,

$$
\rho c_p^\mathrm{eff}=\sum_{j=1}^{N_C}\xi_jc_{p,j}(T).
\tag{4.11}
$$

TK Eq. 1 specifies $p_0+p_1T+p_2T^n$ for density, heat capacity,
conductivity and gas transfer; component emissivity and absorption are
constant. The same temperature-function family is available for reaction
heat. These laws can be represented by Pyrolysis.jl callables, but TK's
mixture swelling law must also match to obtain the same volume fractions
(§10.11.1). Matching a property curve alone does not match its mixture value.

### 4.8.2 Gpyro V2

V2's $\bar\rho$ is the bulk density of the condensed mixture in vacuum,
excluding pore-gas mass (GP §§2.1, 4.1). It is therefore not generally
$\sum_{j\in\mathrm{all}}\xi_j$. The
[mass and volume-fraction reconstruction](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_mass.f90#L495-L632)
uses that condensed basis. Its reaction parameter $\chi_k$ and solid yield
$\mathrm{SF}_k$ are distinct from our bulk-density volume law and
lateral conversion variable (§10.11.2).

GP §§2.1–2.5 and V2 user guide §9 define power-law properties, an optional
Gaussian melting heat-capacity contribution and a $T^3$ radiative conductivity
term. The [component laws](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_funcs.f90#L345-L422) and
[mixture assembly](https://github.com/Gedeben/GPYRO-V2/blob/bff0126c68f2a35c084ef04490ae327185f281a3/src/common/gpyro_thermal.f90#L184-L305) implement these
thermal contributions. Gas heat storage follows the separate exchange option
in §7.8.2. Match both the property law and the inventory to which it applies.

### 4.8.3 FDS

FDS's standard wall model tracks condensed material components separately
from the external CFD gas. Its [density definitions](https://github.com/firemodels/fds/blob/FDS-6.11.0/Manuals/FDS_Technical_Reference_Guide/Solid_Chapter.tex#L203-L224)
give $\rho_{s,\alpha}=\rho_sY_\alpha$ for each component and
$\rho_s=\sum_\alpha\rho_{s,\alpha}$ for the condensed mixture.
Here $Y_\alpha$ is a mass fraction within that condensed mixture, while
our all-component mass fractions also include retained gas. FDS separately
specifies a material density property $\rho_\alpha$; that property is
distinct from the evolving concentration $\rho_{s,\alpha}$.
The [thermal-property assembly](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/wall.f90#L2817-L2844)
uses these component concentrations to assemble condensed heat storage
and conductivity.

FDS accepts temperature ramps for thermal properties. Its
[input processing](https://github.com/firemodels/fds/blob/FDS-6.11.0/Source/read.f90#L7585-L7615) samples those ramps
and constructs component enthalpies. A Pyrolysis.jl function or table must
match the units, interpolation and enthalpy datum over the temperature
range used. Reaction heat can also vary with temperature through FDS's
enthalpy accounting (§6.10.3); it is not generally a transferable scalar.

### 4.8.4 Sources and numerical evidence

TK Eqs. 1–4, 17 and §3 provide the component definitions. The V2 and FDS
source paths above are read alongside GP §2, V2 user guide §9 and the FDS
solid-phase chapter's component-averaged thermal properties (§1.6.5).
Pyrolysis.jl's component and property interfaces are defined in
`src/Materials/components.jl` and `src/Properties/`.

These are definition and property-law mappings. Numerical agreement requires
matching the resulting effective properties and coupled problem. User Guide
§§3.2, 3.3 and 3.5 provide the corresponding setup workflow.

---

## 4.9 Limitations and open issues

The following are documented limitations of the constitutive layer; several are
revisited where the relevant physics is developed.

1. **Single-reactant reactions only.** A `Reaction` has one reactant by
   construction. Multi-step schemes must be modeled as *sequences* of
   single-reactant reactions. Multi-reactant chemistry (e.g. genuine bimolecular
   char oxidation) would require each reactant to carry its own order and mass
   stoichiometry, and a revised mass-balance convention (Chapter 6).

2. **Intrinsic-density fallback may be unphysical.** When $\rho_{i,j}$ is not
   supplied it defaults to the bulk $\rho_j$, asserting the pure phase has no
   internal pores. For genuinely microporous solids this under-predicts porosity
   and over-predicts the matrix volume.

3. **Dry gas by lineage.** The pyrolysis-progress source counts the gases the
   solids give off through the reaction graph (§4.6.4). A species that both a
   solid and a non-solid lineage produce (water from decomposition and from
   drying, say) must be split into one species per lineage; the set-up refuses
   it otherwise.

4. **Kinked and AD-dependent property laws.** A `TableProperty` is differentiated
   segment by segment, so its derivative jumps at every knot and the integrator
   sees a kink in the Jacobian there. `CallableProperty` and `StateDependentProperty`
   are differentiated by propagating `ForwardDiff.Dual` numbers through the user's
   function, which must therefore be generic in its argument types (§4.5). The function
   of an `ActivityFunction` is differentiated in $T$ for its heat of sorption inside the
   dual numbers of the Jacobian, so it must accept nested dual numbers (§6.7.4).

5. **Heterogeneous-tuple compilation cost.** Preserving the exact component and
   reaction tuple types yields allocation-free, type-stable hot paths, but at the
   cost of recompiling the residual for each distinct material *shape*. Materials
   that differ only in numerical parameters share a compiled type; materials that
   differ in the *types* of their property functions do not.

6. **No temperature-dependent pre-exponential or pressure-dependent kinetics.**
   The Arrhenius property and `Reaction` carry constant $A$ and $E$ (no Kissinger/
   Ozawa $T$-dependent activation energy, no distributed-activation-energy
   tooling, no explicit pressure dependence). See Chapter 6.

7. **Heat-of-reaction sign mapping to reference codes.** Internally $h>0$ is
   endothermic ($Q_\mathrm{rxn}=-\sum_r h_r r_r$), whereas ThermaKin publishes
   $h>0$ as exothermic. Users porting parameters from ThermaKin must flip the
   sign; Gpyro V2 and FDS use the same convention as Pyrolysis.jl, and their heats
   are entered as published (Chapter 2, overload note H1; Chapter 6, §6.10.2).
