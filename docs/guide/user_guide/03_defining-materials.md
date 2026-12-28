# 3. Defining Materials, Components, and Properties

A `Material` is the physical heart of every Pyrolysis.jl simulation: it bundles the
condensed-phase and gaseous **components** that make up your sample, the
**reactions** that convert them into one another, the **property functions** that
give each component its temperature- (and optionally composition-) dependent
thermophysical behaviour, and the **mixing rules** that homogenize those component
properties into the effective bulk properties the solver actually integrates. This
chapter shows how to build each of these pieces with the real constructors, what
every field and default means, and how to assemble and validate a complete
material. The physics and derivations behind these objects live in the Technical
Reference (see Technical Reference §4 *Materials & Property Functions* and §5
*Effective Properties & Mixing Rules*); here the focus is on *how to specify* them
correctly.

Throughout, the spatial coordinate is `z` (through-thickness): `z = 0` is the
bottom/substrate, `z = L` is the top/exposed surface (see Technical Reference §1).
Composition is specified and reported as the **mass concentration** `ξ_j`
in kg·m⁻³; the integrator stores component cell masses `m_j` and derives
`ξ_j = m_j/V`. All inputs are SI: densities in kg·m⁻³, heat capacities in
J·kg⁻¹·K⁻¹, conductivities in W·m⁻¹·K⁻¹, activation energies in J·mol⁻¹.

---

## 3.1 Overview: the component → material hierarchy

The build order is always the same:

1. **Components** (`SolidComponent`, `LiquidComponent`, `GaseousComponent`) — each
   carries its phase as a *type*, so the solver dispatches on phase at compile
   time. Solids and liquids form the matrix; gases flow through it.
2. **Property functions** — every per-component thermophysical property (`ρ`, `c`,
   `k`, `λ`, `κ`, intrinsic density) is a callable of temperature. You may pass a
   bare number, a `(a, b)` tuple, a function, or an explicit property-function
   object; the constructors convert for you.
3. **Reactions** (`Reaction`) — single-reactant Arrhenius decomposition steps with
   product yields, activation energy, and heat of reaction. Components may be
   referenced by **symbol** (resolved automatically) or by integer index.
4. **Mixing rules** (`MixingSpec`, `MaterialMixing`) — pick how component thermal
   conductivity `k`, gas-transfer coefficient `λ`, and permeability `κ` are
   homogenized.
5. **Material** (`Material`) — the assembled object, validated together with the
   rest of the problem by `solve` (see §3.7).

A minimal end-to-end example (one solid, one gas, one reaction) appears in the
package's top-level docstring and in Chapter 2; this chapter expands every option.

> **A note on what is exported.** `using Pyrolysis` brings the *constructors* into
> scope: `SolidComponent`, `LiquidComponent`, `GaseousComponent`, `Material`,
> `Reaction`, `DepletionLimiter`, `VapourPressureLimit`, all property-function types, the `MixingRule` enum
> values, `MixingSpec`, and `MaterialMixing`. The various **helper and inspection
> functions** used in this chapter are *not* part of the curated top-level surface,
> so you reach them by qualifying through the submodule that defines them. This works
> the same way whether or not the function is exported from that submodule — Julia's
> `Module.name` syntax resolves any name defined in the module:
>
> - From the `Materials` submodule: `Pyrolysis.Materials.n_components`,
>   `Pyrolysis.Materials.n_reactions`, `Pyrolysis.Materials.dry_gas_flags`.
> - From the `Properties` submodule: the effective-property functions
>   (`Pyrolysis.Properties.effective_conductivity`,
>   `mixture_emissivity`, `mixture_absorptivity`, `effective_permeability`,
>   `skeletal_volume_fraction`, …; §3.5.4).
> - From the `Physics` submodule: `reaction_rate` and `one_sided_factor`
>   (Chapter 4).
>
> For convenience you may `using Pyrolysis.Internal`, which re-exports the union of
> every submodule's *exports* and so brings the exported helpers
> (`n_components`, `dry_gas_flags`, …) into scope
> unqualified. `Internal` is not the stable public surface; prefer qualified
> access in production code. Material validation happens at the problem level:
> build a `PyrolysisProblem` and `solve` validates it; see §3.7.

---

## 3.2 Defining components

### 3.2.1 `SolidComponent`

```julia
virgin = SolidComponent(:virgin; ρ=530., ρ_intrinsic=1500.,
    c=(1500.,1.), k=.12, ε=.88, λ=2e-5, κ=1e-15)
char = SolidComponent(:char; ρ=150., ρ_intrinsic=1950.,
    c=1000., k=.10, ε=.95, α=5., λ=2e-5, κ=1e-12)
```

Bulk density `ρ`, heat capacity `c` and conductivity `k` are required.
The constructor's `ρ` is the component's apparent density, its own pores
included: the concentration at which it fills a cell alone. Set its amount in a
mixture through `ξ_initial` (§5.10). An FDS component density `ρ_{s,j}`
corresponds to that concentration, while FDS's material density property
is a separate input (§1.3; Technical Reference §4.8.3).

Every solid is part of the gas-transport matrix, so under `LumpedTransfer` it
requires explicit superficial transfer `λ`. Zero `λ` closes wall transfer independently of `κ`; zero permeability closes
Darcy flow. Neither coefficient is inferred from gas loading.

`k`, `κ` and `λ` may take one value per material axis, `PerAxis(a₁, a₂, a₃)`, for
a material whose conductivity and permeability depend on the direction, as wood's do
along and across the grain; a line then declares the axis it runs along, and on a
mesh of two or three dimensions the problem gives the frame of the material's axes,
its `orientation`, under which the conductivity, the permeability and the transfer
coefficient each keep their three values, mixed axis by axis (§3.3.4, §6.8.5). Every
other property takes one value.

`ε` accepts a temperature law; `absorptivity` sets a constant incident-radiation
absorptivity, with `nothing` applying Kirchhoff's relation. `α` is the mass-based
absorption coefficient of radiative transfer in the solid, read only under
`RADIATIVE_TRANSFER`, where every cell absorbs and emits at `Σ ξ_j α_j`. Under
radiative transfer a component's `absorptivity` applies to a collimated or cone
heater only, and a diffuse heater on such a material is refused (§5.6).

Bulk density `ρ` sets the volume a condensed component holds: its bulk
occupancy `ξ/ρ` drives the volume-change law and weights conductivity,
emissivity and absorptivity. Specify intrinsic density or pure-phase porosity
to describe its skeletal volume. Full signatures and units are in §16.2.1.

On a moving mesh `ρ` must be a number: a solid or liquid whose `ρ` is a law of
temperature is refused there, since the strain rate carries no thermal
dilation (Technical Reference §10.1.1). A fixed mesh accepts one. A char's `ρ`
sets the residue thickness: produced with yield `y` from a virgin of density
`ρ_v`, a char whose measured thickness is the fraction `f_c` of the virgin's at
the heat flux of interest has `ρ = y ρ_v / f_c`. A char conductivity fitted with
the model belongs to that density (Technical Reference §10.2).

Conductivities are *apparent*: `k` is the conductivity of the component as a
porous bulk at its own porosity, pore gas included, and a gas component's `k` is
never mixed in while any condensed matrix remains (Technical Reference §5.5).
Give a char the conductivity measured on char, not on carbon; give a wood its dry
conductivity when moisture is a separate component, since the moisture conducts
by its own volume share; and where radiation crosses the pores or passes through
a semi-transparent solid, put it into `k` as a `T^3` term,
`k = k₀(T) + 16 n² σ T³ / (3 β)`, rather than into a constant chosen at one
temperature. That term is for `SURFACE_ABSORPTION`. Under `RADIATIVE_TRANSFER` the
solid's radiation travels through the radiation rows at the components' `α`, so `k`
is the conductive part: do not also add a Rosseland term for that band, and nothing
is subtracted for you. Radiation across pores smaller than a cell, as in a char,
is not resolved by the rows and stays in `k` (Technical Reference §5.5, §8.6). Heat capacities `c` are sensible: reaction and latent heats go into
the reactions and phase changes, and a `c` law must stay physical over the temperatures a solve
reaches, so continue a fit beyond its measured window at its low-temperature
slope or hold it constant (Technical Reference §5.4).

---

### 3.2.2 `LiquidComponent`

Liquids have the condensed component fields. Their defaults are `ε=.95`,
`κ=0` and `λ=nothing`. A liquid moves with the skeleton like a solid: it holds
the volume `ξ/ρ` in the volume-change law and conducts and emits by its volume
share. It is part of the gas-transport matrix only if it declares `λ` or a
nonzero `κ`, and then needs explicit `λ` under `LumpedTransfer`.

```julia
moisture = LiquidComponent(:moisture; ρ=1000., c=4180., k=.60)
melt = LiquidComponent(:melt; ρ=900., φ=.02, c=2000., k=.2,
                       λ=1e-6, κ=0.)
```

Bound moisture declares neither, so it carries no matrix transport weight; it
shrinks the wood as it dries, conducts and emits by its volume share, occupies
skeletal volume and stores heat. It leaves and returns through a phase change
(§4.14), which evaporates it into its vapour and condenses or resorbs the vapour
toward sorption equilibrium. The melt declares `λ`, so it joins the
transport matrix and its `λ` enters the gas-transfer mixture. The initialized
sum of all condensed skeletal volumes must leave resolved positive gas pore
volume.

Bound water swells wood by about its own volume, so the dry wood and its water
share the cell: their bulk occupancies sum to one. With `ρ` the wood's oven-dry
density (oven-dry mass over oven-dry volume), `ρ_w` the water's and `MC` the
dry-basis moisture content, initialize

```julia
ξ_wood  = ρ / (1 + MC * ρ / ρ_w)
ξ_water = MC * ξ_wood
```

and give the pore vapour its equilibrium with the water, the air making up the rest
of the pressure (§4.14):

```julia
ξc    = (ξ_wood, ξ_water, 0.0, 0.0)            # wood, water, vapour, air
ξ_v   = equilibrium_vapour_concentration(material, ξc, T₀)
p_v   = equilibrium_vapour_pressure(material, ξc, T₀)
ξ_air = background_gas_concentration(material, :air, ξc, T₀; P = 101325.0 - p_v)
```

Setting `ξ_wood = ρ` and adding the water on top overfills the cell: the slab
holds more mass than its thickness admits, and it dries to a wood denser than
`ρ`. On a moving mesh `setup` warns when the condensed occupancies `Σ ξ_j/ρ_j`
of a cell depart from one by more than `1e-3` and some reaction changes the
condensed volume.

A liquid is a bound liquid: it holds its own volume, as bound water does below
the fibre saturation point (a dry-basis moisture content of about 0.3). Above
it, free water fills existing pores and shrinks nothing as it leaves, so the
model overstates drying shrinkage there, and vapour that condenses above the
isotherm's capacity swells a moving mesh.

The moisture model has these limits. Below fibre saturation it is tested by the
moist-wood suites as far as they go: the temperatures of drying wood, the cold-side
plateau, the water lost along the grain, the back-face shoulder of thin treated-pine disks
at one flux, and the pore pressure while the water leaves wet cubes, within a factor of two.
Across the grain the water lost
falls short, consistent with the water the end grain of the test blocks carries; the model
builds a moisture bank that the sliced profiles do not show and that is smaller than a
resistive record shows; and no single transfer coefficient, or pair of transfer
coefficient and permeability, matches all the measurements of one case together (Technical
Reference §18.6.3). Above fibre saturation
free water evaporates and condenses at the saturation pressure but has no
capillary flow. One isotherm serves sorption and desorption, with no hysteresis.

---

### 3.2.3 `GaseousComponent`

```julia
air = GaseousComponent(:air; M=0.02897, c=1006., k=0.026)
product = GaseousComponent(:product; M=0.044, c=1200., k=0.03)
```

`M` is a positive molar mass [kg/mol]. Heat capacity `c`, conductivity `k`,
emissivity `ε` and absorption `α` have their usual property-law
meaning. Gases carry no matrix `λ` or `κ`. `LumpedTransfer` uses coefficients
on the condensed matrix; `DustyGas` derives gas-specific Knudsen transport
from molar mass and pore geometry. Gas loading does not enter matrix transport
weights or the volume-change law. Bulk concentration is stored per total cell volume;
the central pore EOS divides by skeletal porosity to obtain intrinsic density.

---

### 3.2.4 Bulk and intrinsic density, pore volume

The condensed bulk density `ρ` defines volume-change and mixing data. The
intrinsic density `ρ_intrinsic` defines skeletal occupancy. For constant bulk
density, `φ` is a convenient alternative: `ρ_intrinsic=ρ/(1-φ)`.

```julia
matrix = SolidComponent(:matrix; ρ=500., ρ_intrinsic=1500.,
    c=1500., k=.2, λ=1e-5, κ=1e-14)
```

For the actual initialized composition, pore volume is
`φ = 1 - sum(ξ[j]/ρ_intrinsic[j](T) for condensed j)`. It must be resolved and
positive in every gas-bearing cell, even for sealed gas and zero permeability;
a cell whose region holds no gas (§7.1.4) has no pore state and no such
requirement. A missing intrinsic density defaults to bulk density; a partially filled cell
can therefore still be admissible. A name search cannot determine admissibility.
A liquid outside the transport matrix still counts in skeletal occupancy.
For dense melts, an explicit nominal pore volume requires joint porosity,
mesh and tolerance qualification (§7.5); the numerical divisor floor is not a
physical porosity choice.

---

### 3.2.5 Inspecting a component

Phase predicates and accessors dispatch statically on the component type:

```julia
is_solid(virgin)        # true
is_gas(gas)             # true
is_liquid(moisture)     # true
phase(virgin)           # SOLID  (a Phase enum value)
molar_mass(gas)         # 0.044  (0.0 for solids/liquids)

# Density / property accessors (qualify through Materials):
virgin.density(300.0)                                     # bulk ρ at T (property field)
Pyrolysis.Materials.get_intrinsic_density(porous, 300.0)  # skeletal ρ
Pyrolysis.Materials.get_permeability(char, 500.0)         # κ at T (0 for gases)
Pyrolysis.Materials.get_emissivity(char, 800.0)           # ε_j(T)
Pyrolysis.Materials.get_absorptivity(char, 800.0)         # a_j: absorptivity, else ε_j(T)
```

---

## 3.3 Property functions

Every per-component thermophysical property is an `AbstractPropertyFunction`: a
callable `p(T)` (and, for some, `p(T, ξ)`). You rarely construct these directly —
the component constructors call `to_property` on whatever you pass — but knowing the
types lets you express any temperature dependence you need.

### 3.3.1 Shorthand conversions (`to_property`)

`to_property` (internal: `Pyrolysis.Materials.to_property`) maps convenient inputs to
property objects, and the component/reaction constructors apply it automatically to
`ρ`, `c`, `k`, `λ`, `κ`, `ρ_intrinsic`, and `h`:

| You pass | You get | Meaning |
|---|---|---|
| a `Real` number, e.g. `0.21` | `ConstantProperty(0.21)` | constant in `T` |
| a 2-tuple `(a, b)` | `LinearProperty(a, b)` | `a + b·T` |
| a 1-arg function `T -> …` | `CallableProperty` | arbitrary `f(T)` |
| an `AbstractPropertyFunction` | passes through unchanged | explicit object |

So `k = 0.21`, `k = (0.20, 1e-4)`, `k = T -> 0.20 + 1e-4*T`, and
`k = LinearProperty(0.20, 1e-4)` are four equivalent ways to specify a conductivity.

### 3.3.2 The property-function types

All are exported by `using Pyrolysis`.

**`ConstantProperty(value)`** — `p(T) = value`.

```julia
k = ConstantProperty(0.21)
```

**`LinearProperty(a, b)`** — `p(T) = a + b·T`. Equivalent to the `(a, b)` shorthand.

```julia
cp = LinearProperty(1420.0, 2.5)   # cp(T) = 1420 + 2.5·T
```

**`PolynomialProperty(coeffs::NTuple)`** — `p(T) = c₀ + c₁T + c₂T² + …`, evaluated
with `evalpoly` (numerically stable, Horner form). Pass the coefficients
low-order-first as a tuple:

```julia
cp = PolynomialProperty((1000.0, 2.0, 0.001))   # 1000 + 2T + 0.001T²
cp(300.0)   # = 1690.0
```

**`SutherlandProperty(μ_ref, T_ref, S)`** — Sutherland's law
`μ_ref (T/T_ref)^{3/2} (T_ref + S)/(T + S)`; `SutherlandProperty()` is air
(1.716e-5 Pa·s at 273.15 K, `S = 110.4` K, so `μ(300 K) ≈ 1.846e-5` Pa·s), the
default pore-gas viscosity of a `Material` (§3.6.1).

**`ArrheniusProperty(A, E)`** — `p(T) = A · exp(−E / (R_g·T))`, `E` in
J·mol⁻¹. Mostly used for rate-constant-shaped properties; reaction kinetics
themselves are specified on the `Reaction` (§3.4), not as an `ArrheniusProperty`.

```julia
p = ArrheniusProperty(8.5e12, 188e3)
```

**`TableProperty(temperatures, values)`** — tabulated `(Tᵢ, vᵢ)` with linear
interpolation. Both arguments are tuples; **temperatures must be strictly
increasing** (the constructor errors otherwise). Queries outside the table
**extrapolate flat** (clamp to the nearest endpoint value). A binary search is used
for tables with more than 8 entries.

```julia
k = TableProperty((300.0, 400.0, 500.0), (0.20, 0.22, 0.25))
k(350.0)   # = 0.21  (linear interpolation between 0.20 and 0.22)
k(250.0)   # = 0.20  (flat extrapolation below the table)
```

**`CallableProperty(func)`** — wraps any `f(T) -> value`. Use for closed-form
dependences not covered by the other types:

```julia
k = CallableProperty(T -> 0.10 + 3.0e-4 * (T - 300.0))
```

**`StateDependentProperty(func)`** — a property that depends on both temperature and
the full cell concentration vector, `f(T, ξ) -> value`. This is the mechanism for
**composition-dependent heats of reaction**, such as a pyrolysis heat that changes
as the char forms. (The heat of a liquid's evaporation and sorption is not one of
these: it belongs to the liquid's phase change, §4.14.)

```julia
# A pyrolysis heat that switches from h₁ to h₂ once the wood has lost the mass
# fraction x_s; ξ is the full mass-concentration tuple, so you index the wood yourself.
WOOD_IDX, ρ_dry, γ = 1, 430.0, 0.25            # wood index, oven-dry density, char yield
h₁, h₂, x_s = 400e3, -200e3, 0.40
heat_pyrolysis = StateDependentProperty((T, ξ) -> begin
    x = (1 - γ) * (1 - ξ[WOOD_IDX] / ρ_dry)    # mass lost per kg of dry wood
    s = 0.5 * (1 + tanh((x - x_s) / 0.01))
    (1 - γ) * ((1 - s) * h₁ + s * h₂)          # [J/kg], h > 0 endothermic
end)
```

A `StateDependentProperty` **must** be called with state: `p(T, ξ)`. Calling it with
only `T` raises an error. When used as a reaction heat, the kinetics evaluation
passes `ξ` automatically. See §3.4.5 and Technical Reference §6.6.

### 3.3.3 Derivatives (for the implicit Jacobian)

You never supply derivatives. The Jacobian is colored sparse forward-mode
automatic differentiation of the residual (Chapter 11), so every property law is
evaluated with dual-number arguments and its exact derivative comes out of the
same evaluation: the slope of the piecewise-linear interpolant for a
`TableProperty`, the derivative of your function for a `CallableProperty`, and
both `dp/dT` and `∂p/∂ξ_j` for a `StateDependentProperty`. A callable must
therefore be generic Julia code — do not restrict its arguments to `Float64`.
A law that holds `max(T, T₀)` or `min(T, T₀)` has a kink at `T₀`: at a state exactly
on it, as where a solve starts at `T₀` (`examples/06_cone_calorimeter.jl`, whose heat
capacity holds `max(T, 300.0)`, starts at 300 K), the Jacobian takes one of the two
one-sided derivatives, chosen by ForwardDiff's rule for a tie, and the residual is
not affected.

Every law evaluates on the property bracket
`[200, 3000]` K (its argument is clamped to it, so a nonphysical Newton trial
temperature cannot reach a fractional power), and the derivatives are zero
outside the bracket. The kernels hand the laws the cell's trial temperature, the
cell temperature smoothly clamped into the bracket with 1 K transitions, which is
the cell temperature itself on every physical state. See Technical Reference
§4.4–§4.5.

**Heat capacity and the sensible enthalpy.** The energy rows also use each
component's sensible enthalpy `h_j(T) = ∫_{T_ref}^{T} c_{p,j} dT′`
(`T_ref = 298.15` K): in the enthalpy carried by the gas flux and, with
`energy_state = :enthalpy`, in the energy state itself. Constant, linear,
polynomial and tabulated heat capacities are integrated in closed form; any other
law (a function, an Arrhenius or Sutherland law) is integrated once when the
problem is set up, on a 1 K grid over the bracket, and interpolated by cubic
Hermite polynomials, so its derivative is exact to that interpolant.

### 3.3.4 One value per material axis: `PerAxis`

A solid's or a liquid's conductivity `k`, permeability `κ` and gas transfer
coefficient `λ` may take one value per material axis, `PerAxis(a₁, a₂, a₃)`, in the
material's axis order (for wood: longitudinal, along the grain; radial; tangential).
Each entry is anything a scalar property accepts: a number, an `(a, b)` linear law, a
function of temperature or a property object. A line declares the material axis it
runs along, `line_mesh(x; material_axis = 1, 2 or 3)` (also a keyword of
`uniform_mesh` and `stretched_mesh`, §6.2), and its problem is solved with every
per-axis property replaced by its entry along that axis. One material then serves a
sample along each axis:

```julia
using Pyrolysis

wood = SolidComponent(:wood; ρ = 450.0, ρ_intrinsic = 1500.0, c = 1500.0, ε = 0.9,
                      k = PerAxis(0.30, 0.13, 0.12),        # W/(m·K)
                      κ = PerAxis(1e-13, 1e-16, 1e-16),     # m²
                      λ = PerAxis(1.5e-5, 1.5e-6, 1.5e-6))  # m²/s
char = SolidComponent(:char; ρ = 120.0, ρ_intrinsic = 1800.0, c = 1100.0, k = 0.08,
                      κ = 1e-12, λ = 1e-5)
gas  = GaseousComponent(:gas; M = 0.03, c = 1100.0, k = 0.03)
material = Material(name = :wood, components = (wood, char, gas),
    reactions = (Reaction(:pyrolysis, :wood => (:char, :gas);
                          A = 5e9, E = 1.4e5, h = 3e5, yields = (0.25, 0.75)),))

ξ_gas = background_gas_concentration(material, :gas, (450.0, 0.0, 0.0), 300.0)
bc_set = BoundaryConditionSet(
    thermal = (top = RadiativeFluxBC(4e4) + ConvectiveBC(h = 10.0, T_inf = 300.0),),
    mass = (top = AmbientGasBC(GasReservoir(P = 101325.0, T = 300.0,
                                            mole_fractions = (gas = 1.0,))),),
)
deck(mesh) = PyrolysisProblem(mesh = mesh, material = material, bc_set = bc_set,
                              ξ_initial = [z -> 450.0, z -> 0.0, z -> ξ_gas],
                              tspan = (0.0, 60.0))

along  = solve(deck(uniform_mesh(0.02, 40; material_axis = 1)))  # the grain along the line
across = solve(deck(uniform_mesh(0.02, 40; material_axis = 2)))  # radially across it
along.surface_T[end], across.surface_T[end]    # ≈ 1073 K and 1208 K
```

The surface of the across-grain sample runs hotter, its conductivity being the
smaller. `along_axis(material, 2)` is the material that sample solves with: the wood
rebuilt with `k = 0.13`, `κ = 1e-16` and `λ = 1.5e-6`, the char, the gas and the
reaction as they are. A line along axis `a` with the per-axis material gives exactly
the solution of the same line with that scalar material, and the mixing rules (§3.5)
apply to the entries along the line's axis as to any scalar property. The solution keeps
the problem as you built it (`along.problem.material` is the per-axis material).

On a mesh of two or three dimensions the problem gives the frame of the material's axes
at every position, `PyrolysisProblem(...; orientation)` (§6.8.5), and the conductivity,
the permeability and the gas transfer coefficient keep their three entries: each cell's
value along each axis is mixed from its components' by the material's rule (§3.5), axis
by axis, a component with one value giving it to every axis, and the flux through a face
is formed in the frame at that face: the conduction from each cell's tensor
`Σₐ kₐ eₐ eₐᵀ`, the gas transport from each cell's coefficients along the face's normal,
`Σₐ cₐ (eₐ·n)²` of its values `cₐ` along the axes `eₐ` of that frame (§6.8.5).
`setup` works on the material along its first axis for everything else
(`along_axis(material, 1)`). The material above, whose wood has a positive permeability
along every axis, is therefore accepted on a mesh of two dimensions under an orientation
as on a line, the mesh fixed or moving under the column closure (§6.8.5); §5.11.6 runs a
planar section of a wood with its grain along it.

What is refused, with an `ArgumentError`:

- a `PerAxis` for `ρ`, `ρ_intrinsic`, `c` or `ε`, or for any property of a gas
  (`component :w: ρ takes one value; a solid's or a liquid's k, κ and λ take one per
  material axis`), and a `PerAxis` entry that is itself a `PerAxis`;
- an entry that fails the property check on the bracket, named by its axis
  (`component :w: thermal conductivity along axis 2 is -0.1 W/(m·K) at T = 200.0 K`);
- a material with a per-axis property on a line that declares no axis
  (`component :wood of material wood has a property per material axis, and the line
  declares no material axis: line_mesh(x; material_axis = 1, 2 or 3)`), on a mesh of
  more than one dimension whose problem gives no orientation (`component :wood of
  material wood has a property per material axis, and on a mesh of more than one
  dimension the problem gives the material's orientation: PyrolysisProblem(...;
  orientation = ...)`), even where the entries are one law, by `validate_problem`,
  `setup` and `solve`;
- an orientation on a line (`a line takes no orientation: its material runs along the
  axis its mesh declares, line_mesh(x; material_axis)`), by `PyrolysisProblem`;
- evaluating a per-axis property itself: `wood.thermal_conductivity(300.0)` throws, so
  read a value through `along_axis` first.

A liquid's membership in the gas-transport matrix follows the entries along the line:
a liquid with no `λ` whose permeability is zero along the grain and positive across it
takes no part in the transport of a column along the grain. On a mesh of two or three
dimensions the membership is decided along each material axis, for the coefficients
along that axis: such a liquid weights the mixing of the coefficients across the grain
and not of those along it. The transport domain (§7.5.2) follows each axis's membership
too: a cell's transport-matrix occupancy is read along the first axis and along each
axis in the mesh's directions at some face whose membership differs from it (an axis
normal to the plane of a planar section enters no flux and is not read), the solve ends
where the domain ends along any of them, and `setup` refuses a cell that holds gas and starts outside it along such an axis
(`cell …: matrix_exhausted along material axis 2, matrix occupancy …, skeletal occupancy
…; supply applicable endpoint data or stay in the declared matrix domain`).
The check of a mixing rule's transport support runs along each material axis that lies
in the mesh's directions at some face, its refusal naming the axis (`… (along material
axis 2)`).

---

## 3.4 Defining reactions

Reactions convert one reactant component into one or more product components by
Arrhenius kinetics. They are usually attached to a material when you build it. The
full physics — smooth temperature gates, the depletion limiter, species sources — is
in **Chapter 4** and Technical Reference §6; here we cover the constructor surface
enough to build a material.

### 3.4.1 Constructor forms

`Reaction` has one constructor:

```julia
Reaction(name, reactant => products;
         A, E, h, yields = (1.0,), n = 1.0, T_min = 0.0, T_max = Inf,
         gate_width = 1.0, basis = nothing)
```

`products` is one component or a tuple of any length, with one yield each.
Components are indices on both sides of the pair or names on both sides:

```julia
Reaction(:decomp, 1 => 2; A = 8.5e12, E = 188e3, h = 870e3)
Reaction(:decomp, :virgin => :gas; A = 8.5e12, E = 188e3, h = 870e3)
Reaction(:charring, 1 => (2, 3); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.8))
Reaction(:charring, :virgin => (:char, :tar, :gas); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.5, 0.3))
```

| Argument | Symbol | Meaning | Units | Default |
|---|---|---|---|---|
| `name` | — | reaction identifier (`Symbol`, positional) | — | required |
| `A` | `A_i` | Arrhenius pre-exponential | s⁻¹ | required |
| `E` | `E_i` | activation energy | J·mol⁻¹ | required |
| `h` | `h` | heat of reaction (number or property fn) | J·kg⁻¹ | required |
| `yields` | `ν_{i,j}` | mass yield of each product, summing to one | – | `(1.0,)` |
| `n` | `n_{i,j}` | reaction order in the reactant (must be ≥ 0) | – | `1.0` |
| `T_min` | `T_min,i` | lower temperature gate | K | `0.0` |
| `T_max` | `T_max,i` | upper temperature gate | K | `Inf` |
| `gate_width` | `w_gate` | tanh ramp width of both temperature gates (must be > 0 and finite) | K | `1.0` |
| `basis` | — | the reference as a fraction of the initial condensed mass, at orders other than one (§4.5) | – | `nothing` |

There must be one yield per product, each ≥ 0, summing to one, and the order must
satisfy `n ≥ 0`. The constructor always checks these and raises an
`ArgumentError` on a violation.

The temperature gates are smooth tanh ramps,
`0.5·(1 + tanh((T − T_min)/gate_width))` (mirrored for `T_max`), so the rate
and its Jacobian stay differentiable across the gate. The default 1 K width
suits kinetics that turn on over tens of kelvin; for gates that must act
nearly as hard switches (melting fronts, phase-change surrogates) use a
narrower width (e.g. `gate_width = 0.1`) and expect a stiffer Jacobian near
the gate. On a driving ΔT of only a few kelvin, a 1 K ramp visibly shifts
the effective switching temperature — narrow the gate accordingly. A gate is
not a moisture model: water held in a solid evaporates and condenses with its
vapour pressure, through a `PhaseChange` (§4.14).

### 3.4.2 Symbolic vs. index references

**Component names** are the recommended style: the `Material` constructor resolves
the names to indices using the `components` tuple, so you never track integer
positions by hand.

```julia
pyrolysis = Reaction(:pyrolysis, :virgin => (:char, :gas),
                     A = 1e10, E = 140e3, h = 500e3,   # h > 0: endothermic
                     yields = (0.25, 0.75),            # 25% char + 75% gas
                     T_min = 450.0)                    # gate below 450 K
```

**Indices** reference components by their 1-based position in the material's
`components` tuple. They are handy in programmatically generated schemes:

```julia
rxn = Reaction(:decomp, 1 => 2, A = 8.5e12, E = 188e3, h = 870e3)
# component 1 → component 2, single product, default order/gates
```

### 3.4.3 Heat-of-reaction sign convention

Pyrolysis.jl uses the **storage convention `h > 0 = endothermic`** (cools the
material). The volumetric source is `Q_rxn = −Σ h_r r_r`, so an endothermic reaction
produces `Q_rxn < 0`. This is the *opposite* of the ThermaKin publication
convention (`h > 0 = exothermic`); when you transcribe ThermaKin parameters, flip
the sign and normalize the reaction extent (Technical Reference §6.10.1).
Gpyro V2 and FDS use the convention of this package but still require basis and
unit checks. Examples:

```julia
endo = Reaction(:pyrolysis, :virgin => :gas, A = 1e10, E = 140e3, h =  500e3)  # cools
exo  = Reaction(:char_ox,   :char   => :ash, A = 1e6,  E = 120e3, h = -300e3)  # heats
```

When transferring a Gpyro V2 reaction with `CONSTANT_DHVOL=.TRUE.`, combine
its solid-product and volatile heats on a per-reactant basis; equal `DHS`
and `DHV` are one simple case. The other setting adds a temperature-dependent
sensible-enthalpy correction whose sign differs between the V2 user guide
and source. Technical Reference §6.10.2 gives the implemented conversion.

See the overload note H1 in the nomenclature and Technical Reference §6.6.

### 3.4.4 Yields and mass balance

For a single product the default `yields = (1.0,)` applies (one unit of
reactant → one unit of product). For several products you supply one yield each,
`yields = (y1, y2, …)`, and **mass conservation requires them to sum to `1.0`**.
The constructor enforces this and raises an `ArgumentError` on a violation.

```julia
# Charring: 1 kg virgin → 0.20 kg char + 0.80 kg gas
Reaction(:charring, :virgin => (:char, :gas),
         A = 1e15, E = 200e3, h = 500e3, yields = (0.20, 0.80))
```

Only **single-reactant** reactions are supported (the reactant is consumed with mass
stoichiometry 1.0). Multi-step schemes are modelled as *sequences* of single-reactant
reactions sharing intermediate components — see Chapter 4.

### 3.4.5 State-dependent heat

Pass a `StateDependentProperty` (§3.3.2) as `h` to make the heat depend on local
composition, such as the conversion-dependent pyrolysis heat above:

```julia
pyrolysis = Reaction(:pyrolysis, :wood => (:char, :gas);
                     A = 1e10, E = 150e3, h = heat_pyrolysis, yields = (0.25, 0.75))
```

Moisture is not dried by a reaction: its evaporation, condensation and heat of
sorption are a `PhaseChange` on the material (§4.14).

### 3.4.6 Verifying reactions

The `Reaction` constructor checks every reaction it builds: the product yields must
sum to the reactant mass 1.0 within a tolerance of `1e-10`, and an imbalance raises
an `ArgumentError`. `validate_problem(problem)` checks that every reaction of the
material names components the material has (§3.7).

---

## 3.5 Mixing rules: from component to effective properties

The solver integrates **effective** (homogenized) bulk properties, not individual
component properties. Three properties are mixed per material — thermal conductivity
`k`, gas-transfer coefficient `λ`, and permeability `κ` — and **each may use a
different rule**. Heat capacity, emissivity, and absorption are not
configurable: they always use fixed weighting rules (concentration- or
volume-weighted; see Technical Reference §5).

### 3.5.1 `MixingRule` and `MixingSpec`

The available rules are the `MixingRule` enum values (all exported):

| Rule | Formula | Valid channels |
|---|---|---|
| `PARALLEL` | `k = Σ_j v_j k_j` (volume-weighted, upper bound) | k, λ, κ |
| `SERIES` | `1/k = Σ_j v_j/k_j` (harmonic, lower bound) | k, λ, κ |
| `WEIGHTED` | `k = β·k_∥ + (1−β)·k_series` | k, λ, κ |
| `BRUGGEMAN` | EMT: `Σ_j v_j (k_j−k)/(k_j+2k) = 0` | **k only** |
| `CARMAN_KOZENY` | `κ = min(ℓ²φ³ / (180(1−φ)²), ℓ²)` (porosity-based) | **κ only** |

For thermal conductivity, `v_j` is the normalized condensed volume weight
`ξ_j/ρ_j` of the solids and liquids. For `λ` and component-based `κ`, replace
it with the normalized bulk occupancy `a_j ∝ ξ_j/ρ_bulk,j` of the transport
matrix (every solid, plus each liquid that declares `λ` or `κ`); gases do not
contribute. Mixing within
a cell is separate from matching total species flux through adjacent half cells
(Technical Reference §9).

A `MixingSpec` bundles a rule with its parameters:

```julia
MixingSpec(rule::MixingRule, β::Real = 0.5; length_scale::Real = NaN)
```

- `β` is the blend weight, used **only** by `WEIGHTED`, and must lie in `[0, 1]`
  (default `0.5`). It is harmlessly carried for other rules.
- `length_scale` (`ℓ`, the characteristic particle/pore diameter in metres) is used
  **only** by `CARMAN_KOZENY` and is **required** for it — the constructor errors if
  you request `CARMAN_KOZENY` without a positive, finite `length_scale`.

```julia
MixingSpec(WEIGHTED, 0.6)                       # 60% parallel / 40% series for k
MixingSpec(PARALLEL)                            # β ignored
MixingSpec(CARMAN_KOZENY; length_scale = 5e-5)  # ℓ = 50 µm
MixingSpec(BRUGGEMAN)                            # EMT (k channel only)
```

### 3.5.2 `MaterialMixing`

`MaterialMixing` holds the mixing rules of a `Material`, in the fields `k`, `λ`
and `κ`. Each channel accepts either a `MixingSpec` or a bare `MixingRule` (β
defaults to 0.5 for the bare form). The **defaults** are:

```julia
MaterialMixing(; k = MixingSpec(WEIGHTED, 0.5),   # conductivity
                 λ = MixingSpec(PARALLEL, 0.5),   # gas transfer
                 κ = MixingSpec(WEIGHTED, 0.5))   # permeability
```

```julia
mixing = MaterialMixing(
    k = MixingSpec(WEIGHTED, 0.5),                       # blended bounds
    λ = MixingSpec(PARALLEL),                            # parallel
    κ = MixingSpec(CARMAN_KOZENY; length_scale = 5e-5),  # porosity-based κ
)

# bare-rule shorthand (β = 0.5):
mixing2 = MaterialMixing(k = WEIGHTED, λ = PARALLEL, κ = SERIES)
```

If you omit `mixing` from `Material(...)`, the defaults above are used.

### 3.5.3 Choosing rules — guidance

- **Thermal conductivity `k`.** The default `WEIGHTED` with `β = 0.5` (midway between
  the parallel upper bound and series lower bound) is a sensible neutral choice. Use
  `BRUGGEMAN` for char-forming materials where the microstructure is random/
  self-similar — it captures percolation-like drops as a continuous phase breaks up
  (Technical Reference §5.5). `BRUGGEMAN` is solved by a Newton
  iteration and is valid **only for `k`**; requesting it for `λ` or `κ` raises an
  error at evaluation time.
- **Gas transfer `λ`.** `PARALLEL` (the default) is appropriate; EMT (`BRUGGEMAN`)
  is rejected for diffusivities because there is no physical EMT closure for them.
- **Permeability `κ`.** Two mutually exclusive approaches:
  1. **Component-based** (`PARALLEL`/`SERIES`/`WEIGHTED`): mix the per-component `κ`
     values you set on the solids/liquids.
  2. **Carman–Kozeny** (`CARMAN_KOZENY`): ignore component `κ` and compute
     permeability from **porosity** via `κ = min(ℓ²φ³/(180(1−φ)²), ℓ²)` — the
     packed-bed law capped at the free-flow scale `ℓ²` for very open structures
     (`φ ≳ 0.93`). It suits beds of grains. It has no basis for cellular or
     cracked media such as wood and char, where the narrowest openings and the
     cracks set the permeability; give those component `κ` values (Technical
     Reference §5.7.2).

Carman–Kozeny directly supplies the effective permeability, including when
all component permeabilities are zero. Both gas models use this permeability.
The material still needs resolved physical porosity and a qualified matrix
endpoint or termination domain (§7.5).

When porting a material, inspect the effective properties at the initial
state and at representative heated and reacted states. ThermaKin2Ds volume
fractions depend on its swelling law; Gpyro V2 and FDS thermal mixing uses
condensed volume fractions. Their per-length absorption coefficients also
need conversion before use as our mass-specific `α` (Technical Reference
§5.15). Matching conductivity or optical depth only at the initial state
does not establish the same evolving material.

### 3.5.4 Inspecting effective properties

The effective-property functions live in the `Properties` submodule (qualify them,
or `using Pyrolysis.Internal`). They take `(ξ, T, material)` where `ξ` is the
mass-concentration tuple; `material` below is any three-component material
(virgin, char, gas), such as the one of §3.6.2 without its moisture:

```julia
using Pyrolysis
P = Pyrolysis.Properties

ξ = (300.0, 50.0, 0.5)   # (virgin, char, gas) concentrations [kg/m³]
T = 600.0

sum(ξ)                                   # total bulk mass density
P.effective_conductivity(ξ, T, material)   # k_eff
P.effective_gas_transfer(ξ, T, material)   # λ_eff
φ = 1 - P.skeletal_volume_fraction(ξ, T, material)   # pore fraction (porosity)
P.effective_permeability(ξ, T, material, φ)          # κ_eff (CARMAN_KOZENY reads φ)
P.mixture_emissivity(ξ, T, material)       # ε_eff
P.mixture_absorptivity(ξ, T, material)     # a_eff (= ε_eff by Kirchhoff unless set)
P.effective_absorption(ξ, material)        # α_eff [1/m] (note: no T argument)

# Volumetric heat capacity ρc_p = Σ_j ξ_j c_p,j(T): every component, gas included
sum(ξ[j] * material.components[j].heat_capacity(T) for j in eachindex(ξ))
```

What the solver evaluates is the same functions, called by its state mapping at
each cell's trial temperature and at the positive part of each concentration
(a smooth one-sided guard that is exactly the concentration on physical states),
with smooth floors where a trial state could make them vanish: the conductivity
at 1e-6 W·m⁻¹·K⁻¹ where the gas transport reads it (conduction reads it
unfloored, so a cell with no mass left conducts nothing), the pore fraction at 1e-12, the gas viscosity at `MU_FLOOR`
(§3.6.1), and the cell's heat capacity `Σ_j m_j c_{p,j}(T)` at `RHO_CP_FLOOR`
(1e3 J·m⁻³·K⁻¹) times the cell's initial volume.

Two physics notes worth remembering (both in Technical Reference §5):

- **Heat capacity includes the pore gas.** The cell's heat capacity sums every
  component: `ρc_p^eff = Σ_j ξ_j c_{p,j}(T)`. The gas is at the matrix
  temperature and stores sensible heat like every other phase; the enthalpy its
  flux carries enters as the gas enthalpy flux `Σ_j J_j h_j` through each face
  (Technical Reference §7).
- **Conductivity and emissivity use the condensed volume fractions** — every
  solid and liquid by `ξ_j/ρ_j`, so bound moisture conducts and emits by its
  volume share, and gases carry no weight in these surface/matrix properties.
  This agrees with ThermaKin at zero gas swelling (Technical Reference §5.15).
  As a cell's
  matrix volume fraction drops through `1e-3 … 1e-4` the weights blend smoothly
  into the all-phase occupancy, so an emptied cell degrades to the gas-mixture
  conductivity instead of 0. Transport uses a separate basis, the bulk
  occupancy of the transport matrix: every solid, plus each liquid that
  declares `λ` or `κ`. Both superficial transfer and component-based
  permeability use those matrix weights, with an explicit endpoint and domain
  when that matrix disappears. Skeletal pore occupancy includes every condensed
  phase. Absorption retains concentration weighting.


---

## 3.6 Assembling a `Material`

### 3.6.1 The constructor

```julia
Material(; name::Symbol,
           components::Tuple,
           reactions::Tuple = (),
           phase_changes::Tuple = (),
           mixing = MaterialMixing(),
           lateral_shrinkage_law = nothing,
           depletion_limiter = DepletionLimiter(),
           gas_viscosity = SutherlandProperty(),
           gas_transport = LumpedTransfer())
```

| Keyword | Meaning | Default |
|---|---|---|
| `name` | material identifier (`Symbol`) | required |
| `components` | tuple of components | required |
| `reactions` | tuple of reactions (may be empty `()`) | `()` |
| `phase_changes` | tuple of phase changes of liquids into their vapours (§4.14; may be empty) | `()` |
| `mixing` | the `MaterialMixing`, with fields `k`, `λ`, `κ` | `MaterialMixing()` |
| `lateral_shrinkage_law` | `A(t)/A_0 = law(χ̄)` or `nothing` (identity) | `nothing` |
| `depletion_limiter` | `DepletionLimiter` applied to every reaction-rate evaluation (a C¹ rate factor that is zero at and below zero concentration and joins `tanh(ξ/threshold)` above it; §4.10) | `DepletionLimiter()` (`threshold = 1.0` kg·m⁻³, `join = 1.0`, `base_scale = 1e-8` kg·m⁻³, enabled) |
| `gas_transport` | declared pore-gas model and endpoint domain | `LumpedTransfer()` for gas-bearing materials |
| `gas_viscosity` | pore-gas dynamic viscosity μ(T) [Pa·s]; number, `(p0, p1)` tuple, `Function`, or property function | `SutherlandProperty()` (air) |

- **Component order defines the index space.** The first component is index 1, the
  second is 2, etc. The per-cell component masses of the state follow this order,
  and integer reaction references (§3.4.2) use it. Component names must be unique.
- **Reactions given by component names are resolved here.** Each name is matched
  against the `components` tuple's name→index map. An unknown name raises a clear
  error naming the offending reaction and component.
- **`lateral_shrinkage_law`** is the variable-cross-section (intumescence/shrink)
  hook; it must be a `Function` of the pyrolysis progress `χ̄` averaged over the
  body, or `nothing`. Most simulations leave it `nothing`. A material that carries a
  law must be solved on a moving mesh (`use_ale = true`): a planar line, or a planar
  or meridian section of quadrilaterals under the column closure (§7.6.2). `setup`
  refuses it otherwise. See Technical Reference §10.5 and Chapters 6 and 7.
- **`gas_viscosity`** matters only in lumped gas transport mode, where it enters as the
  mobility `κ/μ` — so getting μ wrong by a factor is exactly the same as getting
  permeability wrong by the reciprocal factor. The default is air, which is fine
  for an N₂-swept pore space but overstates the viscosity of wood pyrolyzates by
  roughly 1.7× at 300 K falling to 1.3× at 1000 K. Supply the blend correlation
  for the gas your material actually produces:

  ```julia
  # Cantera mixture-averaged fit, ascending coefficients, valid 280–1200 K
  Material(name = :WhitePine, components = (...), reactions = (...),
           gas_viscosity = PolynomialProperty(mu_coeffs))
  ```

  It is **one curve per material**, so it averages over the pore gas shifting
  from background air to volatiles as pyrolysis proceeds; it cannot resolve that
  transition. The constructor rejects a curve that is non-positive or non-finite
  at any of 200, 300, 500, 800, 1200 and 1800 K, and the solver floors μ smoothly
  at `Pyrolysis.Properties.MU_FLOOR` (1e-12 Pa·s) as the backstop for trial
  states — both because a μ that reaches zero reverses the gas velocity rather
  than merely degrading it. Like every property law it is evaluated at the
  temperature clamped to `[200, 3000]` K. See Technical Reference §5.9.

### 3.6.2 Worked example: charring wood with moisture

A wood with virgin solid, char solid, liquid moisture, a dry pyrolysis gas, and water
vapour. The solids carry permeabilities, so the material will run in lumped gas transport mode;
it uses `WEIGHTED` conductivity and `CARMAN_KOZENY` permeability, with porosity set
on the solids via `φ`. The moisture dries and condenses through a phase change on the
softwood isotherm, held by the virgin wood alone; the virgin wood's transfer coefficient
is the size measured for bound-water diffusion across the grain at about 10 % moisture
(Technical Reference §9.2.1).

```julia
using Pyrolysis

# --- Components -----------------------------------------------------------
virgin = SolidComponent(:virgin,
    ρ = 530.0, c = (1500.0, 1.0), k = 0.12,
    ε = 0.88, λ = 5e-7,  # bound-water diffusion across the grain, ~10 % moisture
    κ = 1e-15,           # tight virgin matrix (trips Darcy mode)
    φ = 0.55)            # pure-phase porosity → intrinsic density set internally

char = SolidComponent(:char,
    ρ = 150.0, c = 1000.0, k = 0.10,
    ε = 0.95, α = 5.0, λ = 2e-5,
    κ = 1e-12,           # open, porous char
    φ = 0.85)

moisture = LiquidComponent(:moisture, ρ = 1000.0, c = 4180.0, k = 0.60)

gas   = GaseousComponent(:gas, M = 0.044, c = 1800.0, k = 0.03,)
vapor = GaseousComponent(:H2O, M = 0.018, c = 2000.0, k = 0.025,)

# --- Reactions ------------------------------------------------------------
pyrolysis = Reaction(:pyrolysis, :virgin => (:char, :gas),
                     A = 1e10, E = 140e3, h = 500e3,     # endothermic
                     yields = (0.25, 0.75), T_min = 450.0)

# --- Phase change ---------------------------------------------------------
# The moisture and its vapour exchange toward sorption equilibrium on the
# softwood isotherm; the virgin wood holds the water, the char none.
drying = PhaseChange(:moisture, :moisture => :H2O;
                     activity = CAST_SPRUCE, sorbents = (:virgin,))

# --- Material -------------------------------------------------------------
wood = Material(
    name = :CharringWood,
    components = (virgin, char, moisture, gas, vapor),   # indices 1..5
    reactions  = (pyrolysis,),
    phase_changes = (drying,),
    mixing = MaterialMixing(
        k = MixingSpec(WEIGHTED, 0.5),
        λ = MixingSpec(PARALLEL),
        κ = MixingSpec(CARMAN_KOZENY; length_scale = 5e-5),
    ),
)

# --- Inspect ---------------------------------------------------------------
# All reached via the Materials submodule (none are top-level Pyrolysis exports).
Pyrolysis.Materials.n_components(wood)              # 5
Pyrolysis.Materials.n_reactions(wood)               # 1
Pyrolysis.Materials.n_phase_changes(wood)           # 1

Pyrolysis.Materials.dry_gas_flags(wood)  # (false, false, false, true, false)
# :gas (4) descends from the solids; :H2O (5) is the moisture's vapour
```

### 3.6.3 A polymer with specified pore volume

A gas-bearing polymer needs a physical pore volume even when the Darcy
permeability is zero. The PMMA cone examples declare nominal porosity and
lumped transfer separately from thermal and kinetic properties. Set
`PYROLYSIS_PMMA_POROSITY` to vary their pore-volume input. The transport
coefficient is superficial; changing porosity changes storage and the
pressure potential. Qualify this input with mesh and pressure-tolerance
refinement, rather than treating a trial divisor floor as a material property.

A positive permeability adds Darcy flow to either gas model. `κ=0` retains
a legal wall-only material; `λ=0, κ>0` is a legal Darcy-only lumped material.
A closed material can set both to zero and still has a pore EOS.

---

## 3.7 Validating a material

A material is checked in two places: its components and reactions validate
themselves when they are constructed, and the assembled material is validated as
part of the problem.

The `Reaction` constructor enforces one yield per product and `Σ yields = 1.0` at
construction time, and a symbolic component reference that names no component of
the material throws when the `Material` is built.

Property laws are checked when the **component** is built: every temperature-
dependent `ρ`, `c`, `k`, `λ`, `κ` and `ε` is sampled on the property bracket
`[200, 3000]` K at 1 K steps, and the constructor throws if a density, heat
capacity or conductivity is not positive there (a gas may have `c = 0`), if
`λ` or `κ` is negative, or if `ε` leaves `[0, 1]`. The message names the first
offending temperature — a linear fit `k = 0.3 − 4.2e-4·T` is rejected at
715 K, where it would make a cell a perfect insulator. Hold a fit constant
outside its measured range (`T -> law(clamp(T, T_lo, T_hi))`), or pass
`validate_properties = false` when the law comes from an optimizer's search
parameters and an unphysical value should reach the objective instead of
throwing.

Component and material construction validate transport inputs, including explicit
lumped matrix coefficients, named gas species and endpoint geometry. The
problem check validates mesh geometry, boundary tags and complete reservoir
states, initial-condition dimensions, the time span and initial step. Every
gas-bearing initial state must leave positive skeletal pore volume in each cell
that holds gas, including sealed materials. Setup then checks the pore margin against the actual solver
tolerances, reachable matrix support and endpoint assumptions. Proposed and
post-event states undergo the same pore-volume and pressure checks; a solve
ends where a cell leaves the transport domain (§8.3). An explicitly zero
transport channel is valid; an omitted required coefficient is an error.

`validate_problem(problem)` collects its errors into one diagnostic.

---

## 3.8 Quick reference

**Component defaults** (the values you get if you omit the keyword):

| Field | Solid | Liquid | Gas |
|---|---|---|---|
| `ε` (emissivity) | `0.9` | `0.95` | `0.0` |
| `absorptivity` (surface absorptivity) | `nothing` (Kirchhoff) | `nothing` (Kirchhoff) | n/a |
| `α` (absorption) | `0.0` | `0.0` | `0.0` |
| `λ` (superficial matrix transfer) | explicit under lumped transport | `nothing`; declaring it (or a nonzero `κ`) joins the transport matrix, along each material axis by the entries along it (§3.3.4) | not a gas input |
| `κ` (permeability) | `0.0` | `0.0` | n/a (no field) |
| one value per material axis (`PerAxis`) | `k`, `κ`, `λ` | `k`, `κ`, `λ` | none |
| `ρ_intrinsic` | `= ρ` | `= ρ` | n/a |
| density | required `ρ` | required `ρ` | ideal gas from `M` |

**Reaction defaults:** `yields = (1.0,)`, `n = 1.0`, `T_min = 0.0`, `T_max = Inf`,
`gate_width = 1.0` K, `basis = nothing`; the `yields` of several products must sum
to `1.0`. Sign: `h > 0` endothermic.

**Mixing defaults:** `k = WEIGHTED (β=0.5)`, `λ = PARALLEL (β=0.5)`,
`κ = WEIGHTED (β=0.5)`. `BRUGGEMAN` is k-only; `CARMAN_KOZENY` is κ-only and requires
`length_scale`.

**Physical constants used by the constructors:** `R_g = 8.31446261815324
J·mol⁻¹·K⁻¹`, `P_ref = 101325 Pa`, `T_ref = 298.15 K`, `σ = 5.670374419e-8
W·m⁻²·K⁻⁴`, exported by the `Materials` submodule as `R_GAS`, `P_REF`, `T_REF`,
`STEFAN_BOLTZMANN` (with the property bracket `T_PROPERTY_MIN = 200` K,
`T_PROPERTY_MAX = 3000` K): `Pyrolysis.Materials.R_GAS`, or unqualified after
`using Pyrolysis.Internal`.

**Limiter defaults:** `DepletionLimiter(threshold = 1.0, join = 1.0,
base_scale = 1e-8, enabled = true)`.

**Where to go next:** reactions in depth and TGA parameter recovery → Chapter 4;
boundary and initial conditions → Chapter 5; meshes → Chapter 6; building and
running the problem → Chapters 7–8. The physics behind everything here is in
Technical Reference §4 (materials & property functions), §5 (effective properties &
mixing), §6 (kinetics), and §10 (volume change & swelling).
