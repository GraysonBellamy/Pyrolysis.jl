# 4. Defining Reactions

Reactions tell Pyrolysis.jl how the solid (and any liquid) phases of a material
decompose into char, intermediates, and gases as the temperature rises. Each
reaction is an Arrhenius rate law with a stoichiometry, a heat of reaction, and
an optional temperature window. This chapter shows how to build reactions with
the `Reaction` constructor, how to specify products and yields, how the heat-of-
reaction sign convention works, how to model multi-step schemes (the single-
reactant restriction), how the depletion limiter affects rates near zero
concentration, and what the constructor checks. The physics and
derivations behind every formula here are in Technical Reference §6 (Reaction
Kinetics and Stoichiometry).

In this chapter the index `i` denotes a reaction and `j` denotes a component, per
the kinetics convention in the nomenclature.

---

## 4.1 The reaction rate law

Every reaction in Pyrolysis.jl evaluates the same volumetric rate (kg·m⁻³·s⁻¹).
At first order it reads the reactant's concentration, and at any other order
its conversion:

```
n = 1:  r_i = A_i · exp(−E_i / (R_g · T)) · b(ξ) · g(ξ/ξ_th) · gate(T)
n ≠ 1:  r_i = A_i · exp(−E_i / (R_g · T)) · ξ_ref · b_x(x)^{n} · g(x/x_th) · gate(T),   x = ξ/ξ_ref
```

where

- `A_i` is the Arrhenius pre-exponential factor, in s⁻¹ for every order (§4.4),
- `E_i` is the activation energy (J·mol⁻¹),
- `R_g = 8.31446261815324` J·mol⁻¹·K⁻¹ is the universal gas constant,
- `T` is the cell's trial temperature (K): the cell temperature smoothly
  clamped into the property bracket `[200, 3000]` K with 1 K transitions, which
  is the cell temperature on every physical state,
- `ξ` is the mass concentration of the reactant (kg·m⁻³) — note
  **mass concentration**, not mole fraction or mass fraction,
- `n` is the reaction order (must be ≥ 0; negative orders are rejected at
  construction),
- `ξ_ref` is the reactant's reference concentration, the condensed mass its
  lineage started with at the material point over the cell volume (§4.5), and
  `x` its conversion,
- `b` and `b_x` are the finite power bases of the depletion limiter and `g` its
  one-sided onset, exactly zero at and below zero mass (§4.10), and
- `gate(T)` is a smooth temperature window built from `T_min` / `T_max` (§4.6).

The rate is on a **mass-concentration** basis, which is what makes the species
sources directly additive into the finite-volume residual. See Technical
Reference §6.1 for the derivation.

---

## 4.2 The `Reaction` constructor

`Reaction` is exported by `using Pyrolysis`. It has one constructor:

```
Reaction(name, reactant => products; A, E, h, yields=(1.0,), n=1.0, T_min=0.0, T_max=Inf, gate_width=1.0, basis=nothing, limit=nothing)
```

`reactant` is one component. `products` is one component or a tuple of any length,
with one yield each. Components are indices on both sides of the pair or names on
both sides.

### Symbolic vs. numeric component references

You can refer to components either by the `Symbol` you gave them in their
constructor, or by their 1-based position in the material's `components` tuple.

```julia
using Pyrolysis

# Symbolic — components are referenced by name; resolved when the Material is built.
Reaction(:decomposition, :virgin => :MMA; A = 8.5e12, E = 188e3, h = 870e3)

# Numeric — :virgin is component 1, :MMA is component 2 in the components tuple.
Reaction(:decomposition, 1 => 2; A = 8.5e12, E = 188e3, h = 870e3)
```

A reaction given by component names is resolved by `Material(...)`, using the
`components` tuple. If a reaction references a name that is not in the components
tuple, `Material(...)` raises a clear error. Prefer the **symbolic** form: it is
self-documenting and immune to component reordering.

### One product

```
Reaction(name, reactant => product; A, E, h)
```

The product receives the full mass yield of 1.0; you do not pass `yields`.

```julia
# virgin PMMA fully volatilizes to MMA gas, endothermic.
Reaction(:decomposition, :virgin => :MMA; A = 8.5e12, E = 188e3, h = 870e3, n = 1.0)
```

### Several products

```
Reaction(name, reactant => (product1, product2, …); A, E, h, yields)
```

Here `yields = (y1, y2, …)` gives the mass split between the products, one yield
each, and **must sum to 1.0** (see §4.3). A reaction may have any number of
products.

```julia
# Charring: 1 kg virgin → 0.2 kg char + 0.8 kg gas, endothermic.
Reaction(:charring, :virgin => (:char, :gas); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.8))

# Three products: 1 kg virgin → 0.2 kg char + 0.5 kg tar + 0.3 kg gas.
Reaction(:charring, :virgin => (:char, :tar, :gas); A = 1e15, E = 200e3, h = 500e3,
         yields = (0.2, 0.5, 0.3))
```

### Keyword arguments and defaults

| Keyword | Meaning | Units | Default |
|---|---|---|---|
| `A` | Arrhenius pre-exponential factor (required) | s⁻¹ | — |
| `E` | Activation energy (required) | J·mol⁻¹ | — |
| `h` | Heat of reaction (required; number, `(a,b)` tuple, or property function) | J·kg⁻¹ | — |
| `yields` | Mass yield of each product, summing to one | – | `(1.0,)` |
| `n` | Reaction order w.r.t. the reactant, on its conversion when not 1 (§4.5) | – | `1.0` |
| `basis` | The reference as a fraction of the initial condensed mass, in place of the lineage rules (§4.5) | – | `nothing` (lineage rules) |
| `T_min` | Lower temperature gate | K | `0.0` |
| `T_max` | Upper temperature gate | K | `Inf` |
| `gate_width` | Width of the tanh ramp of both gates (finite, > 0) | K | `1.0` |
| `limit` | A `VapourPressureLimit` on the rate, from the partial pressure of a gas the reaction gives off (§4.15) | – | `nothing` |

`A`, `E`, and `h` are **required** keyword arguments — there are no defaults, and
omitting any of them is an error. `yields` is required for more than one product.
All arguments after the component pair are keyword arguments (note the `;`
in the signatures above), though the examples also work with `,` because Julia
accepts trailing keyword arguments either way.

The reaction you get back holds its data in the fields `rxn.reactant` (an `Int`),
`rxn.order` (a `Float64`), `rxn.products` (a `(component, yield)` tuple per
product), `rxn.A`, `rxn.E`, `rxn.heat`, `rxn.T_min`, `rxn.T_max`, `rxn.gate_width`,
`rxn.basis` and `rxn.limit` (each `nothing` when none was given).

---

## 4.3 Products, yields, and mass balance

Pyrolysis.jl uses a **single-reactant** convention (see §4.7). Per unit reaction
extent, the one reactant is consumed with mass stoichiometry `−1.0` (this is
implicit — you never type it), and the products are generated with the mass
stoichiometries you supply. Mass is conserved when the product yields sum to one:

```
Σ_products ν_{i,j} = 1.0
```

A lone product takes the default `yields = (1.0,)`, so mass balance is trivially
satisfied. With several products your `yields` tuple must sum to `1.0`:

```julia
yields = (0.2, 0.8)        # 0.2 + 0.8 = 1.0        ✓  (mass conserved)
yields = (0.2, 0.5, 0.3)   # 0.2 + 0.5 + 0.3 = 1.0  ✓  (three products)
yields = (0.2, 0.7)        # 0.2 + 0.7 = 0.9        ✗  (ArgumentError)
```

The constructor always checks the yields against the product count and the mass
balance, and **raises an `ArgumentError` at construction time** on a violation.
This catches typos before you ever solve.

The species source assembled per cell is the stoichiometric sum
`S_j = Σ_i ν_{i,j} r_i` (kg·m⁻³·s⁻¹), with the reactant carrying `−r_i` and each
product carrying `+yield · r_i`. See Technical Reference §6.5.

---

## 4.4 The Arrhenius parameters `A` and `E`

- `A` (pre-exponential factor) and `E` (activation energy, J·mol⁻¹) are stored as
  plain scalars (`Float64`). They are **temperature-independent**: a
  temperature-dependent `A(T)` is not supported directly (see §4.16).
- `A` is in s⁻¹ for every reaction order: the rate constant `A·exp(−E/R_gT)` has
  units s⁻¹ and the rate `r` comes out in kg·m⁻³·s⁻¹ because it carries one
  concentration, the reactant's at first order and its reference at any other.
  A rate constant fitted to `dx/dt = −k xⁿ` is your `A` as it stands.

```julia
Reaction(:pyrolysis, :virgin => (:char, :gas);
         A = 1.0e13,    # s⁻¹
         E = 150e3,     # J/mol
         h = 300e3,     # J/kg
         yields = (0.20, 0.80))
```

§4.9 gives a practical recipe for recovering `A` and `E` from a TGA reference
temperature and peak rate, FDS-style.

---

## 4.5 Reaction order `n`

The keyword `n` sets the reaction order. The default is first order (`n = 1.0`),
which is the usual choice for solid-state thermal decomposition. Non-integer
orders are allowed.

```julia
# Half-order decomposition
Reaction(:decomp, :virgin => :gas; A = 1e12, E = 180e3, h = 500e3, n = 0.5)
```

**An order other than one acts on the conversion.** A fit to thermogravimetric data
defines the order on `x = m/m₀`, and that is how the solver evaluates it: the rate
per cell is `k · M_ref · xⁿ`, with `M_ref` the reactant's **lineage inventory**, the
condensed mass its lineage started with at the material point. On a mesh that
moves with the solid a pure reactant's concentration stays at its bulk density
while it burns, so an order on the concentration would behave as first order; on
the conversion the law is the same on fixed and moving meshes, and `n = 0` burns a
slab linearly, `L = L₀(1 − k t)`.

**The lineage inventory.** A reactant present at the start is its own lineage. An
intermediate's inventory is what its parents can yield: for the Douglas fir chain
with 94.3 mg of wood and 5.7 mg of water in a 100 mg cell and yields 0.95, 0.80,
0.37, 0.79, 0.74, the references are 94.3, 89.585, 71.668, 26.517, 20.949 and
15.502 mg, and 5.7 mg for the water. The solver computes this from the reaction
network and the initial fields at `setup`, cell by cell, and it stays a constant of
the cell, so the state gains no row.

**The supported network class.** A reaction of order other than one is refused,
naming the reaction, when:

- its reactant is a gas, or is formed from a gas (directly or further down a
  chain), or the solve has external mass `sources`: such a lineage has no initial
  inventory, and `basis` is no remedy;
- the reactant's ancestors hold a cycle, or two competing channels of an ancestor
  reach it with different yields, so the reference would depend on the rates:
  give `basis`;
- a cell holds the reactant and also an ancestor it can be formed from: give
  `basis`;
- a positive reference is below `1e-12` of the cell's condensed mass, or `basis` is
  below `1e-6`;
- the mesh has more than one dimension;
- the solve has a `correction` (Technical Reference §6.11).

A reaction whose reactant has no initial mass anywhere in its lineage is
**inactive**: it never runs, and needs no row.

**`basis`.** The keyword gives the reference directly, as a fraction of the initial
condensed mass, on the cells the reactant's lineage can reach:

```julia
# Fitted against the total initial mass of a blend
Reaction(:second, :b => :gas; A = 3e8, E = 150e3, h = 0.0, n = 2.0, basis = 1.0)
```

`basis` must lie in `(0, 1]` and is refused at first order, where the reference
cancels. Use it for a fit normalised to something other than the lineage: an
Aria/Sierra parallel or series member (normalised to the total initial mass,
`basis = 1.0`) or a fit on wet mass of a dry-lineage reactant (`basis = 1.0`).

**Prefer first-order steps.** Where a fit allows it, more first-order steps are
the better choice over fewer steps of other orders: they need no reference, no
extra state and no refusal, and they transfer between codes without a
normalisation convention. See Technical Reference §6.4 and §6.5.5.

The rate evaluation has a fast path for orders 0 and 1 (avoiding a general
power), so first-order reactions are both the most common and the cheapest.

---

## 4.6 Temperature gates `T_min` and `T_max`

`T_min` and `T_max` define the temperature window in which the reaction is active.
They are **not hard cutoffs**: instead of step functions, Pyrolysis.jl multiplies
the rate by smooth `tanh` ramps,

```
r ← r · ½(1 + tanh((T − T_min)/w_gate)) · ½(1 + tanh((T_max − T)/w_gate))
```

with `w_gate = gate_width` (default 1 K), so the reaction turns on and off
smoothly. A narrower width approaches the hard step at the cost of a stiffer
Jacobian near the gate. The smoothness is deliberate — hard
steps create discontinuities in the Jacobian that break automatic differentiation
and Newton convergence (Technical Reference §6.2).

```julia
Reaction(:pyrolysis, :virgin => (:char, :gas);
         A = 1.0e13, E = 150e3, h = 300e3, yields = (0.20, 0.80),
         T_min = 400.0,    # ramps on near 400 K
         T_max = 1500.0)   # ramps off near 1500 K
```

Defaults are `T_min = 0.0` and `T_max = Inf`. The lower gate is applied only when
`T_min` is finite **and** strictly positive, and the upper gate only when `T_max`
is finite; with the defaults, neither gate fires and the bare Arrhenius rate is
used at all temperatures.

> **Caveat — gate leakage.** The ramp `tanh((T − T_min)/w_gate)` is sharp on the
> scale of the gate width but not instantaneous: the reaction is "weakly active"
> within roughly ±10 gate widths of each bound (±10 K at the default width). If you need a
> hard kinetic threshold, the gates are an approximation; for the AD- and
> Newton-stability reasons above, they are intentional. See Technical Reference
> §6.2.

A gate is not a moisture model. A drying step gated near the boiling point is still a
one-way reaction with no vapour pressure in it: it cannot shift its boiling point with
the pore pressure, and the vapour it drives inward never condenses. Water held in a
solid is a `PhaseChange` (§4.14).

---

## 4.7 The single-reactant restriction and multi-step schemes

![Three-step wood scheme: virgin to two intermediates to char, with gas mass-yield branches and exothermic or endothermic heat signs at each step.](../../assets/figures/13_reaction_network.svg)

**Figure 13. The three-step wood example (schematic).** This is the reaction tuple immediately below: each arrow consumes exactly one component and its two product yields sum to one. Yields are per kilogram of the current step’s reactant, so complete conversion gives 0.5624 kg of char and 0.4376 kg of gases per kilogram of virgin wood. The package convention is $h>0$ for endothermic consumption and $h<0$ for exothermic release. Intermediate components are explicit state inventories, not additional reactants to a single reaction.

Each reaction has **one reactant** by construction: the pair `reactant => products`
names exactly one component on its left. This is a modelling limit. You cannot
write a bimolecular reaction such as `char + O₂ → ...` as a single `Reaction` with
two reactants.

The way to model realistic decomposition is a **sequence of single-reactant
reactions**, each consuming one component and producing intermediates plus gases.
This is exactly how the shipped wood and pressure-treated-wood models work: a
chain `virgin → int1 → int2 → ... → char`, with a gas split released at every
step. Below is a three-step charring chain (symbolic names; numeric indices would
read identically):

```julia
using Pyrolysis

virgin = SolidComponent(:virgin, ρ = 530.0, ρ_intrinsic=1500., c = 1500.0, k = 0.12, λ=2e-5)
int1   = SolidComponent(:int1,   ρ = 400.0, ρ_intrinsic=1500., c = 1400.0, k = 0.11, λ=2e-5)
int2   = SolidComponent(:int2,   ρ = 250.0, ρ_intrinsic=1500., c = 1300.0, k = 0.12, λ=2e-5)
char   = SolidComponent(:char,   ρ = 130.0, ρ_intrinsic=1950., c = 1100.0, k = 0.10, ε = 0.95, λ=2e-5)
gas1   = GaseousComponent(:gas1, M = 0.030, c = 1500.0, k = 0.03,)
gas2   = GaseousComponent(:gas2, M = 0.040, c = 1500.0, k = 0.03,)
gas3   = GaseousComponent(:gas3, M = 0.050, c = 1500.0, k = 0.03,)

material = Material(
    name = :CharringWood,
    components = (virgin, int1, int2, char, gas1, gas2, gas3),
    reactions = (
        Reaction(:step1, :virgin => (:int1, :gas1);
                 A = 7.48e4,  E = 71.6e3,  h = -1.92e4, yields = (0.95, 0.05)),
        Reaction(:step2, :int1   => (:int2, :gas2);
                 A = 2.36e10, E = 140.9e3, h =  2.64e5, yields = (0.80, 0.20)),
        Reaction(:step3, :int2   => (:char, :gas3);
                 A = 6.40e0,  E = 56.0e3,  h = -3.3e2,  yields = (0.74, 0.26)),
    ),
)
```

Each step is mass-balanced on its own (every `yields` sums to 1.0), and the chain
as a whole conserves solid + gas mass.

> **Note.** O₂-dependent char oxidation (an exothermic surface reaction common in
> flaming-combustion models) cannot currently be expressed as a true bimolecular
> reaction. You can approximate it with a single-reactant exothermic char-→-ash
> step gated by temperature (§4.8), but the explicit oxygen dependence is a
> documented limitation (Technical Reference §6.11).

---

## 4.8 Heat of reaction `h` and its sign convention

The heat of reaction is supplied through the `h` keyword in J·kg⁻¹ (per kg of the
reactant). Pyrolysis.jl uses the **storage (enthalpy) sign convention**:

- **`h > 0` is endothermic** — the reaction absorbs heat and **cools** the
  material.
- **`h < 0` is exothermic** — the reaction releases heat and **heats** the
  material.

The volumetric heat source assembled into the energy equation is
`Q_rxn = −Σ_i h_i r_i` (W·m⁻³), so the minus sign converts the stored enthalpy
into a source: an endothermic reaction (`h > 0`) gives `Q_rxn < 0` (cooling), and
an exothermic reaction (`h < 0`) gives `Q_rxn > 0` (heating). See Technical
Reference §6.6.

> **Important — opposite to ThermaKin.** ThermaKin2Ds publishes heats of
> reaction with the *opposite* sign (there `h > 0` is exothermic; Gpyro V2 and FDS
> use the sign of this package). When you port parameters from a ThermaKin input file,
> **flip the sign of every heat of reaction.** The shipped examples annotate this
> conversion explicitly; e.g. a ThermaKin "+2.78E6 J/kg" (exothermic there)
> becomes `h = -2.78e6` here (exothermic in this convention) — and a ThermaKin
> "−2.78E6 J/kg" (endothermic there) becomes `h = 2.78e6` here (endothermic in
> this convention). In both cases the rule is the same: flip the sign.

### Constant heat (the common case)

Pass a plain number; it is wrapped as a `ConstantProperty`:

```julia
# Endothermic pyrolysis (absorbs heat).
Reaction(:decomposition, :virgin => :gas; A = 1.5e14, E = 2.03e5, h = 820e3)

# Exothermic char-forming step (releases heat) — note the negative h.
Reaction(:exo_step, :int4 => (:char, :gas);
         A = 6.4e0, E = 56e3, h = -3.26e2, yields = (0.74, 0.26))
```

### Temperature-dependent heat

Pass a two-tuple `(a, b)` for an affine `h(T) = a + b·T` (a `LinearProperty`), or
any of the property-function types from Chapter 3:

```julia
# h(T) = 870e3 + 100*T  J/kg  (h > 0 = endothermic)
Reaction(:decomp, :virgin => :gas; A = 8.5e12, E = 188e3, h = (870e3, 100.0))
```

### State-dependent heat

A heat that depends on the composition as well as the temperature is a
`StateDependentProperty`, whose closure receives the temperature `T` and the full
concentration tuple `ξ`; the kinetics evaluator passes `ξ` automatically. A pyrolysis
heat that changes with the conversion is the usual case (§3.3.2):

```julia
Reaction(:pyrolysis, :wood => (:char, :gas);
         A = 1e10, E = 150e3, h = heat_pyrolysis, yields = (0.25, 0.75))
```

The closure indexes `ξ` by component position, so its indices must match the slots in
the `components` tuple. The heat of drying is not a reaction heat: the phase change of
§4.14 takes the latent heat at the local temperature from the water's and the vapour's
heat capacities and adds the heat of sorption of its isotherm. See Technical Reference
§6.6 and Chapter 3 for the property-function types.

---

## 4.9 Recovering `A` and `E` from TGA data (FDS-style recipe)

A common practical task is fitting Arrhenius parameters to a single-step
thermogravimetric analysis (TGA) curve. The FDS approach uses two readouts from a
constant-heating-rate TGA run: the **peak-rate temperature** `T_p` (K, where the
mass-loss rate is maximal) and the **peak reaction rate** `r_p` (s⁻¹, the
maximum of the normalized mass-loss rate `−(1/m_0) dm/dt`; a curve reported per
kelvin is multiplied by the heating rate `β_h` in K·s⁻¹). For a first-order
reaction of a pure material the standard estimates are

```
E ≈ e · r_p · R_g · T_p² / β_h
A ≈ e · r_p · exp(E / (R_g · T_p))
```

where `e ≈ 2.71828` is Euler's number and `R_g = 8.314462618` J·mol⁻¹·K⁻¹
(Technical Reference §6.10.3 gives the general form with the initial mass
fraction). As a
runnable example, suppose the TGA peak is at `T_p = 640 K` with a heating rate of
10 K·min⁻¹ and a peak fractional mass-loss rate of 0.012 K⁻¹:

```julia
const R_g = 8.314462618    # J/(mol·K)

β_h = 10.0 / 60.0          # heating rate, K/s  (10 K/min)
T_p = 640.0                # peak-rate temperature, K
r_p = 0.012 * β_h          # peak reaction rate, s⁻¹  (0.012 K⁻¹ × β_h)

E = exp(1) * r_p * R_g * T_p^2 / β_h   # J/mol  (≈ 111.1 kJ/mol)
A = exp(1) * r_p * exp(E / (R_g * T_p)) # s⁻¹    (≈ 6.3e6 s⁻¹)

rxn = Reaction(:decomposition, :virgin => :gas; A = A, E = E, h = 500e3)
```

These are first-pass estimates (a first-order TGA integrated with these values
peaks at 640 K with a peak rate about 9 % above `r_p`, the error of the
approximation behind the formulas); for production fits, refine `A`, `E`, and `h`
against the measured curve using the sensitivity / inverse-analysis tooling (User
Guide Chapter 13). See Technical Reference §6.10 for the relationship to the FDS,
ThermaKin, and Gpyro V2 kinetic formulations.

For a transferred reaction, also compare the rate over the relevant
temperature and conversion range. ThermaKin2Ds reaction extent may require
normalization; Gpyro V2 reaction order can depend on cumulative available
mass; FDS rates can include oxygen and temperature factors absent here, and its
order acts on the concentration, not the conversion.
Technical Reference §6.10 gives the mappings and their limits. A matching
`A` and `E` pair alone does not establish matching kinetics.

For a published parameter set with `n ≠ 1`, use `A` unchanged from a Kinetics Neo
or a single-step Gpyro fit, and give `basis = 1.0` for a fit normalised to the
total initial mass (an Aria/Sierra parallel or series member). A Gpyro series
scheme with `n ≠ 1` on an intermediate does not transfer: its cumulative mass
accounting is a different convention.

---

## 4.10 The depletion limiter

As a reactant concentration approaches zero, a bare Arrhenius rate can still try
to react at a finite speed, which makes implicit solvers stiff — and for a
zero-order fit it would keep consuming reactant straight through zero. An
implicit solver also evaluates trial states on which a concentration is
slightly negative. Pyrolysis.jl therefore multiplies the rate, per reactant, by
a one-sided factor and evaluates the order's power on a finite base:

```
first order:      r ∝ b(ξ) · g(ξ / threshold)
any other order:  r ∝ ξ_ref · b(x)^n · g(x / conversion_threshold),   x = ξ/ξ_ref

g(x) = 0                                   for x ≤ 0
g(x) = (s − 2y) t³ + (3y − s) t²           for 0 < x < join,  t = x/join,
                                           y = tanh(join), s = join·sech²(join)
g(x) = tanh(x)                             for x ≥ join

b(ξ) = base_scale · ln(1 + e^{ξ/base_scale})
```

The onset `g` has zero value and zero slope at `x = 0` and matches `tanh` and
its slope at `x = join`, so it is C¹ everywhere. The rate and every derivative
of it are exactly zero at and below zero concentration, for every order
`n ≥ 0`, including zero order: an absent or negative trial concentration is
never consumed. The base `b(ξ)` equals `ξ` to within `base_scale · ln 2` and is
finite for every real `ξ`, so the derivative of the power stays finite at
depletion for fractional orders. Far above the threshold the factor rounds to
one and the bare Arrhenius rate is recovered: the relative deficit is
`2 e^{−2ξ/threshold}`, below 4 % at `2·threshold` and below 5e-9 at
`10·threshold`, and the factor is exactly 1 from `20·threshold`.

For a reaction of order other than one the same factor acts on the conversion, on
the dimensionless scales `conversion_threshold` and `conversion_base`: a
concentration scale would never engage on a moving mesh, where a pure reactant's
concentration stays at its bulk density. The onset is exactly one for
`x ≥ 20 conversion_threshold` at `join ≤ 20`.

The limiter is configured by the `DepletionLimiter` type (exported at the top
level, and by the `Physics` and `Materials` submodules):

```julia
DepletionLimiter(; threshold = 1.0, join = 1.0, base_scale = 1e-8, enabled = true,
                 conversion_threshold = 1e-3, conversion_base = 1e-8)
```

| Field | Meaning | Units | Default |
|---|---|---|---|
| `threshold` | Concentration scale of the roll-off, first order | kg·m⁻³ | `1.0` |
| `join` | Where the onset joins `tanh`, in units of its threshold | – | `1.0` |
| `base_scale` | Scale of the finite power base, first order | kg·m⁻³ | `1e-8` |
| `enabled` | Apply the onset factor | – | `true` |
| `conversion_threshold` | Conversion scale of the roll-off, other orders | – | `1e-3` |
| `conversion_base` | Conversion scale of the finite power base, other orders | – | `1e-8` |

`threshold`, `join`, `base_scale`, `conversion_threshold` and `conversion_base`
must be positive (an `ArgumentError` otherwise). With `enabled = false` the onset factor is one and only the finite
base remains: an order-zero reaction then runs at its full rate at any
concentration, and an absent reactant reacts at the rate of a `base_scale`
concentration; the integrator's admissibility check is then the only guard.

The limiter is a property of the **material**, not of individual reactions or
of `solve`: the default `DepletionLimiter()` is applied to every rate the
solver evaluates, and a custom one is passed with the `Material` constructor's
`depletion_limiter` keyword,

```julia
material = Material(name = …, components = …, reactions = …,
                    depletion_limiter = DepletionLimiter(threshold = 0.1))
```

The reaction kernel reads `material.depletion_limiter` for every rate
evaluation, and with an enabled limiter it skips a cell in which every reaction
lacks its reactant (that cell's rates and their derivatives are exactly zero).
**When to tune:** the default `threshold = 1.0` kg·m⁻³ is appropriate for most
condensed-phase materials, whose concentrations are hundreds to thousands of
kg·m⁻³. A lower threshold keeps the kinetics closer to the bare rate law near
depletion, which matters for genuinely dilute species (e.g. a trace intermediate at
a few kg·m⁻³); a higher one damps the stiffness of a vanishing reactant. See
Technical Reference §6.3.

You can evaluate a single rate with a custom or disabled limiter for testing,
and the onset itself with `one_sided_factor`:

```julia
using Pyrolysis
using Pyrolysis.Physics: reaction_rate, one_sided_factor   # exported by Physics only

rxn = Reaction(:decomp, 1 => 2; A = 1e10, E = 150e3, h = 5e5)
r      = reaction_rate(rxn, (0.5, 0.0), 700.0)   # the default limiter
r_bare = reaction_rate(rxn, (0.5, 0.0), 700.0; limiter = DepletionLimiter(enabled = false))
one_sided_factor(2.0, 1.0)                        # g(2) = tanh(2) ≈ 0.964
```

`reaction_rate(rxn, ξ, T; limiter)` takes a resolved (index-form) reaction, the
concentration `NTuple` of the cell and its temperature; without `limiter` it
uses `DepletionLimiter()`, not the material's. It refuses an order other than one,
which needs a reference concentration: `reaction_rate(rxn, ξ, T, ξ_ref; limiter)`,
with `ξ_ref` finite and positive.

---

## 4.11 Assembling reactions into a material

Reactions are passed to `Material(...)` as a tuple via the `reactions` keyword.
The components tuple comes first (so symbolic names can be resolved), and the
reaction tuple may mix heterogeneous reaction types (different orders, product
counts, heat-property types) without penalty:

```julia
using Pyrolysis

material = Material(
    name = :PMMA,
    components = (
        SolidComponent(:virgin, ρ = 1190, φ=.01, c = 1420, k = 0.21, ε = 0.86, λ=1e-5),
        SolidComponent(:char,   ρ = 5.0, φ=.01, c = 1000, k = 0.10, ε = 0.95, λ=1e-5),
        GaseousComponent(:MMA,  M = 0.10012, c = 1500, k = 0.02,),
    ),
    reactions = (
        Reaction(:decomposition, :virgin => (:char, :MMA);
                 A = 1.5e14, E = 2.03e5, h = 820e3, n = 1.0,
                 yields = (0.002, 0.998)),   # 0.2% char, 99.8% gas
    ),
)
```

A material can also have **no reactions** — pass `reactions = ()` (the default) for
a pure heat-conduction problem. `Material(...)` resolves a reaction given by
component names (a name that matches no component throws); integer component
indices are range-checked when `solve` validates the problem (§3.7). Chapter 3
covers the rest of the `Material` constructor (components, mixing rules,
lateral-shrinkage law).

---

## 4.12 Validating reactions

The constructor validates every reaction, whichever way its components are given,
and raises an `ArgumentError` on any of:

- a `yields` tuple whose length differs from the product count;
- a negative yield, or yields that do not sum to 1.0 within `1e-10`;
- a negative order `n`;
- a `gate_width` that is not finite and positive;
- a `basis` outside `(0, 1]`, or a `basis` at first order.

```julia
Reaction(:charring, 1 => (2, 3); A = 1e15, E = 200e3, h = 500e3, yields = (0.25, 0.70))
# ERROR: ArgumentError: Reaction :charring violates the mass balance: the yields sum to 0.95, not 1
```

Mass conservation is enforced by the single-reactant construction convention
(§4.3), not by a projection during the solve, so the check is for catching setup
mistakes. See Technical Reference §6.9.

---

## 4.13 Worked example: a single-step endothermic decomposition

Putting it together — a one-reaction PMMA-like material, evaluated at a single
cell state to show the rate, heat source, and species sources:

```julia
using Pyrolysis
# `reaction_rate` lives in the Physics submodule and is exported from it, but is
# not re-exported at the top level — bring it into scope explicitly.
using Pyrolysis.Physics: reaction_rate

# Three components: virgin solid, char residue, gas product.
virgin = SolidComponent(:virgin, ρ = 1190, φ=.01, c = 1420, k = 0.21, ε = 0.86, λ=1e-5)
char   = SolidComponent(:char,   ρ = 5.0, φ=.01, c = 1000, k = 0.10, ε = 0.95, λ=1e-5)
gas    = GaseousComponent(:MMA,  M = 0.10012, c = 1500, k = 0.02,)

rxn_spec = Reaction(:decomposition, :virgin => (:char, :MMA);
               A = 1.5e14,     # s⁻¹
               E = 2.03e5,     # J/mol
               h = 820e3,      # J/kg  (positive ⇒ endothermic ⇒ cools)
               n = 1.0,
               yields = (0.002, 0.998))

material = Material(name = :PMMA, components = (virgin, char, gas), reactions = (rxn_spec,))
rxn = material.reactions[1]                          # the resolved reaction

# Evaluate the rate at one cell state (concentrations in kg/m³, T in K).
T_cell = 700.0
ξ_cell = (1000.0, 0.0, 0.0)                         # (virgin, char, MMA)
r = reaction_rate(rxn, ξ_cell, T_cell; limiter = material.depletion_limiter)  # kg·m⁻³·s⁻¹ (≈ 106.7)

Q_rxn = -rxn.heat(T_cell, ξ_cell) * r              # W·m⁻³  (= -h·r); endothermic ⇒ < 0
S = (-r, 0.002 * r, 0.998 * r)                     # species sources (virgin, char, gas)
@assert isapprox(S[2] + S[3], r; rtol = 1e-12)     # product mass = consumed mass
```

`r` is the volumetric reaction rate, `Q_rxn = −h·r` is the volumetric heat source
(negative here because the reaction is endothermic), and the species sources `S`
conserve mass (the products' generation balances the reactant's consumption).
The solver performs this computation in every cell with the material's
limiter at the cell's trial temperature and multiplies the sources by the cell
volume, since the component masses are the states; see Technical Reference §6.8.

---

## 4.14 Wet materials: the phase change of moisture

Water held in wood is not dried by a reaction. A `PhaseChange` exchanges it with its
vapour in both directions: the water evaporates or desorbs where its vapour stands
below the equilibrium pressure, and the vapour condenses or is resorbed where it
stands above, so the vapour driven inward from a drying front returns to the wood
ahead of it and the cold side holds near the temperature at which the bound water's
equilibrium pressure meets the pore pressure. The rate relaxes the pore vapour toward
equilibrium,

```
ω_v = K (ξ_v_eq − ξ_v),    ξ_v_eq = φ M a(X, T) p_sat(T) / (R T),
```

with `X` the moisture content (the water over its sorbing solids), `a` the activity of
the isotherm, `p_sat` the saturation pressure of water and `φ` the pore fraction. The
heat per kilogram evaporated is the latent heat at the local temperature, built from
the water's and the vapour's heat capacities, plus the isotherm's heat of sorption;
condensation returns it (Technical Reference §6.7).

### 4.14.1 Declaring it

```julia
water  = LiquidComponent(:water; ρ = 1000.0, c = 4180.0, k = 0.60)
vapour = GaseousComponent(:vapour; M = 0.018015, c = 1900.0, k = 0.025)

drying = PhaseChange(:moisture, :water => :vapour;
                     activity = CAST_SPRUCE,      # the softwood isotherm
                     sorbents = (:wood,))         # the solids that hold the water

wet_wood = Material(name = :wet_wood,
                    components = (wood, char, water, vapour, gas, air),
                    reactions = (pyrolysis,),
                    phase_changes = (drying,))
```

| Keyword | Meaning | Default |
|---|---|---|
| `activity` | the isotherm: `CAST_SPRUCE` (softwoods), `CAST_BEECH` (hardwoods), `CASTIsotherm(β₁, …, β₆)` for another fit, `FreeLiquid()` for water the solid does not hold, `ActivityFunction(f)` for a measured `f(X, T)` | required |
| `sorbents` | the solids that hold the water, as names or indices, or `name => weight` pairs; the moisture content is the water over `Σ weight × ξ` | required |
| `saturation` | the saturation pressure [Pa] as a function of `T` | `WATER_SATURATION` (IAPWS-95) |
| `latent_heat` | the latent heat at 298.15 K [J/kg] | `2.4417e6`, water's |
| `exchange_rate` | `K` [1/s], the inverse relaxation time of the pore vapour | `1e3` |

The sorbents have no default: a wood and its intermediates hold water, a char holds
little or none, so name them. Building the `Material` refuses a liquid that is not a
`LiquidComponent`, a vapour that is not a `GaseousComponent` with a molar mass, a
sorbent that is not a solid or is named twice, and two phase changes of one liquid.
The vapour of a phase change is not dry pyrolysis gas: if the pyrolysis reactions
produce water vapour too, give it a species of its own (Technical Reference §4.6.4).

### 4.14.2 The three inputs of a wet deck

1. **The isotherm.** `CAST_SPRUCE` for softwoods and `CAST_BEECH` for hardwoods, the
   fits of Dietenberger, Glass and Boardman (2024). Above the moisture content at
   which the isotherm reaches saturation (29 % at 25 °C, 19 % at 100 °C for spruce)
   the water is free and its vapour saturated.
2. **The ambient humidity.** An open face exchanges vapour with its reservoir both
   ways, so the reservoir names the vapour: at a relative humidity `RH` its mole
   fraction is `RH * WATER_SATURATION(T∞) / P` (§5.3.2). A reservoir in equilibrium
   with the initial moisture keeps a conditioned sample at rest until the heater acts.
3. **The transfer coefficient of the wood.** The water moves as bound water in the cell
   walls, and the lumped transfer coefficient `λ` of the virgin wood stands for that flux
   along the column. Across the grain its measured size rises about thirtyfold from 5 to
   18 % moisture: about `5e-7` m²/s suits 10–12 %, and 15–20 % wants two to four times
   that. Along the grain it is 2–100 times larger, about ten times near 20 % moisture
   (Technical Reference §9.2.1). It sets the drying rate; the permeability matters
   less.

### 4.14.3 The equilibrium start

The pore gas starts in equilibrium with the water, the background gas making up the
pressure:

```julia
ξc    = (ξ_wood, 0.0, ξ_water, 0.0, 0.0, 0.0)   # the condensed composition
p_v   = equilibrium_vapour_pressure(wet_wood, ξc, T₀)
ξ_v   = equilibrium_vapour_concentration(wet_wood, ξc, T₀)
ξ_air = background_gas_concentration(wet_wood, :air, ξc, T₀; P = 101325.0 - p_v)
x_v∞  = p_v / 101325.0                           # an ambient in equilibrium with it
```

The helpers read the condensed entries of `ξc` only; `phase_change = :name` picks one
when the material has several. A start off equilibrium is admissible and relaxes in
about `1/K`; `setup` warns when it is more than 1 % off, naming the cell farthest from
it (Chapter 15).

### 4.14.4 The exchange rate and the cost

Local equilibrium is the model, so `K` has only to be large enough that the results
stop depending on it. On `examples/07`, `K` from `1e2` to `1e4` 1/s moves the back face
by at most 0.36 K and leaves the peak mass-loss rate unchanged to five digits; it sets
how far the vapour runs above equilibrium (59, 11 and 1.5 % at its worst) and the cost
(0.85 and 1.28 times the steps of the default). Keep the default unless a convergence
check on your own deck says otherwise; a diffusion time short against the water's own
response time, as in a thin sorption sample, is where it matters (Technical Reference
§6.7.5).

A wet deck costs more than a dry one. In `examples/07` the phase change takes about
twice the steps of the same deck dried by a one-way `Reaction`, each step about 15 %
dearer. Its ledger closures at the default tolerance are the integration error of the
trace vapour multiplied by `K`, `1e-6` to `4e-4` on the validation decks; a closure
meant to say something about a wet deck needs `reltol = 1e-8` or tighter (§9.8). A deck
whose pores start with one gas alone, at the boiling point or in steam, is fragile in
the enthalpy form, since the absent gas is held only to the cell's mass tolerance:
tighten the solve. The solution reports the gross evaporation and condensation
(`extras.evaporation_rate`, `extras.condensation_rate`, §9.3).

### 4.14.5 A one-way drying reaction

A `Reaction` out of a liquid remains available to transcribe another code's deck
(`examples/08_pressure_treated_wood_cone.jl` carries ThermaKin's water step). It has no
vapour pressure in it: it dries whatever the vapour around it, never condenses, and is
admissible only while its rate at the ambient temperature is negligible over the test
(Technical Reference §6.11).

---

## 4.15 A reaction held back by its gas: the vapour-pressure limit

A hydrate that gives off water vapour, or a carbonate that gives off carbon dioxide,
slows as that gas builds up in its pores and stops at the reaction's equilibrium
pressure. A `VapourPressureLimit`, passed as a reaction's `limit`, multiplies the
rate by a factor of the gas's partial pressure in the cell's pores:

```
r = r_T · (p_ref / max(p, p_floor))^m · f(1 − (p / p_eq(T))^n)

p = ξ_g R T / (φ M),    p_eq(T) = exp(a − b/T),    p_ref = 101325 Pa
```

with `r_T` the rate without the limit (Arrhenius, order, depletion limiter and
gates), `ξ_g` the gas's bulk concentration, `φ` the pore fraction (the one the gas
transport uses, so liquid in the pores reduces it), `M` the gas's molar mass, `m` the
pressure order, `n` the equilibrium order and `f` a smooth clamp to `[0, 1]` with
corners of width `w`. The clamp is 1 with no gas, about `w·log 2` at `p_eq` (0.014 at
the default width), and falls as `exp((1 − (p/p_eq)^n)/w)` above it.

### 4.15.1 Declaring it

```julia
# Dihydrate of calcium sulfate giving off steam; p_eq is 1 atm at 99 °C
dehydration = Reaction(:dihydrate, :gypsum => (:hemihydrate, :steam);
                       A = 6.17e9, E = 90.8e3, h = 5.73e5, yields = (0.85, 0.15),
                       limit = VapourPressureLimit(:steam; a = 29.6212, b = 6738.4))
```

| Argument | Meaning | Default |
|---|---|---|
| `gas` (first, positional) | the gas, by name or index: a `GaseousComponent` with a molar mass that the reaction produces | required |
| `a` | `log p_eq` at infinite temperature [log Pa] | required |
| `b` | the slope of `log p_eq` against `1/T` [K], `≥ 0` | required |
| `width` | the clamp's corner width `w`, in `(0, 0.1]` | `0.02` |
| `pressure_order` | `m`, `≥ 0` | `0` |
| `equilibrium_order` | `n`, `> 0` | `1` |
| `p_floor` | the pressure [Pa] below which the pressure factor is held | required when `m > 0` |

An equilibrium line given as its temperature `T_eq` at 1 atm and its slope `b` has
`a = log(101325) + b / T_eq`. Building the `Material` resolves the gas and copies in
its molar mass; it refuses a limit on a component that is not a gas, on a gas the
reaction does not produce, or by a name two components share.

### 4.15.2 The plain limit and the accommodation function

With the defaults `m = 0` and `n = 1` the factor is `f(1 − p/p_eq)`, never above 1:
the reaction runs at its own rate in a dry pore and stops at `p_eq`. Other orders give
the accommodation function of Koga and co-workers, `(P°/p)^m [1 − (p/P_eq)^n]`
(Iwasaki, Zushi and Koga 2022, eqns 9 and 17), whose orders for the dehydration of
calcium sulfate hydrates were fitted to water vapour pressures of 0.18–11.13 kPa, each
step over a narrower range. With them:

- For `m > 0` the factor exceeds 1 at low pressure, up to `(101325/p_floor)^m` at
  `p = 0`. `A` is then the rate constant at 1 atm of the gas, not the rate without it,
  so a deck fitted with the orders must keep them.
- `(p_ref/p)^m` grows without bound as `p → 0`, so below `p_floor` it is held at its
  value there, and the factor's slope in `p` jumps at the floor. Take `p_floor` as the
  lowest pressure of the data the orders came from. It is part of the fitted model: a
  fit and the simulation that uses its parameters need the same floor.
- For `n ≠ 1` the corner width is a fraction of `(p/p_eq)^n`, about `w·p_eq/n` in
  pressure.

### 4.15.3 Where it acts, and what it leaves out

The factor is read where the reaction kernel evaluates the rates, from the cell's trial
temperature, pore fraction and gas concentration, so the Jacobian couples a limited step
to its gas and, through the pore fraction, to every condensed mass of its cell. Steam
beside liquid water sits near the water's saturation pressure: a dehydration whose
`p_eq` is below that waits for the water to go, and above the temperature where the
two curves cross it runs beside the liquid.

The limit leaves out the reverse reaction (above `p_eq` the step stops but does not
take the gas back up: no rehydration on cooling, no recarbonation), any equilibrium
curve but `exp(a − b/T)`, and a second gas: a limit reads one gas, so a decomposition
whose equilibrium involves two gases at once is outside it. Technical Reference §6.1.3
gives the factor's numerics.

---

## 4.16 Summary and limitations

- A `Reaction` is `A·exp(−E/R_gT)·ξ` at first order and
  `A·exp(−E/R_gT)·ξ_ref·xⁿ` on the conversion otherwise, `A` in s⁻¹ for every order,
  times the limiter's onset, with smooth `T_min`/`T_max` gates of width
  `gate_width` and a heat of reaction `h`.
- Reference components by **symbol** (recommended) or integer index; a reaction
  has any number of products, and its `yields`, one per product, must sum to
  **1.0**, enforced at construction.
- **Sign convention: `h > 0` is endothermic, `h < 0` is exothermic** — opposite
  to ThermaKin; flip the sign when porting ThermaKin parameters.
- Only **single-reactant** reactions are supported; build multi-step schemes as
  chains of single-reactant reactions. Multi-reactant (e.g. O₂-dependent)
  kinetics, temperature-dependent `A`, and pressure-dependent rate constants are
  not supported (Technical Reference §6.11).
- A rate can depend on the partial pressure of a gas the reaction gives off,
  through a **`VapourPressureLimit`** (§4.15): plain, it stops the step at its
  equilibrium pressure; with orders, it is Koga's accommodation function, and a
  pressure order needs a `p_floor`. It has no reverse reaction and reads one gas.
- The **depletion limiter** (default `threshold = 1.0` kg·m⁻³, and
  `conversion_threshold = 1e-3` for orders other than one) is applied
  automatically: each reactant's rate factor is exactly zero at and below zero
  mass and joins `tanh` above it. It is rarely tuned; lower it only for genuinely
  dilute species and raise it only to relieve stiffness near full conversion.
- An order other than one reads one conversion per cell, so each cell must keep its
  material. Besides gas reactants, gas-fed lineages, external mass sources and
  multi-dimensional meshes (§4.5), such a solve refuses any correction. Deactivation
  works on a line: below order one a cell empties in finite time, so turn it on for
  a column that burns through. Its threshold reads the reactive inventory, as at
  every order, and defaults to a tenth of the limiter's `conversion_threshold`; a
  cell that would keep 1 % or more of its volume, as a char layer does, is not
  tested and stays (§7.3.3, §10.4, Technical Reference §6.11). Without deactivation a cell that empties stalls the solve there.
- **Moisture is a `PhaseChange`** (§4.14), with these limits: below fibre saturation it
  is tested on the temperatures of drying wood, the cold-side plateau and the water lost
  along the grain, while across the grain the water lost falls short and in both
  directions the model builds a moisture bank no measurement shows; the transfer
  coefficient is a constant (Technical Reference §18.6.3); above fibre saturation free water has no capillary
  flow, and as one inventory with the bound water it swells a moving mesh where it
  condenses; one isotherm serves sorption and desorption, with no hysteresis.

For the mathematics behind the rate law, the smooth gates, the depletion limiter,
the stoichiometric sources, and the heat-source assembly, see Technical Reference
§6 (Reaction Kinetics and Stoichiometry). For defining the components a reaction
acts on, see Chapter 3 (Defining Materials, Components, and Properties).
