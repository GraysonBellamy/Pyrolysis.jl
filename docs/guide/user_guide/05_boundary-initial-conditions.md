# 5. Boundary and Initial Conditions

Boundary conditions (BCs) tell the solver how heat and gas enter and leave the
domain through each boundary tag of its mesh, the two ends of a line or the sides
of a mesh of two or three dimensions; initial conditions set the temperature and
composition at `t = 0`.
This chapter shows how to build a `BoundaryConditionSet`, the complete catalogue
of thermal, mass, and pressure BCs with every field and default,
how the surface energy balance is solved, and how to specify initial
temperature and concentration profiles. The physics and derivations behind each
BC live in the Technical Reference §12 (and the radiation models in §8); this
chapter is about *how to specify them correctly*.

> **Coordinate and sign reminders** (see Technical Reference §2). The axial
> coordinate is `z`. `z = 0` is the **bottom / substrate** (tag `:bottom` by
> default); `z = L` is the **top / exposed surface** (tag `:top` by default). Heat normally enters from the top. For *all* BCs in this package the
> sign convention is: **positive flux = into the domain** (heating, or mass
> entering). A gas escaping out of the top therefore has a *negative* boundary
> mass flux in the BC's own convention.

---

## 5.1 The `BoundaryConditionSet`

All boundary conditions are bundled in a single tag-keyed container,
`BoundaryConditionSet`. It holds two kinds of BC — **thermal** and **mass** —
each as a `NamedTuple` keyed by the mesh's boundary tags (`:top` and `:bottom`
on a line built with the default tags), and the **symmetry** tags, the
boundary tags of planes the solution is even across, which take no condition
(§5.1.1):

```julia
using Pyrolysis

bc_set = BoundaryConditionSet(
    thermal = (top    = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),
               bottom = AdiabaticBC()),
    mass    = (top    = AmbientGasBC(GasReservoir(P=0., T=300.)),
               bottom = ImpermeableBC()),
)
```

The set holds exactly the tags it names. A boundary tag of the mesh that it
does not name is **adiabatic** (`AdiabaticBC()`) and **impermeable**
(`ImpermeableBC()`), so the set above is the same as

```julia
bc_set = BoundaryConditionSet(
    thermal = (top = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300.0),),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)),),
)
```

(note the trailing comma: a one-element `NamedTuple` needs it), and
`BoundaryConditionSet()` leaves every face of the mesh insulated and
gas-tight.

Key facts about the constructor:

- **Read a condition by tag with `thermal_condition` and `mass_condition`.**
  A named condition is a field of its kind (`bc_set.thermal.top`), but a
  field read fails on a tag the set does not name. `thermal_condition(bc_set,
  tag)` and `mass_condition(bc_set, tag)` return the condition of any tag,
  named or not: `thermal_condition(bc_set, :bottom)` is `AdiabaticBC()` for
  the second set above.
- **Type checking is enforced at construction.** Passing a mass BC into a
  thermal slot (or vice-versa) throws an `ArgumentError` immediately.
- **It is type-stable.** Each tag's condition is a concrete type, so the
  residual specializes on it statically.
- **The tags are the mesh's.** A line has the tags its constructor gives its
  two end faces, `:bottom` and `:top` unless you name others (§6.2), and a
  mesh of two or three dimensions those of its generator (§6.8); no tag is
  required. `validate_problem` and `setup` refuse a set that names a tag
  the mesh does not have, under `thermal`, `mass` or `symmetry`, with an
  `ArgumentError` naming it and the mesh's tags. The `:axis` of a meridian
  section takes no condition, and a symmetry tag takes none either (§5.1.1).

The set is then handed to `PyrolysisProblem` via the `bc_set` keyword:

```julia
problem = PyrolysisProblem(
    mesh = mesh,
    material = material,
    bc_set = bc_set,
    T_initial = z -> 300.0,
    ξ_initial = [z -> 1190.0, z -> 0.0],
    tspan = (0.0, 100.0),
)
```

> **Note on mesh motion and radiation.** The `BoundaryConditionSet` has the
> `thermal` and `mass` conditions and the `symmetry` tags, and nothing else.
> Mesh motion needs no BC at all — it follows from the physics (§5.7), a
> symmetry tag of a moving mesh holding its nodes' normal velocity at zero
> (§5.1.1) — and there is no radiation BC type: external incident
> radiation (cone heater, panel) is specified as a **thermal** BC
> (`RadiativeFluxBC`, §5.2.6), and the radiation model chooses where it is
> absorbed (§5.6).

### 5.1.1 Symmetry planes and the axis

A plane the solution is even across, the mid-plane of a half domain for one, is declared
by its boundary tag in the set's `symmetry` keyword, a tag or a tuple of tags:

```julia
bc_set = BoundaryConditionSet(
    thermal  = (top = HeatFluxBC(30e3), right = ConvectiveBC(h = 10.0, T_inf = 300.0)),
    symmetry = (:left,),
)
```

A symmetry tag is adiabatic and impermeable and takes no condition of either kind: a set
that also names it under `thermal` or `mass` is refused (`the symmetry tag :left takes no
condition: a symmetry plane is adiabatic and impermeable`), and the tag must be one of
the mesh's, as every tag of the set. It differs from a face the set leaves adiabatic in
the conduction gradient. On a mesh of two or three dimensions whose faces are not all
aligned with the transport (§6.8.4) the conduction fits each cell a least-squares
temperature gradient to its neighbours' centres, which the face fluxes read (Technical
Reference §13.6.4); across a symmetry face the fit also takes the datum of the cell's
mirror image, which lies twice the centre-to-face distance away along the normal at the
cell's own temperature, so a half domain's cells have the full domain's rows. An
`AdiabaticBC` face adds nothing to the fit. The datum holds the gradient along
the normal at zero, which states that no heat crosses the face where the conductivity
turns a gradient along the normal into a flux along it: everywhere for an isotropic
material, and for a material conducting along its axes under an orientation (§6.8.5)
where the face's normal is a principal direction of its conductivity tensor `K` at the
face. `setup` checks this at every face of a symmetry tag or of the axis, on the aligned
mesh as on any other, with the frame at the face's centre. The normal must be a principal
direction of each group of the material's axes that share one conductivity law, to an
absolute `1e-8`, so that it is one whatever the conductivities along the axes (`the
face … of :left takes the mirror
datum, but its normal is not a principal direction of the material's frame there`); and
at the start, with the conductivities of the face's cell at the initial temperature and
composition, the part of `K n` along the face must be within `1e-8` of `|K n|` (`the
face … of :left takes the mirror datum, but at the start the material's conductivities
turn the flux through it off its normal: the tangential part is … of the flux, above
1.0e-8`). The mirror datum is then exact to `1e-8` of the flux at the start, and at a
later state of a fixed mesh to `1e-8` times that state's ratio of the largest to the smallest
conductivity along the axes; on a moving mesh, whose frames follow the solid, only the
start is tested. Where gas moves, the normal must also be a principal
direction of each group of axes that share a permeability and a gas transfer coefficient
law, to the same `1e-8`, whatever the conductivity (`the face … of :left takes the
mirror datum, but its normal is not a principal direction of the material's frame there
for the gas transport coefficients`). A frame with an axis along the plane's normal
passes, as does any orientation of a material with one conductivity law and, where gas
moves, one permeability and one gas transfer coefficient law along every axis. On a
fixed mesh aligned with the transport no cell fits a gradient: a symmetry face conducts
nothing, as an adiabatic one does, and the temperature reported at it is its cell's.

On a moving mesh of two or three dimensions the velocity component of the tag's nodes along
its normal is held at zero under either closure (§8.7) and under a prescribed mesh velocity,
so the plane stays in place. Every face of the tag must then share one normal (`the symmetry
tag :… is not a plane: a symmetry face of a moving mesh must be`), at any angle to the
coordinate axes. Under the column closure the plane contains the columns of its nodes, or is
normal to them and holds their end at rest; one that crosses them obliquely is refused
(§15.2.3). Under a prescribed mesh velocity the normal must be a coordinate axis (`the
symmetry tag :… is not normal to a coordinate axis: under a prescribed mesh velocity a
symmetry face must be`), and so it must under a lateral shrinkage law (§7.6.2). On a line a
symmetry tag is an adiabatic, impermeable tag, as one the set does not name.

The axis of a meridian section (§6.8) is a symmetry line the mesh carries itself. Its
faces, which the mesh constructor tags `:axis`, have zero area: the axis carries no flux
and takes no condition and no declaration. `setup` refuses a set that names it under
`thermal` or `mass` (`the axis :axis takes no boundary condition: its faces have no
area`) or under `symmetry` (`the axis :axis is a symmetry line of the mesh: it is not
declared one`). The cells on the axis take the mirror datum in their gradient fits, as a
symmetry face's cells do, which there states `∂T/∂r = 0` at `r = 0`; under an
orientation the axis faces are checked as a symmetry face is, the radial direction being
their normal, with the same messages naming `:axis`; and on a moving mesh the radial
velocity component of every node on the axis is held at zero, so those nodes stay at
`r = 0`. The solution still reports the axis as a tag (§9.2): `boundary_area[:axis]` is zero,
`boundary_T[:axis]` is the plain mean of the temperatures of the cells on the axis, each
at its centre (half a cell from the axis, not at `r = 0`), and
`boundary_position[:axis]` reads `-0.0`. `surface = :axis` is refused, the surface
series dividing by the surface's area; `back = :axis` is accepted.

---

## 5.2 Thermal boundary conditions

Thermal BCs are subtypes of `AbstractThermalBC`. They are the heat-side input to
the **surface energy balance** that the solver closes by a Newton iteration for
the surface temperature `T_s` (§5.4). Every flux is reported with the **positive
= into domain** convention.

| BC type | Physical flux `q_BC` | Key parameters (defaults) |
|---|---|---|
| `AdiabaticBC` | `0` | — |
| `HeatFluxBC` | `q(t)` (prescribed) | `flux` |
| `ConvectiveBC` | `h·(T_∞ − T_s)` | `h`, `T_inf` |
| `RadiativeBC` | `ε_eff·σ·(F·T_∞⁴ − T_s⁴)` under `SURFACE_ABSORPTION`; zero at the face under `RADIATIVE_TRANSFER` | `ε` (`nothing`), `T_inf`, `F` (`1.0`) |
| `RadiativeFluxBC` | `a·q_inc` (model-dependent) | `flux`, `absorptivity` (`nothing` ⇒ `a_eff`) |
| `DirichletThermalBC` | enforces `T_s = T` | `T` |
| `CombinedThermalBC` | `Σ_i q_BC,i` | built via `+` |

All exported by `using Pyrolysis`.

### 5.2.1 `AdiabaticBC` — perfect insulation

```julia
bc = AdiabaticBC()
```

Zero heat flux. This is the default for every tag the set does not name (both
faces of a line) and the usual choice for the substrate (back face) in a
cone-calorimeter idealization where the sample is mounted on insulation. On a
mesh of two or three dimensions whose cells fit temperature gradients (§6.8.4)
an adiabatic face adds nothing to its cell's gradient fit; a symmetry tag,
adiabatic as well, adds its cells' mirror datum (§5.1.1). The temperature
reported at an adiabatic face is the one through which its cell conducts
nothing, its cell's own where the face carries no cross part.

### 5.2.2 `HeatFluxBC` — prescribed flux

```julia
bc = HeatFluxBC(50e3)                            # constant 50 kW/m² into the surface
bc = HeatFluxBC(t -> 50e3 * (1 - exp(-t / 10)))  # ramp-up over ~10 s
```

The single field, `flux`, is the heat flux `q_BC` in W/m², **positive into the
domain**. It may be a constant (`Real`) or a function of time `t`. Use this for
direct-contact heating or for an opaque surface where you want to inject a flux
directly (rather than via the radiation models, see `RadiativeFluxBC`).
`dq_BC/dT_s = 0`, so it does not couple to the surface temperature: alone on a
face it is applied in closed form, without the surface Newton of §5.4 (the
recorded face temperature is `T_cell + q·d/k`).

### 5.2.3 `ConvectiveBC` — Newton cooling

```julia
bc = ConvectiveBC(h = 10.0, T_inf = 300.0)
bc = ConvectiveBC(h = 10.0, T_inf = t -> 300 + 0.1 * t)   # warming ambient
```

Newton's cooling law `q_BC = h·(T_∞ − T_s)`. Fields:

- `h` — convective heat-transfer coefficient `h_conv` in W·m⁻²·K⁻¹. Constant or
  `h(t)`. Validated to be non-negative.
- `T_inf` — ambient temperature `T_∞` in K. Constant or `T_∞(t)`. Validated to
  be positive.

The flux is positive (heating) when `T_∞ > T_s` and negative (cooling) when the
surface is hotter than the surroundings — the usual re-radiation/convection loss
direction during pyrolysis. Its temperature derivative `dq_BC/dT_s = −h` makes
the Newton solve converge quickly.

**Blowing.** Strong outgassing thickens the boundary layer and suppresses
convective exchange, and a gas denser than the free stream can pool on the
face. How a `ConvectiveBC` responds is its `blowing` model, `NoBlowing()` by
default (the coefficient stays `h` whatever leaves the face). The surface
balance hands the model the outward mass flux of every gas component at the
face at each iterate. A sealed face has zero species fluxes and is unaffected. Four models ship:

```julia
ConvectiveBC(h = 15.0, T_inf = 300.0, blowing = CouetteFilm())        # h·B/(e^B − 1), B = ṁ″·c_p,g/h
ConvectiveBC(h = 11.2, T_inf = 360.0, blowing = CouetteFilm(0.31))    # film law with a fitted constant
ConvectiveBC(h = 11.2, T_inf = 360.0, blowing = PropertyRatioFilm(NITROGEN))
ConvectiveBC(h = 11.2, T_inf = 360.0, blowing = PoolingFilm(NITROGEN; volatiles = pyrolysate))
ConvectiveBC(h = 11.2, T_inf = 360.0,
             blowing = FunctionBlowing((face, h, T_inf) -> exp(-1500.0 * sum(face.ṁ) / h)))
```

- `CouetteFilm(λ = 0.5)`: the classical film law `h → h·R_b` with the
  blowing ratio `R_b = B_λ/(e^{B_λ} − 1)` and the film parameter
  `B_λ = 2λ·Σ_j J_j c_p,j(T_s)/h`, using signed outward species fluxes.
  This handles suction and counterflow; zero net mass flow need not give a zero
  heat-capacity flux.
  `λ = 0.5` is the Couette film (`B_λ = B`). At a wood-like peak
  `ṁ″ ≈ 10 g·m⁻²·s⁻¹` against `h ≈ 10` this is a 35–50 % reduction of `h`;
  at PMMA-like peaks (`B ≈ 4`) convective cooling is essentially
  extinguished. A smaller `λ` fitted to a resolved flow holds for that gas
  only.
- `PropertyRatioFilm(free_stream; n_Γ = 0.6)`: the film law for any light
  gas, `R_b = B_Γ/(e^{B_Γ} − 1)` with the film parameter
  `B_Γ = (ṁ″·c_p,∞/h)·(Γ_∞/Γ_g)^n_Γ`, `Γ = k/c_p` of the free stream
  and of the leaving mixture (heat capacity by mass fraction, conductivity by
  Wilke's rule). No constant is refitted for a new gas.
- `PoolingFilm(free_stream; n_Γ, n_D, g, ψ0, Λc, Λw)`: the same `B_Γ` with a
  pooling factor `ψ`, `R_b = B_Γ/(e^{B_Γ/ψ} − 1)`, that falls from about 1 to
  the floor `ψ_0` (keyword `ψ0`) when the gas at the face is denser than the
  free stream, switching over a logistic in the face buoyancy `Λ` centred at
  `Λ_c` with width `Λ_w` (keywords `Λc`, `Λw`). With nitrogen alone on the face
  (`Λ = 1`) the default constants give `ψ = 0.999`. The face composition comes
  from a molar film of conductance `ψ·g·s^n_D`, where `g` [kg/(m² s)] is the
  face's gas exchange without outflow and `s` the volatile's diffusivity over
  the free stream's thermal diffusivity. On a face whose mass condition solves a
  film (an `AmbientGasBC` or `ConvectivePressureBC` with the default film),
  that film becomes the model's and heat and gas share `ψ` (§5.3.3); otherwise
  each leaving species crosses the film on its own and the free-stream species
  must not cross the face. `g`, `n_D` and the three switch constants belong to
  the apparatus flow, as `h` does: the defaults (`g = 10.9e-3`, `n_D = 0.6`,
  `ψ0 = 0.577`, `Λc = 0.383`, `Λw = 0.102`) are the CAPA chamber's, measured
  and fitted in its CFD; the gas enters through its properties. Describe the
  volatiles either as one lumped `GasSpecies` (`volatiles = ...`), whose molar
  mass and diffusivity then stand for every gas component other than the free
  stream, or through the material's gas components, with Fuller diffusion
  volumes `diffusion_volume = (name = V, ...)`.
- `FunctionBlowing(f)`: your own blowing ratio `R_b = f(face, h, T_inf)` from the
  `BlowingFace` (outward species fluxes `face.ṁ`, surface temperature
  `face.T_s`, `face.material`). `f` must return 1 at zero species fluxes, be smooth and
  accept dual numbers (branch only on `ForwardDiff.value`).

Without a solved mass film the empirical property-ratio and pooling closures
support outward products or pure free-stream suction and reject mixed
counterflow; use the signed Couette closure for counterflow there. On a face
with a solved film they accept nitrogen diffusing in against the outflow,
provided the reservoir holds their free-stream gas alone.

The free stream is a `GasSpecies` (molar mass, `c_p(T)`, `k(T)`, Fuller
diffusion volume, optional viscosity); `NITROGEN`, `AIR`, `OXYGEN`, `ARGON`,
`CARBON_DIOXIDE` and `WATER_VAPOUR` ship, and
`nasa7_heat_capacity` builds a heat capacity from NASA-7 coefficients. Each
convective member of a combined BC applies its own model. The solution
records the applied ratio `R_b` and, for the pooling model, `ψ`, the face fraction
and the face buoyancy in `extras.surface_blowing_ratio`,
`surface_pooling_factor`, `surface_face_fraction` and
`surface_face_buoyancy`.

**Validity.** The bare coefficient is the inert-surface value; on an outgassing
face it overstates the convective exchange by 10–35 % of the net surface flux
(10–30 K in `T_s`) at cone and gasification mass fluxes, and a coefficient
fitted before ignition is wrong during burning, when the face outgasses. The
Couette film is validated for light gases over flat plates up to `B ≈ 1`; no
film law is validated for heavy volatiles pooling over a horizontal face,
which is what the pooling model approximates with constants fitted to a
chamber CFD. The shipped examples were calibrated with the bare coefficient
and without flame feedback; see Technical Reference §12.3.3 and §1.8.1 before
recalibrating.

### 5.2.4 `RadiativeBC` — surface re-radiation

```julia
bc = RadiativeBC(T_inf = 300.0)                  # uses material's effective emissivity
bc = RadiativeBC(ε = 0.9, T_inf = 300.0)         # fixed emissivity
bc = RadiativeBC(T_inf = 300.0, F = 0.4)         # surroundings over 40 % of the hemisphere; the rest is a RadiativeFluxBC source
bc = RadiativeBC(ε = T -> 0.85 + 0.1*(T-300)/700, T_inf = 300.0)  # T-dependent ε
```

Gray-body radiative exchange with the surroundings,
`q_BC = ε_eff·σ·(F·T_∞⁴ − T_s⁴)`, where `σ = 5.670374419×10⁻⁸` W·m⁻²·K⁻⁴.
Fields:

- `ε` — surface emissivity. Default `nothing`, which means **use the effective
  emissivity** `ε_eff = Σ_j v_j ε_j(T)` (volume-weighted, each component
  emissivity evaluated at the boundary-cell temperature) computed from the live
  composition. This is the recommended setting: it automatically tracks the
  change from virgin polymer to char as the material decomposes, and any
  temperature dependence you gave the component `ε`. You can also pass a
  constant in `[0, 1]` or a function `ε(T)`.
- `T_inf` — surroundings temperature `T_∞` in K (constant or `T_∞(t)`).
- `F` — view factor from the surface to the surroundings at `T_∞`, in
  `[0, 1]`, default `1.0`. It scales the irradiation received from them only;
  the surface always emits `ε·σ·T_s⁴` into its whole hemisphere. Use `F < 1`
  when the rest of the hemisphere is a source you supply separately through a
  `RadiativeFluxBC`; a cone flux set with a water-cooled gauge already carries
  the heater's geometry, so a cone calorimeter uses `F = 1`.

Its temperature derivative is `dq_BC/dT_s = −4·ε_eff·σ·T_s³`. When `ε` is a
function of temperature, the derivative also carries the `dε/dT` term: the
surface Newton and its implicit derivative differentiate the complete flux (see
Technical Reference §12.2.3).

That is the condition under `SURFACE_ABSORPTION`. Under `RADIATIVE_TRANSFER` a
`RadiativeBC` contributes nothing to the surface balance: the surroundings'
`F·σ·T_∞⁴` joins the diffuse radiation arriving at its face, which crosses into
the solid at the exposed cell's `ε_eff`, and the solid's own emission leaves through
the same face from the radiation rows. Its `ε` must then be `nothing`; `setup`
refuses one given explicitly, since the face transmits the cell's emissivity in
both directions (§5.6). On the back of the column, the end of the line the
radiation does not enter (§5.6), it makes the back an open gray face.

### 5.2.5 `DirichletThermalBC` — prescribed temperature

```julia
bc = DirichletThermalBC(500.0)            # hold this face at 500 K
bc = DirichletThermalBC(t -> 300 + 5*t)   # ramped wall temperature
```

Forces the surface to a prescribed temperature `T_s = T`. Alone on a face it is
applied in closed form, without the surface Newton of §5.4: the face temperature
is `T` and the flux conducted into the cell is `k_eff (T − T_cell)/d`, which the
solution reports as `extras.surface_heat_flux_net`. Inside a
`CombinedThermalBC` it enters the surface balance as a large conductance
(`1e8` W·m⁻²·K⁻¹) to `T`, so the face then holds `T` only approximately. Use it for verification problems or when an experiment fixes the
surface temperature directly. The single field `T` may be constant or `T(t)`.

### 5.2.6 `RadiativeFluxBC` — external incident radiation

This is the BC for a **cone heater, furnace, or radiant panel** — an external
radiation source heating the surface. It is distinct from `RadiativeBC` (which
is the surface's *own* re-radiation loss) and from `HeatFluxBC` (which injects a
bare flux with no absorptivity or in-depth treatment).

```julia
bc = RadiativeFluxBC(25e3)                          # incident 25 kW/m², a = a_eff
bc = RadiativeFluxBC(50e3, absorptivity = 0.9)      # fixed absorptivity
bc = RadiativeFluxBC(t -> 25e3*(1 - exp(-t/10)))    # time-varying flux
bc = RadiativeFluxBC(25e3; distribution = Collimated())                    # one beam along the normal
bc = RadiativeFluxBC(25e3; distribution = Cone(deg2rad(20), deg2rad(73)))  # a cone heater ring
```

Fields:

- `flux` — incident radiative flux `q_inc` in W/m² (constant or `q_inc(t)`).
- `absorptivity` — surface absorptivity `a` in `[0, 1]`. Default `nothing`,
  which uses the material's effective surface absorptivity
  `a_eff = Σ_j v_j a_j`: each component's own `absorptivity` when set, else its
  emissivity `ε_j(T)` (Kirchhoff's law). With no component absorptivity set this
  is exactly `ε_eff`; setting one lets the absorbed heater flux differ from the
  re-radiation without splitting the BC. Either way it tracks composition and
  temperature automatically. You can override with a constant or `a(t)`.
- `distribution` — how the radiation arrives, read under `RADIATIVE_TRANSFER`
  only: `Diffuse()` (the default), equally from every direction of the
  hemisphere; `Collimated()`, one beam along the face normal; or
  `Cone(θ₁, θ₂; directions = 3)`, uniform between the polar angles `θ₁ < θ₂`
  [rad] from the normal, carried as `directions` beams. A cone whose two
  cosines round to the same `Float64`, as below a width of about 10⁻⁸ rad at
  the normal, is refused: describe it with `Collimated()`.

**Its behavior depends on the `radiation_model` keyword passed to `solve()`**
(see §7.4 and Technical Reference §8):

| `radiation_model` (in `solve`) | What `RadiativeFluxBC` does |
|---|---|
| `SURFACE_ABSORPTION` | Absorbed flux `a·q_inc` deposited as a surface boundary heat flux (opaque material) |
| `RADIATIVE_TRANSFER` | Boundary flux is **zero**. A `Diffuse()` flux crosses the exposed face at the first live cell's `ε_eff`; a `Collimated()` or `Cone` flux enters as beams carrying `a·q_inc`; either way it is absorbed in depth (`extras.radiation_absorbed` counts what crosses the face inward) |

Under `RADIATIVE_TRANSFER` the diffuse members of a condition add to the diffuse
radiation and each beam member adds its own beams. `absorptivity` belongs to beams: a diffuse member with its
own `absorptivity`, or any diffuse member on a material where a component sets
`absorptivity`, is refused, since diffuse radiation crosses the face at the
emissivity. Beams enter through one end of the line, the column's entry (§5.6); a
diffuse member on the other end, the back, makes it an open gray face. For a
beam, `absorptivity` is the fraction of the flux that enters the material (one minus
the surface reflectance, 0.92–0.96 for PMMA), not the opaque absorptivity; under
surface absorption it is the absorptivity to the heater's spectrum, which for wood
and clear polymers lies 0.02–0.09 below the emission emissivity (Technical Reference
§5.8.2).

The boundary flux from this BC has `dq_BC/dT_s = 0` (it is the *incoming* source
and does not depend on the surface temperature).

> **Do not double-count radiation.** Do not combine `RadiativeFluxBC` and
> `HeatFluxBC` for the *same* radiation source — that adds the energy twice.
> `RadiativeFluxBC` is the correct, absorptivity-aware choice for a radiant
> source.

### 5.2.7 `CombinedThermalBC` — adding BCs with `+`

A real exposed surface usually has several simultaneous heat exchanges:
incoming radiation, re-radiation loss, and convective loss. Add them with `+`:

```julia
top_thermal =
    RadiativeFluxBC(50e3, absorptivity = 0.96) +  # cone heater (incoming)
    RadiativeBC(ε = 0.96, T_inf = 330.0) +        # re-radiation loss
    ConvectiveBC(h = 10.0, T_inf = 330.0)         # convective loss
```

The combined flux is the sum of the component fluxes,
`q_BC = Σ_i q_BC,i(T_s, t)`, and the derivative is summed likewise — assembled
by a generated function for type stability. You can chain any number of thermal
BCs. Each term keeps its own `T_inf` (§5.8).

A canonical cone-calorimeter top face:

```julia
bc_set = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(50e3, absorptivity = 0.96) +
              RadiativeBC(ε = 0.96, T_inf = 330.0) +
              ConvectiveBC(h = 10.0, T_inf = 330.0),
        bottom = AdiabaticBC(),
    ),
    mass = (
        top    = AmbientGasBC(GasReservoir(P=0., T=300.)),
        bottom = ImpermeableBC(),
    ),
)
# Pair with:  solve(problem; radiation_model = SURFACE_ABSORPTION)
```

---

## 5.3 Mass boundary conditions

Species fluxes are positive outward, in kg/(m² s). Assign one complete mass
condition to each tag; mass conditions do not combine with `+`. Any boundary tag
of the mesh may take one, the two ends of a line as any side of a fixed mesh of two or
three dimensions (a tag the set leaves out is impermeable, §5.1). Each face of the tag
exchanges under it with its own cell, so a corner cell exchanges through each of its
boundary faces under that face's tag (§5.11.6), and a parameter given as `AtFace`
(§5.9) takes its value at each face.

### 5.3.1 Impermeable and prescribed species flux

```julia
sealed = ImpermeableBC()
prescribed = MassFluxBC(fluxes=(product=1e-4,air=-2e-5),
                       inflow_temperature=(air=350.,))
```

An inward species flux needs its incoming temperature. Fluxes and incoming
temperatures may be functions of time, or of the face's position and the time
(`AtFace`). A prescribed flux requires no internal
transport coefficient; its carried energy is still assembled.

### 5.3.2 Complete reservoirs

```julia
reservoir = GasReservoir(P=101325., T=300., mole_fractions=(air=1.,))
mass = (top=AmbientGasBC(reservoir),
        bottom=ImpermeableBC())
```

Reservoir mole fractions are named, nonnegative and sum to one. Unknown nonzero
species are rejected. Pressure, temperature and composition may depend on time,
or on the face's position and the time (`AtFace`, §5.9).
An explicit vacuum `GasReservoir(P=0.,T=300.)` may omit composition. Atmospheric
exchange requires the atmosphere's tracked species and appropriate initial pore
gas. Both escape and ingress follow the same constitutive path.

A wet material's reservoir names the vapour of its phase change (§4.14), which the
face exchanges in both directions. At a relative humidity `RH`:

```julia
RH, T∞, P = 0.5, 300., 101325.
x_v = RH * WATER_SATURATION(T∞) / P             # 0.0175 at 50 % and 300 K
reservoir = GasReservoir(P=P, T=T∞, mole_fractions=(air=1. - x_v, vapour=x_v))
```

A reservoir that leaves the vapour out is a perfectly dry sink for it, and `setup`
warns about it.

### 5.3.3 The mass film

An open face exchanges gas with its reservoir through an isobaric
common-diffusivity film. By default the film is the twin of the face's
convective condition (`AnalogyFilm(;Le=1.)`): its conductance follows from
the `ConvectiveBC`'s `h` by the heat–mass transfer analogy,
`g=h/(c_p Le^(2/3))`, with the reservoir gas's heat capacity. A face without a
convective condition, or facing a vacuum, has no external film and the
reservoir is in direct contact. `MassTransferFilm(g)` sets the conductance
`g=ρD/δ` in kg/(m² s) explicitly, as a number, a law of the surface temperature
or an `AtFace` parameter; `film=nothing`
selects direct contact, which fixes the surface composition to the reservoir
and is the wrong limit for an outgassing face whose matrix passes gas faster
than the film would. A finite film solves surface fractions jointly with the
thermal balance; zero conductance permits only donor bulk flow. The model, the
signed blowing/reversal limits and the criteria for when the film matters are
in Technical Reference §9.4.

When the face's `ConvectiveBC` carries a `PoolingFilm`, the default film is
that model's own: a molar film (the form an ideal gas obeys, since `c·D` does
not depend on composition) whose conductance `ψ·g·s^n_D` takes `ψ` from the
solved surface composition, so the heat and gas exchange of the face pool
together:

```julia
purge = GasReservoir(P = 101325.0, T = 360.0, mole_fractions = (N2 = 1.0,))
pyrolysate = GasSpecies(:pyrolysate; M = 0.042, c = 2000.0, k = 0.05, V_D = 65.4)
thermal = HeatFluxBC(5e4) + ConvectiveBC(h = 11.2, T_inf = 360.0,
                                         blowing = PoolingFilm(NITROGEN; volatiles = pyrolysate))
mass = AmbientGasBC(purge)   # the PoolingFilm's own film
```

For one volatile with no net nitrogen flux this is exactly the model's
face-gas equation, and it extends it to nitrogen expelled from the pores or
diffusing in against the outflow. It needs one volatile: a lumped `volatiles`,
or a material with one gas besides the free stream. It also needs a reservoir
of the free-stream gas alone and a face with no other convective condition. An
explicit `MassTransferFilm` there is rejected, since it would leave the gas
exchange without the `ψ` the heat exchange applies, and `AnalogyFilm(Le = ...)`
must keep `Le = 1`. The model is that of an apparatus's upward sample face: on a
mesh of two or three dimensions a `PoolingFilm` applies only on a fixed mesh and on
a tag whose every
face has its outward normal along the mesh's last coordinate direction, as the
`:top` of a `box_mesh` has, and `setup` refuses it on any other (`the pooling film
of :… is the model of an apparatus's upward sample face: on a mesh of 2 dimensions
it applies on a flat tag that looks along the last coordinate direction, and the
face … does not`) and on a moving mesh, whose faces turn with their nodes (`a
pooling film on a moving mesh is a line's: the mesh has 2 dimensions, and the film
of :… is the model of a face that keeps looking along the last coordinate
direction`). Lumped volatiles are counted at the surrogate's molar mass
in this film, whatever the material's gas components carry for pore transport.

The reservoir must be the model's free-stream gas alone. A purge of air works
when air is one tracked component with a `GasSpecies` of its own as the free
stream; air written as separate nitrogen and oxygen components, which
oxygen-dependent kinetics need, is not supported on a `PoolingFilm` face.
Technical Reference §9.4.2 lists what supporting it would take.

The reservoir composition is the gas at the edge of the boundary layer. Under
a flame that gas is oxygen-free, so a deck with oxygen-dependent kinetics
should give `mole_fractions` as a function of time that removes the oxygen
after ignition.

---

## 5.4 Surface temperature and carried energy

The surface temperature is determined from the thermal condition and conduction
through the current half-cell distance, measured along the face's normal. On a mesh
of two or three dimensions a face that exchanges gas conducts as a face without gas
does: with its cell's conductivity along the normal, `n·K·n` (§6.8.5), and, where the
cells fit temperature gradients (§6.8.4), the part of the flux along the face read
from its cell's gradient; the gas leaves or enters with its cell's transport
coefficients along the normal. With a mass film or hydraulic resistance,
surface temperature, fractions and pressure are solved together whenever their
equations couple. A bounded, scaled local Newton solve must converge and have a
resolved nonsingular Jacobian; otherwise the solver diagnoses the local failure.

Outward gas carries surface enthalpy; inward gas carries its specified incoming
enthalpy. The reported boundary heat uses the reservoir control surface. For an
LTE wall heat film, `q_reservoir=q_surface+H_reservoir-H_surface`, so total outward
energy is `H_reservoir-q_reservoir=H_surface-q_surface`. An adiabatic boundary
has no hidden incoming-gas heating. A convective film and its reservoir must use
the same incoming stream temperature; radiative surroundings can differ.

`CouetteFilm` uses the signed sum of species heat-capacity fluxes. Without a
solved mass film, empirical pooling/property-ratio models support outward
products or pure free-stream suction and diagnose unsupported mixed
counterflow; on a solved film they accept any flux pattern against a reservoir
of their free-stream gas alone. See Technical Reference §9.5 for the control
surface, approximation and supported domains.

---

## 5.5 Pressure-gradient and hydraulic-resistance boundaries

```julia
gradient = NeumannPressureBC(gradient=-1e5,T=300.,mole_fractions=(air=1.,))
reservoir = GasReservoir(P=101325.,T=300.,mole_fractions=(air=1.,))
resistive = ConvectivePressureBC(reservoir;resistance=1e6,flow=:darcy_velocity)
```

The pressure gradient is outward [Pa/m]. It determines surface pressure through
the current half-cell distance; accepted surface pressure must be nonnegative.
The resistance law is `P_surface-P_reservoir=resistance*flow`. Choose
`:darcy_velocity` [m/s] or `:mass` [kg/(m² s)]; resistance units are pressure
divided by that quantity, and the resistance is a constant, a law of the
surface temperature (a Darcy skin has `R=μ(T)δ/(ρ_g K)`) or an `AtFace`
parameter (§5.9). A zero resistance
fixes pressure. `ConvectivePressureBC` carries the same mass film as
`AmbientGasBC` (`film=`, default `AnalogyFilm()`). Both variants supply
complete composition and incoming energy data and support either gas model.

A hydraulic resistance has a limit at a face whose cell is very permeable along
the face's normal. Under Darcy flow or the dusty-gas law, with a permeability
along the normal near `1e-10` m², the surface solve of a `ConvectivePressureBC`
face stalls at a residual above its tolerance of `2e-12`: the evaluation fails
and the step is rejected (`statistics.transport_rejections`, §8.14), on a line
as on a mesh of two dimensions. A grain that ends at such a face meets it where
its permeability reaches that size: a wood of `1e-13` m² across the grain and a
thousand times that along it does, its grain along the normal of a face under the
resistance. A larger resistance meets the limit at a smaller permeability, the
balance's slope in the surface pressure growing with their product: under a
resistance to the mass flux near `3e8` Pa m² s/kg a wood of `1e-12` m² meets it
at some states, whose steps are rejected and retried. The Douglas fir
section of §5.11.6, whose grain ends at its open sides, exchanges there through an
`AmbientGasBC` and its film, and every surface solve of its sides converges within
that tolerance.

`ImpermeableBC` on the back face means an intact foil. A foil wrap is not a
gas seal at the pore pressures pyrolysis generates, so when pore pressure is
compared with measurements represent a leaky back by `ConvectivePressureBC`
with the resistance of the backing board (about `3e3` Pa m² s/kg for a
ceramic-fibre board, i.e. effectively ambient pressure); predicted pore
pressures are means over a cracked char and are credible to about 2 bar
overpressure (Technical Reference §9.4.3).

---

## 5.6 Radiation models and the boundary conditions

The two radiation models are selected by the `radiation_model` keyword of
`solve()` (default `SURFACE_ABSORPTION`), not by a BC in the set, and there is no
radiation BC type: the incoming radiation is always a `RadiativeFluxBC` in the
thermal slot (§5.2.6), and the surface's own emission a `RadiativeBC` (§5.2.4).

| `radiation_model` | Where radiation is absorbed and emitted | Requirements |
|---|---|---|
| `SURFACE_ABSORPTION` (default) | at the face: the `RadiativeFluxBC` and the `RadiativeBC` act in the surface balance of their face (opaque material) | — |
| `RADIATIVE_TRANSFER` | through the solid: the radiation crosses the exposed face at the exposed cell's `ε_eff` both ways and every cell absorbs and emits at its `α` | a `RadiativeBC` or `RadiativeFluxBC` on an end of the line; a planar line (a component with `α = 0` is transparent; nothing checks it) |

Under `RADIATIVE_TRANSFER` the radiation field is two hemispherical fluxes per face,
toward the back and toward the exposed face, plus one beam per direction of a
collimated or cone heater, all unknowns of the state solved with it; each is tied to
its neighbour by the exact transfer across one cell, so the Jacobian stays banded
(Technical Reference §8.3).

The radiation enters the line at one end, the column's **entry**, chosen by the
conditions of the two ends whatever their tags:

1. the end whose condition carries beams (a `RadiativeFluxBC` with a
   `Collimated()` or `Cone` distribution);
2. without beams, the one end whose condition has a `RadiativeBC` or a
   `RadiativeFluxBC` member;
3. with both ends radiating diffusely, the line's last face, the face at its
   last node (`:top` on a line built with the default tags).

The other end is the **back**. On a line with the default tags heated at `:top`
the entry is `:top` and the back `:bottom`; a line tagged otherwise, or heated
at its first face, follows the same rule. How each end behaves:

| Face | Its condition | What the radiation rows do |
|---|---|---|
| the entry, the exposed face | holds a `RadiativeBC` or a `RadiativeFluxBC` | a gray interface at the exposed cell's `ε_eff` both ways, open to the diffuse radiation of its members (`F·σ·T_∞⁴` per `RadiativeBC`, the flux of each `Diffuse()` `RadiativeFluxBC`); beams enter there |
| the back | no `RadiativeBC` or `RadiativeFluxBC` | a mirror: it reflects everything that reaches it, beams included, which travel back up as diffuse radiation |
| the back | a `RadiativeBC` and/or a `Diffuse()` `RadiativeFluxBC` | an open gray face at the last cell's `ε_eff`, facing the radiation of its members |

`setup` refuses, under `RADIATIVE_TRANSFER`: a line neither of whose ends has a
radiative member; beams on both ends (give one end's `RadiativeFluxBC` a
`Diffuse()` distribution); a `RadiativeBC` with its own `ε` on any tag; a diffuse
`RadiativeFluxBC` with its own `absorptivity`, or on a material where a component
sets `absorptivity`; with `deactivation = true`, an entry at the line's first face,
since cells leave a line at its last face (§8.9); and a mesh of more than one
dimension or non-planar coordinates. A substrate under the sample (an insulation
board, a holder) is best modelled as cells of its own material, which then absorb and
emit through the same rows.

When you set up a deck:

- **The mesh.** Each cell emits at its own temperature, so the cell size sets how well
  the emission is resolved: keep `α_eff·Δz ≤ 0.5` where the solid's own radiation
  matters (within 5 % of the continuum's radiative conductivity), and grade the mesh
  toward the surface for an opaque char, whose exposed cell emits at its centre
  temperature (§6.3; Technical Reference §8.6).
- **The conductivity.** `k` is the conductive part under radiative transfer: the rows
  carry the solid's radiation at its `α`, so a Rosseland `T³` term for that band is not
  added to `k` (§3.2.1).

For a solver comparison, distinguish incident irradiation, absorbed
irradiation and net heat entering the material. ThermaKin2Ds can assign
absorbed radiation to a selected element; the pinned Gpyro V2 boundary path
can attenuate positive net radiation after re-radiation is subtracted; FDS's
optional two-flux model includes internal emission, with a different angular
factor from ours. Copying the same incident
flux and absorption coefficient does not reproduce all three treatments.
Match the deposition and loss model using Technical Reference §§8.9 and
12.11 before comparing temperature histories.

A heater under `RADIATIVE_TRANSFER` needs a distribution. A target that states only
that the flux is absorbed at the surface emissivity is met by `Diffuse()` and by
`Collimated()`. A cone from the normal, `Cone(0, θ₂)`, deposits between the two for θ₂
up to about 70° and slightly nearer the face than `Diffuse()` beyond. The choice
matters: on the MaCFP PMMA property sets that absorb in depth, a collimated heater
differs from the diffuse default by a median of 0.9–1.7 % per set in the time to half
mass loss (4.6 % in one case) and 0.7–4.4 % in peak mass-loss rate
([MaCFP PMMA validation](../validation/macfp_pmma.md)). To compare with another
code, match its heater and its closure as well as its absorption coefficient: FDS's
two-flux sweep agrees with a diffuse heater at the attenuation of Technical Reference
§8.9.3.

---

## 5.7 Mesh motion in ALE simulations (no boundary conditions needed)

Mesh motion is **not configured through boundary conditions** — there are no
mesh-motion BC types, and the `thermal` and `mass` slots of a
`BoundaryConditionSet` say nothing about it. With `solve(problem; use_ale = true)`
the mesh's pinned nodes (on a line the back node, `z = 0`) stay at rest and
every other node moves with the solid velocity plus a correction, `w = v_s + c`.
The solid velocity follows from the cells' volumetric strain rates through one
algebraic balance row per cell (on a mesh of two or three dimensions through the
closure of §8.7), so the top surface follows the material as it shrinks or
swells. On a moving mesh of two or three dimensions velocity components are also
held without a condition: a symmetry tag of the set holds its nodes' component
along its normal, the axis of a meridian section the radial component of its
nodes, whose radius stays zero (§5.1.1), and a wall named by the `slip` keyword of
`solve` the component it gives (§8.7). Under the column closure every node keeps
to its column besides, and every line of nodes along the columns is held at one
end, by a pinned tag, by a symmetry plane or a slip wall normal to them, or by the
axis. The correction
`c` is zero unless an equidistribution correction is installed, which `setup`
does where the mesh moves, cells are deactivated and a layer can vanish; it
moves the nodes inside a vanishing layer so that its cells thin together, and
keeps layer interfaces with the solid (Chapter 10; Technical Reference §11).

---

## 5.8 Choosing ambient temperatures

Two thermal BCs carry an ambient temperature `T_∞`: `ConvectiveBC` and
`RadiativeBC` each have their own `T_inf`, which enters only that BC's own flux.
BCs without an ambient (`HeatFluxBC`, `AdiabaticBC`, `RadiativeFluxBC`,
`DirichletThermalBC`) carry none. In a `CombinedThermalBC` each term keeps its
own `T_inf`: a top BC of `RadiativeBC(T_inf = 330)` plus
`ConvectiveBC(T_inf = 300)` re-radiates to 330 K and convects to 300 K. The
surface energy balance (§5.4) has no ambient reference temperature of its own.

Practical guidance: set `T_inf` consistently on the loss terms (`RadiativeBC`,
`ConvectiveBC`) to the experimental surroundings temperature. In a cone
calorimeter the cone shroud and chamber are warmer than room temperature; values
in the 300–360 K range are common and used in the shipped examples.

---

## 5.9 Parameters of time and position

Any BC parameter shown above as "constant or function of `t`" accepts a
single-argument function. The solver evaluates it at the current time. Examples:

```julia
# Heat-flux ramp
HeatFluxBC(t -> 50e3 * min(t / 5.0, 1.0))           # linear ramp to 50 kW/m² over 5 s

# Time-varying incident radiation
RadiativeFluxBC(t -> 25e3 * (1 - exp(-t / 10)))

# Warming ambient in a convective loss term
ConvectiveBC(h = 10.0, T_inf = t -> 300 + 0.5 * t)

# Pulsed mass extraction: MMA drawn out after 50 s [kg/(m² s)], positive outward;
# a flux given as a function needs the temperature it would enter at
MassFluxBC(fluxes = (MMA = t -> t < 50 ? 0.0 : 1e-3,), inflow_temperature = (MMA = 300.0,))
```

> **Note on time-varying radiation flux.** Every condition parameter is
> evaluated at the time of each residual evaluation — constant and time-varying
> alike, with no up-front constancy detection; under `RADIATIVE_TRANSFER` the
> exposed face's rows read `q_inc(t)` at that time. A ramped or modulated
> flux is therefore always tracked. You do not need to do anything special —
> just supply `t -> …` as the flux.

A parameter that depends on **where** the face is as well as on the time is
written `AtFace(f)`, with `f(x, t)`: `x` the centre of the face the condition
applies on, at the current node positions (a number on a line, an `SVector` on
a mesh of more dimensions: on a meridian section `(r, z)`, the midpoint of the
face's edge in the section; on a polar mesh the midpoint of the face's chord,
inside the circle), and `t` the time [s]. `AtFace` is accepted wherever a
parameter may be a number or a function of time: `HeatFluxBC`'s `flux`,
`ConvectiveBC`'s `h` and `T_inf`, `RadiativeBC`'s `ε`, `T_inf` and `F`,
`DirichletThermalBC`'s `T`, `RadiativeFluxBC`'s `flux` and `absorptivity`,
`GasReservoir`'s `P`, `T` and `mole_fractions`, `NeumannPressureBC`'s `gradient`,
`T` and `mole_fractions`, the entries of `MassFluxBC`'s `fluxes` and
`inflow_temperature`, a `MassTransferFilm`'s conductance and
`ConvectivePressureBC`'s `resistance`.

```julia
# On a moving mesh, a heater flux that falls as the surface recedes from its
# initial position z = L (x is the surface position [m] on a line)
L = 0.01
heater = RadiativeFluxBC(AtFace((x, t) -> 50e3 * (0.025 / (0.025 + L - x))^2))

# On a mesh of more dimensions, a flux map over the faces of one tag
flux_map = HeatFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.1 * (x[1] - 0.05)^2 / 0.05^2)))

# A reservoir whose composition varies along the face: one AtFace returns the
# whole named tuple of mole fractions
reservoir = GasReservoir(P = 101325.0, T = 300.0,
                         mole_fractions = AtFace((x, t) -> (N2 = 1 - 0.1x, steam = 0.1x)))
```

Each face of a tag reads its own value. On a fixed mesh the face centre is
that of the mesh you built; on a moving mesh it is the centre the state gives,
so the value follows the face as it moves, and the Jacobian carries its
derivative with respect to the node positions. Under the frames of a material
that conducts along its axes (§6.8.5), on a mesh whose cells fit temperature
gradients (§6.8.4), a `DirichletThermalBC` temperature given
as `AtFace` is differentiated in `x` at each face of its tag, by forward-mode
automatic differentiation, so its function must accept dual numbers (branch only
on `ForwardDiff.value`). An emissivity, a film
conductance or a hydraulic resistance given as `AtFace` depends on the face and
the time in place of the surface temperature, which their plain functions read.
`validate_problem` and `setup` check a mass condition with `AtFace` parameters
face by face, at the face centres of the mesh you built and the start of the
time span, so a reservoir pressure that is negative on one face is refused
there. Under `RADIATIVE_TRANSFER` the condition of the column's entry and its
beams read the exposed face's centre, and an open back's condition the back
face's (§5.6).

---

## 5.10 Initial conditions

Initial conditions are supplied to `PyrolysisProblem` as functions of the spatial
coordinate `z` (in meters, with `z = 0` at the bottom, `z = L` at the top).
`setup` evaluates them at the cell centres of the mesh's reference positions:
the initial temperature of cell `i` is `T_initial(z_i)` and its initial mass of
component `j` is `m_ij = ξ_initial[j](z_i)·V_i`, since the component masses are
the states (a profile that varies inside a cell is sampled at its centre, not
averaged). Nothing is stored on the mesh. Two inputs:

- `T_initial` — a function `z -> T` returning the initial temperature in K.
  Default: `z -> 300.0`.
- `ξ_initial` — the initial mass concentrations `ξ_j(z)` in kg/m³, one entry per
  component. Accepts a `Vector` of functions (one per component), a single
  function (used for every component), or you may omit it for the auto-default.

To see the values a mesh gets, call `initial_fields` (exported by the `Problem`
submodule), which returns the cell-centre temperatures and the `NC × n`
concentration matrix:

```julia
T0, ξ0 = Pyrolysis.Problem.initial_fields(problem)
```

The integrator refuses an initial state in which a component mass is more
negative than its tolerance or a cell is at or below absolute zero (an
`ArgumentError` from `solve`), so the profiles must be non-negative.

```julia
problem = PyrolysisProblem(
    mesh = mesh,
    material = material,            # NC = 2 here: virgin solid + gas
    bc_set = bc_set,
    T_initial = z -> 300.0,                  # uniform 300 K
    ξ_initial = [z -> 1190.0, z -> 0.0],     # full virgin density, no gas
    tspan = (0.0, 100.0),
)
```

### 5.10.1 Auto-defaults

If you omit `ξ_initial`, the constructor builds a sensible default: the **first
component, if it is a `SolidComponent`, is placed at its reference density** (its density
function evaluated at 300 K) and all other components are set to zero. This is
correct for the common "single virgin solid that decomposes into gas(es) and
char" setup, where component 1 is the virgin solid. Always double-check it
matches your component ordering; if not, pass `ξ_initial` explicitly.

`T_initial` defaults to a uniform 300 K.

### 5.10.2 Uniform vs. depth-varying profiles

A uniform value is just a constant-returning closure:

```julia
T_initial = z -> 300.0
ξ_initial = [z -> 1190.0, z -> 0.0]   # uniform composition
```

For a non-uniform start (e.g. a pre-charred surface layer, or a moisture
gradient) make the closures depend on `z`:

```julia
L = 0.02  # domain thickness [m]
# Warmer at the exposed top, cooler at the substrate
T_initial = z -> 300.0 + 50.0 * (z / L)

# A thin char layer near the surface (component 2 = char), virgin below
ξ_initial = [
    z -> z > 0.9 * L ? 200.0 : 1190.0,   # virgin: depleted near top
    z -> z > 0.9 * L ? 150.0 : 0.0,      # char: present near top
    z -> 0.0,                            # gas: none initially
]
```

The initial masses also set the per-cell **dry-solid mass**, the denominator of
the pyrolysis progress `χ` whose column average `χ̄` a lateral-shrinkage law
reads, `m_{dry,i} = V_i · Σ_{solid} ξ_{j,i}(0)` over the
`SolidComponent`s (see Technical Reference §12.8 and §10.3).

**Layered samples.** Put a material interface on a mesh node (for example with
`line_mesh`) and give the components a step there, so every cell
starts with one layer's composition. `setup` finds the layer interfaces from
which condensed components each cell starts with, and on a moving mesh with
deactivation it keeps those nodes with the solid (Chapter 10); the `lagrangian`
keyword of `solve` names them explicitly. A layered sample can also be written
by layer: `regions` of `Region`s, each the cells it covers and its initial
concentrations by component name, take the place of `ξ_initial`, and the
regions can name the components their cells hold and the interfaces between
them (§7.1.4).

### 5.10.3 Profile helper functions

Convenience profile builders are available in the `Problem` submodule (not
top-level exported). Import them explicitly when you want them:

```julia
import Pyrolysis.Problem: step_profile, linear_profile, gaussian_profile, tanh_profile

z_int = 0.9 * L
# Sharp step: char above the interface, virgin below
ξ_char_initial = z -> step_profile(z; z_interface = z_int,
                                       value_left = 0.0, value_right = 150.0)

# Linear temperature ramp through the thickness
T_initial = z -> linear_profile(z; z_min = 0.0, z_max = L,
                                    value_min = 300.0, value_max = 350.0)

# Smooth (tanh) interface instead of a hard step
ξ_char_initial = z -> tanh_profile(z; z_center = z_int, width = 0.001,
                                      value_left = 0.0, value_right = 150.0)

# Gaussian bump (e.g. a localized moisture pocket)
ξ_moist_initial = z -> gaussian_profile(z; z_center = 0.5 * L, width = 0.002,
                                           amplitude = 100.0, baseline = 0.0)
```

Their signatures:

| Helper | Keyword arguments |
|---|---|
| `step_profile(z; z_interface, value_left, value_right)` | step at `z_interface` |
| `linear_profile(z; z_min, z_max, value_min, value_max)` | clamped linear ramp |
| `gaussian_profile(z; z_center, width, amplitude, baseline = 0.0)` | Gaussian bump |
| `tanh_profile(z; z_center, width, value_left, value_right)` | smooth step |

A smooth (`tanh`) interface spreads a composition change over several cells and
can soften the startup transient of a single-material gradient. For a layered
sample, prefer a step on a node: a smooth profile leaves every component present
in the transition cells, so the interface that `setup` detects moves to wherever
the profile's tail reaches exactly zero.

A moisture profile carries its vapour. With a phase change on the material, give the
vapour and the background gas at each depth from the condensed composition there, so
that the pore gas starts in equilibrium everywhere (§4.14.3):

```julia
ξc(z)  = (ξ_wood, ξ_moist_initial(z), 0.0, 0.0)         # wood, water, vapour, air
p_v(z) = equilibrium_vapour_pressure(material, ξc(z), T_initial(z))
ξ_vapour_initial = z -> equilibrium_vapour_concentration(material, ξc(z), T_initial(z))
ξ_air_initial    = z -> background_gas_concentration(material, :air, ξc(z), T_initial(z);
                                                    P = 101325.0 - p_v(z))
```

`setup` warns when a cell starts more than 1 % off equilibrium.

---

## 5.11 Common configurations (worked recipes)

### 5.11.1 Cone calorimeter (opaque charring solid)

External cone flux absorbed at the surface, with re-radiation and convective
losses; gas escapes by convective mass transfer; insulated, impermeable back
face:

```julia
bc_set = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(50e3, absorptivity = 0.96) +
              RadiativeBC(ε = 0.96, T_inf = 330.0) +
              ConvectiveBC(h = 10.0, T_inf = 330.0),
        bottom = AdiabaticBC(),
    ),
    mass = (
        top    = AmbientGasBC(GasReservoir(P=0., T=300.)),
        bottom = ImpermeableBC(),
    ),
)
solution = solve(problem; radiation_model = SURFACE_ABSORPTION)
```

### 5.11.2 Semi-transparent polymer (radiative transfer)

Same incoming radiation, but carried through the solid, every cell absorbing and
emitting (requires absorption coefficients `α` on the components):

```julia
bc_set = BoundaryConditionSet(
    thermal = (
        top = RadiativeFluxBC(50e3) +          # diffuse: crosses the face at the cell's ε_eff
              RadiativeBC(T_inf = 300.0) +     # no ε: the face uses the cell's
              ConvectiveBC(h = 10.0, T_inf = 300.0),
        bottom = AdiabaticBC(),                # a mirror for the radiation
    ),
    mass = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)
solution = solve(problem; radiation_model = RADIATIVE_TRANSFER)
```

A cone heater's radiation arrives within a cone of directions rather than
diffusely; `RadiativeFluxBC(50e3; distribution = Cone(deg2rad(20), deg2rad(73)))`
sends it in as three beams, and `Collimated()` as one beam along the normal. A sample
whose back faces open surroundings takes `bottom = RadiativeBC(T_inf = 300.0)`, an
open gray back.

### 5.11.3 Furnace temperature program on the exposed face

A prescribed heating program is most directly modeled by holding the surface
temperature with a time-dependent `DirichletThermalBC`:

```julia
β = 10.0 / 60.0   # 10 K/min in K/s
bc_set = BoundaryConditionSet(
    thermal = (top = DirichletThermalBC(t -> 300.0 + β * t),
               bottom = AdiabaticBC()),
    mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)
```

### 5.11.4 A pressure reservoir for a gas-bearing char

For a material containing `:air`, an atmospheric boundary is:

```julia
reservoir = GasReservoir(P=101325., T=300., mole_fractions=(air=1.,))
bcs = BoundaryConditionSet(
    thermal=(top=ConvectiveBC(h=10., T_inf=300.), bottom=AdiabaticBC()),
    mass=(top=AmbientGasBC(reservoir), bottom=ImpermeableBC()))
```

This permits both ingress and escape through the twin of the convective film;
`film=MassTransferFilm(g)` sets the conductance explicitly and `film=nothing`
puts the reservoir in direct contact. Use `ConvectivePressureBC` with a named
flow measure when the exterior instead has a hydraulic resistance.

### 5.11.5 A line heated at both ends

Each end takes the condition of its tag, so a sample exposed on both faces needs
no special input; naming the ends after the experiment keeps the deck readable:

```julia
mesh = line_mesh(collect(range(0.0, 0.02; length = 41)); bottom = :rear, top = :front)
heated = RadiativeFluxBC(3e4) + RadiativeBC(T_inf = 300.0) +
         ConvectiveBC(h = 10.0, T_inf = 300.0)
bc_set = BoundaryConditionSet(thermal = (front = heated, rear = heated))
# … problem = PyrolysisProblem(mesh = mesh, bc_set = bc_set, …)
solution = solve(problem; surface = :front, back = :rear)
```

The mesh has no `:top` or `:bottom`, so `solve` names the faces its surface and
back series read (§9.2); without them those series are `NaN`. Under
`RADIATIVE_TRANSFER` with both ends radiating diffusely the radiation enters at the
line's last face, `:front` here, and the `:rear` end is an open back facing the
radiation of its own condition (§5.6).

### 5.11.6 A planar section with open sides

A sample 5 cm wide and 12 mm deep, heated over its top and open to the ambient air
through its top and its two sides, on an insulating, gas-tight holder: a fixed planar
section (`fixed = true` pins every node; a section that moves with the solid carries its gas
under the column closure, §6.8.4).
The sides convect and re-radiate to the room and exchange gas with
its air through the film their `ConvectiveBC` gives by the heat–mass transfer analogy
(§5.3.3), the top does the same under the heater, and the bottom is adiabatic and
impermeable:

```julia
using Pyrolysis

wood = SolidComponent(:wood; ρ = 500.0, ρ_intrinsic = 1500.0, c = 1500.0, k = 0.15,
                      ε = 0.9, λ = 5e-7, κ = 1e-15)
char = SolidComponent(:char; ρ = 150.0, ρ_intrinsic = 1800.0, c = 1100.0, k = 0.08,
                      ε = 0.95, λ = 1e-5, κ = 1e-12)
gas  = GaseousComponent(:gas; M = 0.06, c = 1800.0, k = 0.03)
air  = GaseousComponent(:air; M = 0.029, c = 1000.0, k = 0.026)
pyrolysis = Reaction(:pyrolysis, :wood => (:char, :gas);
                     A = 1e10, E = 1.5e5, h = 3e5, yields = (0.25, 0.75))
material = Material(name = :wood, components = (wood, char, gas, air),
                    reactions = (pyrolysis,))

section = box_mesh(collect(range(0.0, 0.05; length = 21)),    # 5 cm wide, 20 columns
                   collect(range(0.0, 0.012; length = 11));   # 12 mm deep, 10 rows
                   fixed = true)
ambient = GasReservoir(P = 101325.0, T = 300.0, mole_fractions = (air = 1.0,))
losses = RadiativeBC(T_inf = 300.0) + ConvectiveBC(h = 10.0, T_inf = 300.0)
bc_set = BoundaryConditionSet(
    thermal = (top = RadiativeFluxBC(5e4) + losses, left = losses, right = losses,
               bottom = AdiabaticBC()),
    mass = (top = AmbientGasBC(ambient), left = AmbientGasBC(ambient),
            right = AmbientGasBC(ambient), bottom = ImpermeableBC()),
)
ξ_air = background_gas_concentration(material, :air, (500.0, 0.0, 0.0, 0.0), 300.0)
open_section(material; orientation = nothing) = PyrolysisProblem(
    mesh = section, material = material, bc_set = bc_set,
    ξ_initial = [x -> 500.0, x -> 0.0, x -> 0.0, x -> ξ_air],
    tspan = (0.0, 60.0), orientation = orientation,
)

# The same wood with its grain along the section's width: along the grain ten times
# the transfer coefficient and a thousand times the permeability it has across it
grained = Material(name = :wood, reactions = (pyrolysis,), components = (
    SolidComponent(:wood; ρ = 500.0, ρ_intrinsic = 1500.0, c = 1500.0, k = 0.15, ε = 0.9,
                   λ = PerAxis(5e-6, 5e-7, 5e-7), κ = PerAxis(1e-12, 1e-15, 1e-15)),
    SolidComponent(:char; ρ = 150.0, ρ_intrinsic = 1800.0, c = 1100.0, k = 0.08, ε = 0.95,
                   λ = PerAxis(1e-4, 1e-5, 1e-5), κ = PerAxis(1e-9, 1e-12, 1e-12)),
    gas, air))

isotropic = solve(open_section(material))
along = solve(open_section(grained; orientation = grain_along(1; radial = 2)))
side_share(sol) = (sol.boundary_outflow[:left][end] + sol.boundary_outflow[:right][end]) /
                  sum(sol.boundary_outflow[tag][end] for tag in (:top, :left, :right))
side_share(isotropic), side_share(along)    # the sides' share of the outflow at the end
```

Each face of a tag exchanges under the tag's condition, so the two top corner cells
exchange through their top face and their side face both. `grain_along(1; radial = 2)`
puts the grain along the section's width, its first coordinate, and the radial axis
through its depth. The conductivity is one law along every axis, so the conduction is
isotropic, while the permeability and the transfer coefficient enter each face along its
normal (§6.8.5). Every face of the rectangle carries its gas along the line between the
cell centres, which `setup` checks (§6.8.4), and the conduction takes its two-point
form. `sol.boundary_outflow[tag]` is the mass leaving through each tag at each saved
time, per metre of depth [kg/s] (§9.2), and `sol.gas.pressure_max` the largest pore
pressure.

`examples/douglas_fir_deck.jl` builds this deck for the Douglas fir of the cone
calorimeter at 50 kW/m² (fourteen components, five pyrolysis steps and the phase change
of its moisture, the ambient air humid): `douglas_fir_section(nx, ny; sides = :open,
grain = true)` is the section 5 cm wide and 12 mm deep on a fixed mesh, its top that of the
12 mm line
`douglas_fir_line` (the heater, convection and re-radiation, an `AmbientGasBC` reservoir
through an explicit film), its sides open as above, its grain along the width with ten
times the transfer coefficient and a thousand times the permeability it has across it;
`grain = false` gives the isotropic wood and `sides = :sealed` adiabatic, impermeable
sides.

```julia
include("examples/douglas_fir_deck.jl")       # from the repository root
open_grain = solve(douglas_fir_section(20, 10; grain = true); DOUGLAS_FIR_SOLVE...,
                   use_ale = false)
```

Over the first minute on 20 × 10 cells, in the temperature form, against the deck's
line of 10 cells (`douglas_fir_line(10)`, on a fixed mesh), the open sides of the
isotropic section carry 4.3 % of the outflow and its mean mass-loss rate is 3.8 % under
the line's. With the grain along the section the sides carry 75 % of it and the rate is
14 % above the line's; under the drying front the pore pressure falls below the ambient
one, to 1.0075e5 Pa, and the sides draw air in while they vent: over the minute
1.65e-3 kg of air enters and 1.86e-3 kg of it leaves, per metre of depth. The sealed
section reproduces the line's mean mass-loss rate to seven digits. These are the figures
of this mesh, not converged values.

With `fixed = false` the deck builds the section to move with the solid, its bottom held
and its columns the lines of nodes through its depth; `use_ale = true` then solves it
(§14.3), and §15.13.4 sizes such a run.

---

## 5.12 Caveats and pitfalls

- **Incoming energy needs complete gas data.** Outflow carries enthalpy at the
  surface temperature; inflow carries its specified reservoir enthalpy. An LTE
  thermal film accounts for the adjustment between those control surfaces in
  its coupled surface balance, but only through its blowing model: under the
  default `NoBlowing` the heating of gas drawn in is dropped, a term bounded
  by the inflow times its heat capacity times the temperature difference, so
  forced-suction cases take `CouetteFilm` (Technical Reference §9.5.1).
  Adiabatic and prescribed-heat boundaries use reservoir carried enthalpy
  directly. Use the assembled boundary diagnostics to avoid adding incoming
  energy twice (§5.4).

- **`radiation_model` defaults to `SURFACE_ABSORPTION`.** A `RadiativeFluxBC` is
  always applied: under the default it is absorbed at the surface (the absorbed
  flux is applied as a boundary heat flux). Choose `RADIATIVE_TRANSFER`
  (semi-transparent) to carry radiation through the solid; an end of the line
  then needs a `RadiativeBC` or `RadiativeFluxBC`, a `RadiativeBC` takes no `ε`,
  and a diffuse `RadiativeFluxBC` no `absorptivity` (§5.6).

- **Only thermal and mass BCs go in the set.** `BoundaryConditionSet` accepts
  only `AbstractThermalBC` and `AbstractMassBC` payloads — a wrong-kind BC
  throws at construction. Mesh motion needs no BC at all (it is automatic
  with `use_ale = true`), and there is no radiation BC type.

- **Complete gas data.** Pressure boundaries use the chosen gas model and
  require species and incoming-energy data. Both ingress and escape are
  represented. Sealed gas still has a pore EOS.

- **Don't double-specify a radiation source.** Use `RadiativeFluxBC` (not also
  `HeatFluxBC`) for the cone/panel; use `RadiativeBC` for the surface's own
  re-radiation loss. They are different physical terms.

- **Match `ξ_initial` to your component order.** The auto-default only fills
  component 1 (if solid). For lumped gas transport materials, initialize the pore gas at
  ambient pressure with `background_gas_concentration(material, :air, ξ_condensed, T)`
  (exported at the top level): a pore space started as a vacuum against a
  101325 Pa boundary draws early product gas inward. For multi-solid or moisture-bearing materials, supply
  `ξ_initial` explicitly so virgin solid, char, moisture, and gases start with
  the right concentrations; a wet material's pore vapour starts in equilibrium with
  its water, the background gas at the rest of the pressure (§5.10.2).
- **Give a wet material a humid reservoir.** An `AmbientGasBC` whose reservoir does not
  name the vapour of a phase change dries the face as if the air were bone dry (§5.3.2).

For deeper background on the boundary physics, the surface Newton solve, and the
radiation models, see Technical Reference §12 (boundary and initial conditions),
§8 (thermal radiation), §7 (energy assembly and the gas enthalpy flux), and §9
(gas transport and pressure).
