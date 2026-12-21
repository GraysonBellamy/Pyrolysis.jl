# V-GT-10 — steady Darcy flow through a rectangle, isotropic

**Tags:** `gas_transport`, `darcy`, `two_dimensional`, `per_axis`, `orientation`, `steady`

**References:**

- separation of variables: the line's parabola less a cosine-hyperbolic remainder (exact/darcy_series.jl, self-tested)

## Problem statement

One ideal gas (M = 0.029 kg/mol, μ = 2e-5 Pa·s) is produced uniformly, at S
[kg/(m³·s)], in the pores (porosity 0.5) of an inert solid at 300 K and
leaves by Darcy flow alone (the lumped transfer law with no gas transfer
coefficient). The solid fills [0, W] × [0, H], H = 0.01 m, 1 m deep; its
permeability is given per material axis, κ = (ρκ₀, κ₀, κ₀) with
κ₀ = 1e-12 m² and ρ the ratio of the member. With u = p² and
K_a = κ_a M/(2 μ R T) along each axis a, the steady pressure obeys a linear
equation,

    −∇·(K ∇u) = S.

    member   ρ      W         grain      sides at a given pressure
    a        1      2H        along x    left, right, top at p₀; bottom sealed
    b        1000   2H √ρ     along x    the same
    c        10     2H        along x    the same
    d        10     2H √ρ     tilted     all four, at the exact field

p₀ = 1e5 Pa. The sides open to reservoirs at the solid's temperature, in
direct contact (no film), so the body stays isothermal. In a, b and c the
exact pressure is the series of exact/darcy_series.jl (`DarcyRectangle`),

    u = p₀² + S x (W − x)/(2 K_x) − Σ_{n odd} A_n sin(α_n x) cosh(γ_n z)/cosh(γ_n H),

α_n = nπ/W, γ_n = α_n √(K_x/K_z), A_n = 4 S/(n π K_x α_n²), and S puts its
peak, at the middle of the sealed bottom, at 1.001 p₀: 100 Pa above p₀, so
small that p = √u is nearly linear in u and the errors in p are those of the
linear problem (test/multid/test_darcy_order.jl holds a's order at rises to
0.1 p₀). Stretching b's width by √ρ makes its solution a's in the stretched
coordinate: b shows that each coefficient reaches the faces it belongs to, c
what the mesh makes of an anisotropic pressure field.

In d the grain is turned by θ = 0.0833° out of the x axis, which puts K n at
0.75° from n on the faces across z and at a tenth of that on the faces
across x: the two-point flux between cell centres, which the gas takes,
holds K n and not the part of the flux along the face. The exact field is

    u = c₀ − a X² − b Z² − c X Z,   S = 2 (K_xx a + K_zz b + K_xz c),

X and Z from the centre, with c₀ = (1.001 p₀)², a = b/ρ, c = √(ab) and b
such that u = p₀² at the two corners where it is lowest (a = 1.1434e10,
b = 1.1434e11, c = 3.6158e10 Pa²/m²), and each face of the four sides is held
at √u at its centre.

The answer is the steady state of the discretization, found by Newton's
iteration on the gas mass rows (`discrete_steady_gas`), on 2n × n uniform
cells of a fixed mesh. Compared: the cell pressures with p = √u at the
centroids, L² (volume-weighted) and L∞ [Pa], and the gas leaving through each
side with the exact outflow (relative error). On every mesh the outflows sum
to the source, S W H, to 1e-9, and no cell lies below p₀ by more than 1e-8 of
the rise. The expected order is 2 in both norms, held on 16 → 32 and
32 → 64 in a and b and on 32 → 64 and 64 → 128 in c, whose coarser pairs do
not resolve the layer under its open top, 1/γ₁ = 0.2 H thick. The outflows of
a and b split evenly between the top and the two sides and are exact to
round-off; those of c, where they do not, converge at a rate between 1.6 and
2.1 on the same pairs, held below 2 by the two corners where an open side
meets the open top, about which u has an r² log r term. In d the part of the
flux the two-point form leaves out, K_xz ∂u/∂x through the bottom and the top
and K_xz ∂u/∂z through the left and the right, stays as the mesh is refined:
the outflow through each side has no order, and is held to 2 % of itself at
every resolution.

On 16 cells along z, a is also integrated in time, from p₀ to 0.2 s (20 times
the pressure's diffusion time H² μ φ/(κ₀ p₀) = 0.01 s): its final pressures
are held to the Newton iteration's within 1e-8 of the rise, its outflows, as
get_boundary_exchange reports them, within 1e-8, and the mass ledger of the
gas closes to 1e-6 of the gas produced in the enthalpy form.

## V-GT-10a — steady Darcy flow through a rectangle, isotropic

_The outflows' errors are round-off and have no order. The mesh of 16 cells along z is also integrated in time (its row of the table times both solves): at 0.2 s its pressures lie within 8.8e-13 of the rise of the Newton iteration's, its outflows within 1.8e-12, and the mass ledger of the gas closes to 1.0e-9 and 9.5e-9 of the gas produced (temperature, enthalpy form)._

### Quantities of interest (n = 64 cells along z (the rectangle has 2n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-pressure error of the steady state | 0.0079 | 0 | 0.0079 | 0.378 | yes | Pa; 3× observed 0.126 Pa (n = 16, both energy forms) |
| L∞ cell-pressure error of the steady state | 0.01029 | 0 | 0.01029 | 0.4836 | yes | Pa; 3× observed 0.1612 Pa (n = 16, both energy forms) |
| gas outflow through the side :left, signed relative error | 1.66e-12 | 0 | 1.66e-12 | 1e-09 | yes | criterion; exact by symmetry, observed at most 1.7e-12 (n = 8 to 64) |
| gas outflow through the side :right, signed relative error | -5.504e-13 | 0 | 5.504e-13 | 1e-09 | yes | criterion; exact by symmetry, observed at most 1.7e-12 (n = 8 to 64) |
| gas outflow through the side :top, signed relative error | 6.668e-13 | 0 | 6.668e-13 | 1e-09 | yes | criterion; exact by symmetry, observed at most 1.7e-12 (n = 8 to 64) |
| gas outflow summed over the open tags | 3.947e-05 | 3.947e-05 | 6.11e-13 | 1e-09 | yes | kg/s against the source's rate; criterion |
| lowest pressure's deficit below p_0, share of the rise | -0.000772 | — | 0 | 1e-08 | yes | negative where every cell is above p₀; criterion |

![V-GT-10a pressure](assets/V-GT-10a/V-GT-10a_pressure.png)

![V-GT-10a pressure_error](assets/V-GT-10a/V-GT-10a_pressure_error.png)

![V-GT-10a convergence](assets/V-GT-10a/V-GT-10a_convergence.png)

### Convergence

| cells along z (the rectangle has 2n × n) | h | wall (s) | L2 | Linf | outflow_left | outflow_right | outflow_top |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.003692 | 0.4996 | 0.6258 | 4.807e-13 | 3.348e-14 | 2.175e-13 |
| 16 | 0.0625 | 0.1656 | 0.126 | 0.1612 | 6.711e-13 | 1.571e-13 | 6.717e-13 |
| 32 | 0.03125 | 0.06998 | 0.03158 | 0.04087 | 6.084e-13 | 6.738e-13 | 2.403e-13 |
| 64 | 0.01562 | 0.2097 | 0.0079 | 0.01029 | 1.66e-12 | 5.504e-13 | 6.668e-13 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.994 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-9 |
| abstol | 1.0e-11 |
| pressure_tolerance | 0.001 |

## V-GT-10b — steady Darcy flow through a rectangle, κ_x/κ_z = 1000, the width stretched by its root

_The pressure errors are the isotropic member's: the two problems are one in the stretched coordinate. The outflows' errors are round-off and have no order._

### Quantities of interest (n = 64 cells along z (the rectangle has 2n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-pressure error of the steady state | 0.0079 | 0 | 0.0079 | 0.378 | yes | Pa; 3× observed 0.126 Pa (n = 16, both energy forms) |
| L∞ cell-pressure error of the steady state | 0.01029 | 0 | 0.01029 | 0.4836 | yes | Pa; 3× observed 0.1612 Pa (n = 16, both energy forms) |
| gas outflow through the side :left, signed relative error | -5.682e-13 | 0 | 5.682e-13 | 1e-09 | yes | criterion; exact by symmetry, observed at most 1.7e-12 (n = 8 to 64) |
| gas outflow through the side :right, signed relative error | 1.695e-13 | 0 | 1.695e-13 | 1e-09 | yes | criterion; exact by symmetry, observed at most 1.7e-12 (n = 8 to 64) |
| gas outflow through the side :top, signed relative error | 3.516e-13 | 0 | 3.516e-13 | 1e-09 | yes | criterion; exact by symmetry, observed at most 1.7e-12 (n = 8 to 64) |
| gas outflow summed over the open tags | 0.001248 | 0.001248 | 7.609e-14 | 1e-09 | yes | kg/s against the source's rate; criterion |
| lowest pressure's deficit below p_0, share of the rise | -0.000772 | — | 0 | 1e-08 | yes | negative where every cell is above p₀; criterion |

![V-GT-10b pressure](assets/V-GT-10b/V-GT-10b_pressure.png)

![V-GT-10b pressure_error](assets/V-GT-10b/V-GT-10b_pressure_error.png)

![V-GT-10b convergence](assets/V-GT-10b/V-GT-10b_convergence.png)

### Convergence

| cells along z (the rectangle has 2n × n) | h | wall (s) | L2 | Linf | outflow_left | outflow_right | outflow_top |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.003702 | 0.4996 | 0.6258 | 1.383e-13 | 3.393e-13 | 3.064e-13 |
| 16 | 0.0625 | 0.01398 | 0.126 | 0.1612 | 1.529e-14 | 5.542e-13 | 1.598e-13 |
| 32 | 0.03125 | 0.06843 | 0.03158 | 0.04087 | 5.908e-13 | 5.837e-14 | 2.083e-13 |
| 64 | 0.01562 | 0.6029 | 0.0079 | 0.01029 | 5.682e-13 | 1.695e-13 | 3.516e-13 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.994 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |

## V-GT-10c — steady Darcy flow through a rectangle, κ_x/κ_z = 10

_The largest pressure error sits at the middle of the open top._

### Quantities of interest (n = 128 cells along z (the rectangle has 2n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-pressure error of the steady state | 0.004244 | 0 | 0.004244 | 0.2017 | yes | Pa; 3× observed 0.06723 Pa (n = 32, both energy forms) |
| L∞ cell-pressure error of the steady state | 0.01525 | 0 | 0.01525 | 0.6966 | yes | Pa; 3× observed 0.2322 Pa (n = 32, both energy forms) |
| gas outflow through the side :left, signed relative error | 8.88e-05 | 0 | 8.88e-05 | 0.003153 | yes | 3× observed 0.001051 (n = 32, both energy forms) |
| gas outflow through the side :right, signed relative error | 8.88e-05 | 0 | 8.88e-05 | 0.003153 | yes | 3× observed 0.001051 (n = 32, both energy forms) |
| gas outflow through the side :top, signed relative error | -0.0004286 | 0 | 0.0004286 | 0.01521 | yes | 3× observed 0.005071 (n = 32, both energy forms) |
| gas outflow summed over the open tags | 0.000236 | 0.000236 | 1.081e-12 | 1e-09 | yes | kg/s against the source's rate; criterion |
| lowest pressure's deficit below p_0, share of the rise | -0.0003653 | — | 0 | 1e-08 | yes | negative where every cell is above p₀; criterion |

![V-GT-10c pressure](assets/V-GT-10c/V-GT-10c_pressure.png)

![V-GT-10c pressure_error](assets/V-GT-10c/V-GT-10c_pressure_error.png)

![V-GT-10c convergence](assets/V-GT-10c/V-GT-10c_convergence.png)

### Convergence

| cells along z (the rectangle has 2n × n) | h | wall (s) | L2 | Linf | outflow_left | outflow_right | outflow_top |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.00368 | 0.9674 | 2.892 | 0.01083 | 0.01083 | 0.05227 |
| 16 | 0.0625 | 0.01346 | 0.2622 | 0.8649 | 0.003459 | 0.003459 | 0.0167 |
| 32 | 0.03125 | 0.05286 | 0.06723 | 0.2322 | 0.001051 | 0.001051 | 0.005071 |
| 64 | 0.01562 | 0.2191 | 0.01694 | 0.06001 | 0.0003089 | 0.0003089 | 0.001491 |
| 128 | 0.007812 | 1.027 | 0.004244 | 0.01525 | 8.88e-05 | 8.88e-05 | 0.0004286 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.962 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |

## V-GT-10d — steady Darcy flow through a rectangle, the grain tilted to a defect of 0.75°, κ ratio 10

_The errors do not converge to zero: the two-point flux leaves out the part of the flux along the face at every resolution. Each side's error is held to 2 % of its outflow._

### Quantities of interest (n = 64 cells along z (the rectangle has 2n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-pressure error of the steady state | 0.03444 | 0 | 0.03444 | 0.1321 | yes | Pa; 3× observed 0.04402 Pa (n = 32, both energy forms) |
| L∞ cell-pressure error of the steady state | 0.05733 | 0 | 0.05733 | 0.2033 | yes | Pa; 3× observed 0.06778 Pa (n = 32, both energy forms) |
| gas outflow through the side :left, signed relative error | -0.0009484 | 0 | 0.0009484 | 0.02 | yes | criterion: 2 % of the side's own outflow |
| gas outflow through the side :right, signed relative error | -0.0009484 | 0 | 0.0009484 | 0.02 | yes | criterion: 2 % of the side's own outflow |
| gas outflow through the side :bottom, signed relative error | 0.0009484 | 0 | 0.0009484 | 0.02 | yes | criterion: 2 % of the side's own outflow |
| gas outflow through the side :top, signed relative error | 0.0009484 | 0 | 0.0009484 | 0.02 | yes | criterion: 2 % of the side's own outflow |
| gas outflow summed over the open tags | 8.425e-05 | 8.425e-05 | 4.874e-13 | 1e-09 | yes | kg/s against the source's rate; criterion |
| lowest pressure's deficit below p_0, share of the rise | -0.02002 | — | 0 | 1e-08 | yes | negative where every cell is above p₀; criterion |

![V-GT-10d pressure](assets/V-GT-10d/V-GT-10d_pressure.png)

![V-GT-10d pressure_error](assets/V-GT-10d/V-GT-10d_pressure_error.png)

![V-GT-10d convergence](assets/V-GT-10d/V-GT-10d_convergence.png)

### Convergence

| cells along z (the rectangle has 2n × n) | h | wall (s) | L2 | Linf | outflow_left | outflow_right | outflow_bottom | outflow_top |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.00732 | 0.2517 | 0.2767 | 0.0009453 | 0.0009453 | 0.0009453 | 0.0009453 |
| 16 | 0.0625 | 0.03096 | 0.08458 | 0.1096 | 0.0009477 | 0.0009477 | 0.0009477 | 0.0009477 |
| 32 | 0.03125 | 0.1788 | 0.04402 | 0.06778 | 0.0009483 | 0.0009483 | 0.0009483 | 0.0009483 |
| 64 | 0.01562 | 0.584 | 0.03444 | 0.05733 | 0.0009484 | 0.0009484 | 0.0009484 | 0.0009484 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 0.955 (L2).

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
