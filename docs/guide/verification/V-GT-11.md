# V-GT-11 — steady Darcy flow through a cylinder with sealed ends, κ_z/κ_r = 1000

**Tags:** `gas_transport`, `darcy`, `two_dimensional`, `axisymmetric`, `per_axis`, `orientation`, `steady`

**References:**

- the radial parabola of p² under a uniform source (closed form, exact/darcy_series.jl, self-tested)

## Problem statement

The gas and the solid of V-GT-10 (one ideal gas of constant viscosity,
produced uniformly at S [kg/(m³·s)] in the pores of an inert solid at 300 K,
leaving by Darcy flow alone) in the cylinder r ≤ R, 0 ≤ z ≤ H, R = H = 0.01 m,
its grain along the axis: the permeability is ρκ₀ along z and κ₀ = 1e-12 m²
across it. With u = p² and K_a = κ_a M/(2 μ R T),

    −K_r (u_rr + u_r/r) − K_z u_zz = S,

the side at p₀ = 1e5 Pa and the bottom sealed. The open sides meet reservoirs
at the solid's temperature in direct contact (no film).

    member   ρ = κ_z/κ_r   top      exact pressure
    a        1000          sealed   u = p₀² + S (R² − r²)/(4 K_r)
    b        1             at p₀    the Bessel series below
    c        10            at p₀    the same

    u = p₀² + S (R² − r²)/(4 K_r) − Σ_m A_m J₀(β_m r/R) cosh(γ_m z)/cosh(γ_m H),

β_m the zeros of J₀, γ_m = (β_m/R) √(K_r/K_z), A_m = 2 S R²/(K_r β_m³ J₁(β_m))
(`DarcyCylinder`, exact/darcy_series.jl). S puts the peak, at the axis and
the sealed bottom, at 1.001 p₀, 100 Pa above p₀. In a nothing flows along z,
so the axial permeability, a thousand times the radial, must not enter. In c
a layer 2H/(π √ρ) = 0.2 R thick lies along the open side.

The answer is the steady state of the discretization, found by Newton's
iteration on the gas mass rows (`discrete_steady_gas`), on n × n uniform
rectangles of the meridian section revolved over the full turn, fixed, the
first column on the axis. Compared: the cell pressures with p = √u at the
centroids of the section, L² (weighted by the cells' volumes of revolution)
and L∞ [Pa], and the gas leaving through the side and the top with the exact
outflows over the full turn (relative errors). On every mesh the outflows sum
to the source, S π R² H, to 1e-9, no cell lies below p₀ by more than 1e-8 of
the rise, and the faces on the axis carry no flux at all. The expected order
is 2 in both norms, held on 16 → 32 and 32 → 64 in a and b and on 32 → 64 in
c, whose coarser pairs do not resolve its layer. All of a's gas leaves through
the side, exactly to round-off; the outflows of b and c converge at a rate
between 1.6 and 2.1 on the same pairs, held below 2 by the corner where the
open side meets the open top, about which u has an r² log r term.

On 16 cells a side, b is also integrated in time, from p₀ to 0.2 s (20 times
the pressure's diffusion time): its final pressures are held to the Newton
iteration's within 1e-8 of the rise, its outflows per unit area, as
get_boundary_exchange reports them, within 1e-8, and the mass ledger of the
gas closes to 1e-6 of the gas produced in the enthalpy form.

The material, the solve and the quantities compared are those of V-GT-10.jl
(`_vgt10_problem`, `_vgt10_case`).

## V-GT-11a — steady Darcy flow through a cylinder with sealed ends, κ_z/κ_r = 1000

_The axial permeability, a thousand times the radial, does not enter the exact field. The outflow's error is round-off and has no order._

### Quantities of interest (n = 64 cells a side (the meridian section is n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-pressure error of the steady state | 0.006104 | 0 | 0.006104 | 0.293 | yes | Pa; 3× observed 0.09766 Pa (n = 16, both energy forms) |
| L∞ cell-pressure error of the steady state | 0.006106 | 0 | 0.006106 | 0.2931 | yes | Pa; 3× observed 0.0977 Pa (n = 16, both energy forms) |
| gas outflow through the side :right, signed relative error | 5.119e-12 | 0 | 5.119e-12 | 1e-09 | yes | criterion; the side carries all of the source, observed at most 5.2e-12 (n = 8 to 64) |
| gas outflow summed over the open tags | 7.309e-07 | 7.309e-07 | 5.119e-12 | 1e-09 | yes | kg/s against the source's rate; criterion |
| lowest pressure's deficit below p_0, share of the rise | -0.01563 | — | 0 | 1e-08 | yes | negative where every cell is above p₀; criterion |
| gas flux through the axis faces | 0 | 0 | 0 | 2.225e-308 | yes | kg/(m²·s), the largest over the faces; exactly zero |

![V-GT-11a pressure](assets/V-GT-11a/V-GT-11a_pressure.png)

![V-GT-11a pressure_error](assets/V-GT-11a/V-GT-11a_pressure_error.png)

![V-GT-11a convergence](assets/V-GT-11a/V-GT-11a_convergence.png)

### Convergence

| cells a side (the meridian section is n × n) | h | wall (s) | L2 | Linf | outflow_right |
| --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.00227 | 0.3906 | 0.3908 | 2.852e-13 |
| 16 | 0.0625 | 0.00655 | 0.09766 | 0.0977 | 3.672e-13 |
| 32 | 0.03125 | 0.02194 | 0.02441 | 0.02443 | 5.186e-13 |
| 64 | 0.01562 | 0.1055 | 0.006104 | 0.006106 | 5.119e-12 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 2 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |

## V-GT-11b — steady Darcy flow through a cylinder with an open top, isotropic

_The mesh of 16 cells a side is also integrated in time (its row of the table times both solves): at 0.2 s its pressures lie within 7.3e-13 of the rise of the Newton iteration's, its outflows within 1.6e-12, and the mass ledger of the gas closes to 6.3e-10 and 1.4e-8 of the gas produced (temperature, enthalpy form)._

### Quantities of interest (n = 64 cells a side (the meridian section is n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-pressure error of the steady state | 0.008501 | 0 | 0.008501 | 0.4047 | yes | Pa; 3× observed 0.1349 Pa (n = 16, both energy forms) |
| L∞ cell-pressure error of the steady state | 0.01503 | 0 | 0.01503 | 0.6945 | yes | Pa; 3× observed 0.2315 Pa (n = 16, both energy forms) |
| gas outflow through the side :right, signed relative error | 1.225e-05 | 0 | 1.225e-05 | 0.0005217 | yes | 3× observed 0.0001739 (n = 16, both energy forms) |
| gas outflow through the side :top, signed relative error | -2.617e-05 | 0 | 2.617e-05 | 0.001115 | yes | 3× observed 0.0003715 (n = 16, both energy forms) |
| gas outflow summed over the open tags | 9.106e-07 | 9.106e-07 | 1.933e-12 | 1e-09 | yes | kg/s against the source's rate; criterion |
| lowest pressure's deficit below p_0, share of the rise | -0.0009866 | — | 0 | 1e-08 | yes | negative where every cell is above p₀; criterion |
| gas flux through the axis faces | 0 | 0 | 0 | 2.225e-308 | yes | kg/(m²·s), the largest over the faces; exactly zero |

![V-GT-11b pressure](assets/V-GT-11b/V-GT-11b_pressure.png)

![V-GT-11b pressure_error](assets/V-GT-11b/V-GT-11b_pressure_error.png)

![V-GT-11b convergence](assets/V-GT-11b/V-GT-11b_convergence.png)

### Convergence

| cells a side (the meridian section is n × n) | h | wall (s) | L2 | Linf | outflow_right | outflow_top |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.001871 | 0.5292 | 0.877 | 0.0005853 | 0.00125 |
| 16 | 0.0625 | 0.08155 | 0.1349 | 0.2315 | 0.0001739 | 0.0003715 |
| 32 | 0.03125 | 0.02492 | 0.03394 | 0.05937 | 4.712e-05 | 0.0001007 |
| 64 | 0.01562 | 0.07821 | 0.008501 | 0.01503 | 1.225e-05 | 2.617e-05 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.987 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-9 |
| abstol | 1.0e-11 |
| pressure_tolerance | 0.001 |

## V-GT-11c — steady Darcy flow through a cylinder with an open top, κ_z/κ_r = 10

_The largest pressure error sits beside the open side, in the first cells of the layer._

### Quantities of interest (n = 64 cells a side (the meridian section is n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-pressure error of the steady state | 0.019 | 0 | 0.019 | 0.2258 | yes | Pa; 3× observed 0.07525 Pa (n = 32, both energy forms) |
| L∞ cell-pressure error of the steady state | 0.05129 | 0 | 0.05129 | 0.5769 | yes | Pa; 3× observed 0.1923 Pa (n = 32, both energy forms) |
| gas outflow through the side :right, signed relative error | -0.001505 | 0 | 0.001505 | 0.01513 | yes | 3× observed 0.005042 (n = 32, both energy forms) |
| gas outflow through the side :top, signed relative error | 0.0006691 | 0 | 0.0006691 | 0.006723 | yes | 3× observed 0.002241 (n = 32, both energy forms) |
| gas outflow summed over the open tags | 3.803e-06 | 3.803e-06 | 1.268e-12 | 1e-09 | yes | kg/s against the source's rate; criterion |
| lowest pressure's deficit below p_0, share of the rise | -0.001256 | — | 0 | 1e-08 | yes | negative where every cell is above p₀; criterion |
| gas flux through the axis faces | 0 | 0 | 0 | 2.225e-308 | yes | kg/(m²·s), the largest over the faces; exactly zero |

![V-GT-11c pressure](assets/V-GT-11c/V-GT-11c_pressure.png)

![V-GT-11c pressure_error](assets/V-GT-11c/V-GT-11c_pressure_error.png)

![V-GT-11c convergence](assets/V-GT-11c/V-GT-11c_convergence.png)

### Convergence

| cells a side (the meridian section is n × n) | h | wall (s) | L2 | Linf | outflow_right | outflow_top |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.00233 | 1.065 | 2.414 | 0.05009 | 0.02227 |
| 16 | 0.0625 | 0.006558 | 0.292 | 0.7126 | 0.0163 | 0.007248 |
| 32 | 0.03125 | 0.02612 | 0.07525 | 0.1923 | 0.005042 | 0.002241 |
| 64 | 0.01562 | 0.1075 | 0.019 | 0.05129 | 0.001505 | 0.0006691 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.938 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
