# V-MMS-07 — manufactured solutions on a moving meridian section: a uniform state stays uniform

**Tags:** `mms`, `ale`, `two_dimensional`, `axisymmetric`, `order_verification`, `gcl`, `free_stream`

**References:**

- Roache, Verification and Validation in Computational Science (MMS methodology)
- exact/meridian_mms.jl (the fields, their sources and the motions, self-tested)

## Problem statement

The meridian section of a solid cylinder from its axis, 1 cm in radius and
1 cm high, on n × n quadrilaterals smoothly distorted, over 5 s: the mesh
moves, and the solve is held at 5 s against manufactured fields of the
temperature and of two concentrations (exact/meridian_mms.jl), at the cells'
centroids where they are then and weighted by their volumes of revolution
then. The flux of the manufactured temperature enters through the side and
the two ends. On the CI mesh of 8 cells a side the errors stay within three
times those measured; the orders are read on 16 → 32 and 32 → 64 cells a
side.

Members a to d move the mesh by a prescribed velocity over two inert solids
of different density, specific heat and conductivity, at rest. Every
inventory then crosses the faces at the mesh-relative velocity, at the
upwind cell's value.

- a: uniform fields, the outline shrinking along r and z and the interior
  swirling. The relative fluxes of a uniform state balance the change of the
  cells' volumes on any mesh, so the errors are the time integration's: at
  most 1e-5 of each concentration (a hundred times the relative tolerance)
  and 1e-10 K, on every rung. No order shows this: a relative flux that
  breaks the balance at second order leaves the orders of b to d as they
  are.
- b: fields of (r, t), the mesh moving along z by an amount that varies in r,
  and c: fields of (z, t), the mesh moving along r with the outer radius.
  The fields do not vary along the motion, so the upwind value is the face's
  to second order: the L² errors fall at an order between 1.9 and 2.1. On c
  the pair 8 → 16 is below it for the temperature (1.74), and is reported.
- d: fields of (r, z, t) under a's motion. The upwind value is first order
  along the motion, and so is the solution: the order approaches 1 from
  below, and lies between 0.9 and 1.1 on 32 → 64. The pairs before it are
  reported.

Members e and f move the mesh with the solid, under the column closure. A
solid turns to gas; its strain rate is posed first, so that the velocity
along the columns is its integral in closed form, and its concentration
follows from the kinetics. Nothing crosses a face, and the L² errors of the
temperature, the solid and the gas fall at an order between 1.9 and 2.1. The
columns run along the height in e and along the radius in f. The largest
distance of a node from its exact trajectory is reported: it falls at order 2
along the radius and at order 1 along the height, where the velocities the
cells' balances leave free alternate from column to column with an amplitude
that is largest on the axis. The cells' volumes are held whatever that
amplitude.

- g: the order in time. The fields of d on rectangles that contract along r
  and z, so that no face's relative velocity reverses (at a reversal the
  upwind side changes and the flux has a kink, which costs the order in
  time). Fixed steps of 1, 1/2, 1/4, 1/8 and 1/16 s against 1/64 s on 8 × 8
  cells, by the largest difference of a cell's temperature at 5 s. The
  integrator's order is 5; the last two pairs lie between 4.5 and 5.5.
- h: a uniform state of a reacting solid stays uniform under the column
  closure. Wood turns to 15 % char and 85 % gas on 6 × 6 rectangles, from
  650 K, every side adiabatic, over 60 s, to half its volume, with the
  columns along the height and then along the radius. At every accepted step
  the spread over the cells is at most 1e-10 K, and 1e-12 of each
  concentration (the solids' relative to the wood's at the start, the gas's
  to its largest at the time).

## V-MMS-07a — manufactured solutions on a moving meridian section: a uniform state stays uniform

### Quantities of interest (n = 64 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² relative error of the first solid's concentration | 5.421e-11 | 0 | 5.421e-11 | 1e-05 | yes | a hundred times the relative tolerance; observed 3.4e-10 and 3.4e-10 (n = 8, temperature and enthalpy forms) |
| L² relative error of the second solid's concentration | 5.421e-11 | 0 | 5.421e-11 | 1e-05 | yes | a hundred times the relative tolerance; observed 3.4e-10 and 3.4e-10 (n = 8, temperature and enthalpy forms) |
| L² cell-temperature error at 5 s | 6.555e-14 | 0 | 6.555e-14 | 1e-10 | yes | observed 3.0e-14 and 1.2e-13 K (n = 8, temperature and enthalpy forms) |

![V-MMS-07a uniform_error](assets/V-MMS-07a/V-MMS-07a_uniform_error.png)

![V-MMS-07a convergence](assets/V-MMS-07a/V-MMS-07a_convergence.png)

### Convergence

| cells a side | h | ξ1_L2 | ξ1_Linf | ξ2_L2 | ξ2_Linf | T_L2 | T_Linf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 3.439e-10 | 6.817e-10 | 3.439e-10 | 6.817e-10 | 2.997e-14 | 1.137e-13 |
| 16 | 0.0625 | 1.9e-10 | 3.943e-10 | 1.9e-10 | 3.943e-10 | 6.606e-14 | 2.842e-13 |
| 32 | 0.03125 | 1.014e-10 | 2.134e-10 | 1.014e-10 | 2.134e-10 | 9.655e-14 | 3.411e-13 |
| 64 | 0.01562 | 5.421e-11 | 1.114e-10 | 5.421e-11 | 1.114e-10 | 6.555e-14 | 3.411e-13 |

No order: the discretization reproduces the reference, and every error of the assert-mode ladder is at most 1.0e-5.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |

## V-MMS-07b — manufactured solutions on a moving meridian section: fields of the radius, the mesh moving along the height

### Quantities of interest (n = 64 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at 5 s | 0.005744 | 0 | 0.005744 | 1.129 | yes | 3× the larger; observed 0.3763 and 0.3763 K (n = 8, temperature and enthalpy forms) |
| L∞ cell-temperature error at 5 s | 0.02236 | 0 | 0.02236 | 3.702 | yes | 3× the larger; observed 1.234 and 1.234 K (n = 8, temperature and enthalpy forms) |
| L² relative error of the first solid's concentration | 6.155e-06 | 0 | 6.155e-06 | 0.001141 | yes | 3× the larger; observed 0.0003805 and 0.0003805 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the first solid's concentration | 1.606e-05 | 0 | 1.606e-05 | 0.002903 | yes | 3× the larger; observed 0.0009676 and 0.0009676 (n = 8, temperature and enthalpy forms) |
| L² relative error of the second solid's concentration | 6.288e-06 | 0 | 6.288e-06 | 0.001166 | yes | 3× the larger; observed 0.0003885 and 0.0003885 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the second solid's concentration | 1.781e-05 | 0 | 1.781e-05 | 0.003243 | yes | 3× the larger; observed 0.001081 and 0.001081 (n = 8, temperature and enthalpy forms) |

![V-MMS-07b edge_error](assets/V-MMS-07b/V-MMS-07b_edge_error.png)

![V-MMS-07b convergence](assets/V-MMS-07b/V-MMS-07b_convergence.png)

### Convergence

| cells a side | h | T_L2 | T_Linf | ξ1_L2 | ξ1_Linf | ξ2_L2 | ξ2_Linf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.3763 | 1.234 | 0.0003805 | 0.0009676 | 0.0003885 | 0.001081 |
| 16 | 0.0625 | 0.09343 | 0.3398 | 9.721e-05 | 0.0002541 | 9.927e-05 | 0.0002821 |
| 32 | 0.03125 | 0.02312 | 0.08803 | 2.452e-05 | 6.415e-05 | 2.505e-05 | 7.099e-05 |
| 64 | 0.01562 | 0.005744 | 0.02236 | 6.155e-06 | 1.606e-05 | 6.288e-06 | 1.781e-05 |

Observed order 2.012 (T_L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |

## V-MMS-07c — manufactured solutions on a moving meridian section: fields of the height, the mesh moving along the radius

### Quantities of interest (n = 64 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at 5 s | 0.001065 | 0 | 0.001065 | 0.1569 | yes | 3× the larger; observed 0.05231 and 0.05231 K (n = 8, temperature and enthalpy forms) |
| L∞ cell-temperature error at 5 s | 0.008365 | 0 | 0.008365 | 0.8115 | yes | 3× the larger; observed 0.2705 and 0.2705 K (n = 8, temperature and enthalpy forms) |
| L² relative error of the first solid's concentration | 2.488e-06 | 0 | 2.488e-06 | 0.000468 | yes | 3× the larger; observed 0.000156 and 0.000156 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the first solid's concentration | 7.15e-06 | 0 | 7.15e-06 | 0.001254 | yes | 3× the larger; observed 0.0004179 and 0.0004179 (n = 8, temperature and enthalpy forms) |
| L² relative error of the second solid's concentration | 1.812e-06 | 0 | 1.812e-06 | 0.000333 | yes | 3× the larger; observed 0.000111 and 0.000111 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the second solid's concentration | 5.449e-06 | 0 | 5.449e-06 | 0.000945 | yes | 3× the larger; observed 0.000315 and 0.000315 (n = 8, temperature and enthalpy forms) |

![V-MMS-07c edge_error](assets/V-MMS-07c/V-MMS-07c_edge_error.png)

![V-MMS-07c convergence](assets/V-MMS-07c/V-MMS-07c_convergence.png)

### Convergence

| cells a side | h | T_L2 | T_Linf | ξ1_L2 | ξ1_Linf | ξ2_L2 | ξ2_Linf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.05231 | 0.2705 | 0.000156 | 0.0004179 | 0.000111 | 0.000315 |
| 16 | 0.0625 | 0.01564 | 0.1044 | 3.971e-05 | 0.0001124 | 2.867e-05 | 8.457e-05 |
| 32 | 0.03125 | 0.004165 | 0.0311 | 9.955e-06 | 2.848e-05 | 7.23e-06 | 2.155e-05 |
| 64 | 0.01562 | 0.001065 | 0.008365 | 2.488e-06 | 7.15e-06 | 1.812e-06 | 5.449e-06 |

Observed order 1.876 (T_L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |

## V-MMS-07d — manufactured solutions on a moving meridian section: fields and motion along both axes

### Quantities of interest (n = 64 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at 5 s | 0.2614 | 0 | 0.2614 | 4.992 | yes | 3× the larger; observed 1.664 and 1.664 K (n = 8, temperature and enthalpy forms) |
| L∞ cell-temperature error at 5 s | 0.6213 | 0 | 0.6213 | 10.29 | yes | 3× the larger; observed 3.431 and 3.431 K (n = 8, temperature and enthalpy forms) |
| L² relative error of the first solid's concentration | 0.001018 | 0 | 0.001018 | 0.019 | yes | 3× the larger; observed 0.006334 and 0.006334 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the first solid's concentration | 0.002813 | 0 | 0.002813 | 0.03768 | yes | 3× the larger; observed 0.01256 and 0.01256 (n = 8, temperature and enthalpy forms) |
| L² relative error of the second solid's concentration | 0.001645 | 0 | 0.001645 | 0.03012 | yes | 3× the larger; observed 0.01004 and 0.01004 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the second solid's concentration | 0.004059 | 0 | 0.004059 | 0.07629 | yes | 3× the larger; observed 0.02543 and 0.02543 (n = 8, temperature and enthalpy forms) |

![V-MMS-07d edge_error](assets/V-MMS-07d/V-MMS-07d_edge_error.png)

![V-MMS-07d convergence](assets/V-MMS-07d/V-MMS-07d_convergence.png)

### Convergence

| cells a side | h | T_L2 | T_Linf | ξ1_L2 | ξ1_Linf | ξ2_L2 | ξ2_Linf |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 1.664 | 3.431 | 0.006334 | 0.01256 | 0.01004 | 0.02543 |
| 16 | 0.0625 | 0.9557 | 2.136 | 0.003641 | 0.008752 | 0.005857 | 0.01451 |
| 32 | 0.03125 | 0.5082 | 1.187 | 0.00196 | 0.005154 | 0.003163 | 0.007832 |
| 64 | 0.01562 | 0.2614 | 0.6213 | 0.001018 | 0.002813 | 0.001645 | 0.004059 |

Observed order 0.8923 (T_L2), expected 1.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |

## V-MMS-07e — manufactured solutions on a moving meridian section: a reacting solid whose columns run along the height

### Quantities of interest (n = 64 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at 5 s | 0.002788 | 0 | 0.002788 | 0.5484 | yes | 3× the larger; observed 0.1828 and 0.1828 K (n = 8, temperature and enthalpy forms) |
| L∞ cell-temperature error at 5 s | 0.008416 | 0 | 0.008416 | 1.604 | yes | 3× the larger; observed 0.5348 and 0.5348 K (n = 8, temperature and enthalpy forms) |
| L² relative error of the solid's concentration | 7.876e-06 | 0 | 7.876e-06 | 0.001538 | yes | 3× the larger; observed 0.0005125 and 0.0005125 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the solid's concentration | 0.0001666 | 0 | 0.0001666 | 0.007266 | yes | 3× the larger; observed 0.002422 and 0.002422 (n = 8, temperature and enthalpy forms) |
| L² relative error of the gas's concentration | 0.0002291 | 0 | 0.0002291 | 0.04515 | yes | 3× the larger; observed 0.01505 and 0.01505 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the gas's concentration | 0.0007199 | 0 | 0.0007199 | 0.1357 | yes | 3× the larger; observed 0.04523 and 0.04523 (n = 8, temperature and enthalpy forms) |
| largest distance of a node from its exact trajectory | 4.59e-06 | 0 | 4.59e-06 | Inf | yes | observed 3.644e-5 and 3.644e-5 m (n = 8); reported, not asserted |

![V-MMS-07e edge_error](assets/V-MMS-07e/V-MMS-07e_edge_error.png)

![V-MMS-07e convergence](assets/V-MMS-07e/V-MMS-07e_convergence.png)

### Convergence

| cells a side | h | T_L2 | T_Linf | solid_L2 | solid_Linf | gas_L2 | gas_Linf | node |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.1828 | 0.5348 | 0.0005125 | 0.002422 | 0.01505 | 0.04523 | 3.644e-05 |
| 16 | 0.0625 | 0.04548 | 0.1336 | 0.0001277 | 0.0009321 | 0.003767 | 0.01142 | 1.858e-05 |
| 32 | 0.03125 | 0.01125 | 0.03365 | 3.167e-05 | 0.0003807 | 0.0009278 | 0.002879 | 9.245e-06 |
| 64 | 0.01562 | 0.002788 | 0.008416 | 7.876e-06 | 0.0001666 | 0.0002291 | 0.0007199 | 4.59e-06 |

Observed order 2.012 (T_L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |

## V-MMS-07f — manufactured solutions on a moving meridian section: a reacting solid whose columns run along the radius

### Quantities of interest (n = 64 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at 5 s | 0.001805 | 0 | 0.001805 | 0.3294 | yes | 3× the larger; observed 0.1098 and 0.1098 K (n = 8, temperature and enthalpy forms) |
| L∞ cell-temperature error at 5 s | 0.006107 | 0 | 0.006107 | 1.022 | yes | 3× the larger; observed 0.3408 and 0.3408 K (n = 8, temperature and enthalpy forms) |
| L² relative error of the solid's concentration | 9.044e-06 | 0 | 9.044e-06 | 0.001532 | yes | 3× the larger; observed 0.0005107 and 0.0005107 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the solid's concentration | 4.942e-05 | 0 | 4.942e-05 | 0.00336 | yes | 3× the larger; observed 0.00112 and 0.00112 (n = 8, temperature and enthalpy forms) |
| L² relative error of the gas's concentration | 0.0001663 | 0 | 0.0001663 | 0.03033 | yes | 3× the larger; observed 0.01011 and 0.01011 (n = 8, temperature and enthalpy forms) |
| L∞ relative error of the gas's concentration | 0.0008059 | 0 | 0.0008059 | 0.1202 | yes | 3× the larger; observed 0.04007 and 0.04007 (n = 8, temperature and enthalpy forms) |
| largest distance of a node from its exact trajectory | 2.066e-07 | 0 | 2.066e-07 | Inf | yes | observed 1.329e-5 and 1.329e-5 m (n = 8); reported, not asserted |

![V-MMS-07f edge_error](assets/V-MMS-07f/V-MMS-07f_edge_error.png)

![V-MMS-07f convergence](assets/V-MMS-07f/V-MMS-07f_convergence.png)

### Convergence

| cells a side | h | T_L2 | T_Linf | solid_L2 | solid_Linf | gas_L2 | gas_Linf | node |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.1098 | 0.3408 | 0.0005107 | 0.00112 | 0.01011 | 0.04007 | 1.329e-05 |
| 16 | 0.0625 | 0.02832 | 0.08922 | 0.0001392 | 0.0004832 | 0.002607 | 0.01144 | 3.202e-06 |
| 32 | 0.03125 | 0.00718 | 0.02372 | 3.584e-05 | 0.0001662 | 0.0006614 | 0.0031 | 8.212e-07 |
| 64 | 0.01562 | 0.001805 | 0.006107 | 9.044e-06 | 4.942e-05 | 0.0001663 | 0.0008059 | 2.066e-07 |

Observed order 1.976 (T_L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |

## V-MMS-07g — manufactured solutions on a moving meridian section: the order in time

### Quantities of interest (n = 8 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| order in time of the temperature, 1/4 → 1/8 s | 4.985 | 5 | 0.01497 | 0.5 | yes | observed 4.985 and 5.062 (temperature and enthalpy forms) |
| order in time of the temperature, 1/8 → 1/16 s | 4.993 | 5 | 0.007248 | 0.5 | yes | observed 4.993 and 5.050 (temperature and enthalpy forms) |
| order in time of the first solid's concentration, 1/4 → 1/8 s | 5.032 | 5 | 0.03222 | Inf | yes | observed 5.032 and 5.032 (temperature and enthalpy forms); reported, not asserted |
| order in time of the first solid's concentration, 1/8 → 1/16 s | 5.034 | 5 | 0.03389 | Inf | yes | observed 5.034 and 5.034 (temperature and enthalpy forms); reported, not asserted |
| order in time of the second solid's concentration, 1/4 → 1/8 s | 5.029 | 5 | 0.02865 | Inf | yes | observed 5.029 and 5.029 (temperature and enthalpy forms); reported, not asserted |
| order in time of the second solid's concentration, 1/8 → 1/16 s | 5.003 | 5 | 0.00315 | Inf | yes | observed 5.003 and 4.999 (temperature and enthalpy forms); reported, not asserted |
| largest cell-temperature difference, 1/16 s against 1/64 s | 1.021e-10 | 0 | 1.021e-10 | Inf | yes | observed 1.02e-10 and 9.4e-11 K; reported, not asserted |

![V-MMS-07g step_sweep](assets/V-MMS-07g/V-MMS-07g_step_sweep.png)

![V-MMS-07g step_sweep_error](assets/V-MMS-07g/V-MMS-07g_step_sweep_error.png)

![V-MMS-07g step_sweep_concentrations](assets/V-MMS-07g/V-MMS-07g_step_sweep_concentrations.png)

![V-MMS-07g step_sweep_concentrations_error](assets/V-MMS-07g/V-MMS-07g_step_sweep_concentrations_error.png)

![V-MMS-07g param_dt](assets/V-MMS-07g/V-MMS-07g_param_dt.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |

## V-MMS-07h — manufactured solutions on a moving meridian section: a uniform reacting state stays uniform

### Quantities of interest (n = 6 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| largest spread of the temperature over the cells, columns along the height | 9.55e-12 | 0 | 9.55e-12 | 1e-10 | yes | every accepted step; observed 9.5e-12 and 1.1e-11 K |
| largest spread of the wood over the cells, columns along the height | 7.554e-14 | 0 | 7.554e-14 | 1e-12 | yes | every accepted step; observed 7.6e-14 and 8.3e-14 |
| largest spread of the char over the cells, columns along the height | 2.484e-14 | 0 | 2.484e-14 | 1e-12 | yes | every accepted step; observed 2.5e-14 and 2.5e-14 |
| largest spread of the gas over the cells, columns along the height | 1.155e-13 | 0 | 1.155e-13 | 1e-12 | yes | every accepted step; observed 1.2e-13 and 1.2e-13 |
| largest spread of V/V₀ over the cells, columns along the height | 3.209e-14 | 0 | 3.209e-14 | Inf | yes | observed 3.2e-14 and 3.4e-14; reported, not asserted |
| volume left at 60 s, columns along the height | 0.5 | 0.5 | 1.962e-05 | Inf | yes | V/V₀, half where the wood is spent; reported, not asserted |
| largest spread of the temperature over the cells, columns along the radius | 1.455e-11 | 0 | 1.455e-11 | 1e-10 | yes | every accepted step; observed 1.5e-11 and 8.3e-12 K |
| largest spread of the wood over the cells, columns along the radius | 1.118e-13 | 0 | 1.118e-13 | 1e-12 | yes | every accepted step; observed 1.1e-13 and 5.7e-14 |
| largest spread of the char over the cells, columns along the radius | 3.436e-14 | 0 | 3.436e-14 | 1e-12 | yes | every accepted step; observed 3.4e-14 and 2.3e-14 |
| largest spread of the gas over the cells, columns along the radius | 1.61e-13 | 0 | 1.61e-13 | 1e-12 | yes | every accepted step; observed 1.6e-13 and 1.0e-13 |
| largest spread of V/V₀ over the cells, columns along the radius | 3.83e-14 | 0 | 3.83e-14 | Inf | yes | observed 3.8e-14 and 3.3e-14; reported, not asserted |
| volume left at 60 s, columns along the radius | 0.5 | 0.5 | 1.963e-05 | Inf | yes | V/V₀, half where the wood is spent; reported, not asserted |

![V-MMS-07h spread_history_axial](assets/V-MMS-07h/V-MMS-07h_spread_history_axial.png)

![V-MMS-07h spread_history_radial](assets/V-MMS-07h/V-MMS-07h_spread_history_radial.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-7 |
| reltol | 1.0e-7 |
