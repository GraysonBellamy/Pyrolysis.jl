# V-GT-03 — pure-gas integrated transport (lumped + Darcy, forward)

**Tags:** `gas_transport`, `analytical`, `interface`

**References:**

- integrated pressure potential ΛP + κP²/(2μ)

## Problem statement

Pure-gas slab: integrate (Λ + κ P/μ) dP = -n RT dz in each layer.
A quadratic potential gives the profile and a scalar monotone interface
equation fixes the transmitted flux. All reference coefficients are built
from the original material inputs inside 256-bit arithmetic.

## V-GT-03 — pure-gas integrated transport (lumped + Darcy, forward)

### Quantities of interest (n = 160)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| continuum pressure profile | 8.731e-16 | — | 8.731e-16 | 0.01 | yes |  |
| integrated continuum species flux | 0.01714 | 0.01714 | 7.994e-15 | 0.015 | yes |  |
| steady signed boundary balance | -5.371e-15 | — | 3.134e-13 | 1e-07 | yes |  |
| isothermal invariant | 0 | — | 0 | 1e-08 | yes |  |

![V-GT-03 pressure](assets/V-GT-03/V-GT-03_pressure.png)

![V-GT-03 pressure_error](assets/V-GT-03/V-GT-03_pressure_error.png)

![V-GT-03 convergence](assets/V-GT-03/V-GT-03_convergence.png)

### Convergence

| n_cells | h | wall (s) | pressure |
| --- | --- | --- | --- |
| 20 | 0.05 | 0.001503 | 2.91e-16 |
| 40 | 0.025 | 0.002286 | 5.821e-16 |
| 80 | 0.0125 | 0.003813 | 8.731e-16 |
| 160 | 0.00625 | 0.006634 | 8.731e-16 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

No order: the discretization reproduces the reference, and every error of the assert-mode ladder is at most 1.0e-13.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-10 |
| abstol | 1.0e-12 |
| pressure_tolerance | 0.0001 |

## V-GT-03b — pure-gas integrated transport (wall-only / Darcy-only layers, forward)

### Quantities of interest (n = 160)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| continuum pressure profile | 8.731e-16 | — | 8.731e-16 | 0.01 | yes |  |
| integrated continuum species flux | 0.005331 | 0.005331 | 1.044e-14 | 0.015 | yes |  |
| steady signed boundary balance | 1.752e-16 | — | 3.287e-14 | 1e-07 | yes |  |
| isothermal invariant | 0 | — | 0 | 1e-08 | yes |  |

![V-GT-03b pressure](assets/V-GT-03b/V-GT-03b_pressure.png)

![V-GT-03b pressure_error](assets/V-GT-03b/V-GT-03b_pressure_error.png)

![V-GT-03b convergence](assets/V-GT-03b/V-GT-03b_convergence.png)

### Convergence

| n_cells | h | wall (s) | pressure |
| --- | --- | --- | --- |
| 20 | 0.05 | 0.001515 | 2.91e-16 |
| 40 | 0.025 | 0.002135 | 5.821e-16 |
| 80 | 0.0125 | 0.003449 | 5.821e-16 |
| 160 | 0.00625 | 0.006381 | 8.731e-16 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

No order: the discretization reproduces the reference, and every error of the assert-mode ladder is at most 1.0e-13.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-10 |
| abstol | 1.0e-12 |
| pressure_tolerance | 0.0001 |

## V-GT-03c — pure-gas integrated transport (Knudsen + viscous, forward)

### Quantities of interest (n = 160)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| continuum pressure profile | 5.821e-16 | — | 5.821e-16 | 0.01 | yes |  |
| integrated continuum species flux | 0.03267 | 0.03267 | 2.487e-14 | 0.015 | yes |  |
| steady signed boundary balance | 5.065e-16 | — | 1.55e-14 | 1e-07 | yes |  |
| isothermal invariant | 0 | — | 0 | 1e-08 | yes |  |

![V-GT-03c pressure](assets/V-GT-03c/V-GT-03c_pressure.png)

![V-GT-03c pressure_error](assets/V-GT-03c/V-GT-03c_pressure_error.png)

![V-GT-03c convergence](assets/V-GT-03c/V-GT-03c_convergence.png)

### Convergence

| n_cells | h | wall (s) | pressure |
| --- | --- | --- | --- |
| 20 | 0.05 | 0.00158 | 5.821e-16 |
| 40 | 0.025 | 0.00243 | 8.731e-16 |
| 80 | 0.0125 | 0.003951 | 5.821e-16 |
| 160 | 0.00625 | 0.006988 | 5.821e-16 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

No order: the discretization reproduces the reference, and every error of the assert-mode ladder is at most 1.0e-13.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-10 |
| abstol | 1.0e-12 |
| pressure_tolerance | 0.0001 |

## V-GT-03d — pure-gas integrated transport (wall-only / Darcy-only layers, reverse)

### Quantities of interest (n = 160)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| continuum pressure profile | 8.731e-16 | — | 8.731e-16 | 0.01 | yes |  |
| integrated continuum species flux | -0.005969 | -0.005969 | 6.684e-14 | 0.015 | yes |  |
| steady signed boundary balance | 7.537e-16 | — | 1.263e-13 | 1e-07 | yes |  |
| isothermal invariant | 0 | — | 0 | 1e-08 | yes |  |

![V-GT-03d pressure](assets/V-GT-03d/V-GT-03d_pressure.png)

![V-GT-03d pressure_error](assets/V-GT-03d/V-GT-03d_pressure_error.png)

![V-GT-03d convergence](assets/V-GT-03d/V-GT-03d_convergence.png)

### Convergence

| n_cells | h | wall (s) | pressure |
| --- | --- | --- | --- |
| 20 | 0.05 | 0.001448 | 5.821e-16 |
| 40 | 0.025 | 0.002214 | 5.821e-16 |
| 80 | 0.0125 | 0.00367 | 5.821e-16 |
| 160 | 0.00625 | 0.006609 | 8.731e-16 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

No order: the discretization reproduces the reference, and every error of the assert-mode ladder is at most 1.0e-13.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-10 |
| abstol | 1.0e-12 |
| pressure_tolerance | 0.0001 |
