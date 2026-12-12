# V-MMS-06 — per-axis conductivity under a turned frame on a distorted mesh, integrated to steady state

**Tags:** `mms`, `heat_conduction`, `two_dimensional`, `per_axis`, `orientation`

**References:**

- Roache, Verification and Validation in Computational Science (MMS methodology)
- exact/planar_mms.jl (the field, the source and the distortion, self-tested)

## Problem statement

The manufactured temperature T = 300 + 100 sin(πx₁) sin(πx₂) K on the unit
square (exact/planar_mms.jl), held at 300 K on the four sides, under the
conductivity k K with K = R diag(4, 1) Rᵀ, R the rotation by 30°, and
ρ = c = k = 1000 in SI units: the material's conductivity is
PerAxis(4k, k, k), its first axis at 30° in the plane, its second across it
and its third the unresolved direction. The source −∇·(kK∇T)/(ρc),
evaluated at the cell centroids, makes it steady. The mesh is the n × n box
mesh of the square moved by a smooth distortion that keeps the outline, so
the faces are neither axis-aligned nor orthogonal to the lines joining the
centroids, and the cross part of the flux enters every face.

The solve starts from the manufactured field at the centroids and runs to
1000 s, so the error grows from zero to the discretization's steady error.
The slowest mode of the operator decays in 20 to 51 s (its eigenvalue lies
between 2π² λ_min(K) and π² tr K, times the diffusivity 10⁻³ m²/s), so at
1000 s what is left of the start is the integrator's tolerance. Beside each
solve, two Newton steps on the energy rows give the discrete steady state
T_ss, and the steadiness

  s = ‖T(1000 s) − T_ss‖ / ‖T_ss − T_exact‖

(the volume-weighted L² norm at the centroids) must stay below 10⁻³ on
every resolution, which keeps the transient out of the measured order. The
expected spatial order of the L² error is 2, every pair of the ladder within
0.1 of it; the largest error reaches order 2 once the mesh resolves the
distortion, and is asserted at the finest pair of the ladder only.

### Quantities of interest (n = 64 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at 1000 s | 0.0223 | 0 | 0.0223 | 0.2655 | yes | 3× observed 8.849e-2 K (n = 32, both energy forms) |
| L∞ cell-temperature error at 1000 s | 0.05112 | 0 | 0.05112 | 0.5991 | yes | 3× observed 0.1997 K (n = 32, both energy forms) |
| steadiness ‖T(1000 s) − T_ss‖ / ‖T_ss − T_exact‖ | 3.105e-12 | 0 | 3.105e-12 | 0.001 | yes | criterion; observed 1.1e-12 and 5.1e-13 (n = 32, temperature and enthalpy forms) |
| steady state's energy-row residual / largest source row | 5.066e-13 | 0 | 5.066e-13 | 1e-08 | yes | criterion; observed 1.2e-13 and 1.5e-13 (n = 32, temperature and enthalpy forms) |

![V-MMS-06 error_history](assets/V-MMS-06/V-MMS-06_error_history.png)

![V-MMS-06 error_history_error](assets/V-MMS-06/V-MMS-06_error_history_error.png)

![V-MMS-06 diagonal_error](assets/V-MMS-06/V-MMS-06_diagonal_error.png)

![V-MMS-06 convergence](assets/V-MMS-06/V-MMS-06_convergence.png)

### Convergence

| cells a side | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.01799 | 1.316 | 2.382 |
| 16 | 0.0625 | 0.07858 | 0.3458 | 0.7314 |
| 32 | 0.03125 | 0.3643 | 0.08849 | 0.1996 |
| 64 | 0.01562 | 1.887 | 0.0223 | 0.05112 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.962 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-10 |
| reltol | 1.0e-8 |
