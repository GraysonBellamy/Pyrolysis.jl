# V-HC-13 — per-axis conductivity under a turned frame on a box of distorted hexahedra (steady)

**Tags:** `heat_conduction`, `three_dimensional`, `per_axis`, `orientation`, `steady`

**References:**

- a K-harmonic cubic: T₀ + ΔT u(S x/L) with S K Sᵀ = I and Δu = 0 (closed form)

## Problem statement

hexahedra (steady)

One inert solid (ρ = c = 1000 in SI units) whose conductivity is given per
material axis, k = (0.8, 0.2, 0.5) W/(m·K), fills the box [0, L]³,
L = 0.05 m, under the uniform frame Q = R_y R_z with

    R_z = [0.8 −0.6 0; 0.6 0.8 0; 0 0 1],   R_y = [0.6 0 −0.8; 0 1 0; 0.8 0 0.6],

whose axes (0.48, 0.6, 0.64), (−0.36, 0.8, −0.48) and (−0.8, 0, 0.6) lie
along no coordinate direction, so K = Q diag(k) Qᵀ is full. With
S = diag(k)^(−1/2) Qᵀ and ξ = S x/L, S K Sᵀ = I and

    T = T₀ + ΔT u(ξ),   u = ξ₁ξ₂ξ₃ + ξ₁³ − 3ξ₁ξ₂² + ξ₁² − ξ₃²,

T₀ = 400 K, ΔT = 5 K, satisfies ∇·(K∇T) = (ΔT/L²) Δ_ξ u = 0: a K-harmonic
cubic, spanning 354.3 to 453.7 K over the box. The mesh is the n × n × n box
mesh of the cube, every node moved by

    x ↦ x + 0.05 L sin(πx/L) sin(πy/L) sin(πz/L) (1, −0.5, 0.75),

which is zero on the six sides, so they stay planar while the cells inside
are neither parallelepipeds nor orthogonal to the lines joining their
centroids; the mesh is fixed. All six sides are held at the exact field,
given at each face centre (AtFace).

The answer is the discretization's steady state, found without integrating
in time: two Newton steps on the energy rows from the exact field at the
centroids (the problem is linear, so the second step leaves round-off).
Compared at the centroids: the L² (volume-weighted) and L∞ errors against
the exact field, and the energy rows' residual after the steps relative to
the residual at the start (at most 10⁻¹⁰ on every rung). The expected order
is 2 in both norms. The largest error sits in a cell beside a held side,
and the L∞ rate rises with refinement: the L² rate is held on 8 → 16 and
16 → 32 cells a side, the L∞ rate on 16 → 32 only; the pairs from 4, and
the L∞ pair 8 → 16 (where an isotropic solid on the same mesh is as slow),
are reported. 4 cells a side is the CI rung, held to tolerances.

### Quantities of interest (n = 32 cells a side (the box has n³ hexahedra))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error of the steady state | 0.007048 | 0 | 0.007048 | 1.149 | yes | 3× observed 0.3831 K (n = 4, both energy forms) |
| L∞ cell-temperature error of the steady state | 0.02683 | 0 | 0.02683 | 3.114 | yes | 3× observed 1.038 K (n = 4, both energy forms) |
| steady state's energy-row residual / the start's | 6.433e-12 | 0 | 6.433e-12 | 1e-10 | yes | criterion; observed 7.4e-14 and 8.9e-14 (n = 4, temperature and enthalpy forms) |

![V-HC-13 convergence](assets/V-HC-13/V-HC-13_convergence.png)

### Convergence

| cells a side (the box has n³ hexahedra) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 4 | 0.25 | 0.02131 | 0.3831 | 1.038 |
| 8 | 0.125 | 0.1702 | 0.1071 | 0.3531 |
| 16 | 0.0625 | 1.766 | 0.02791 | 0.1012 |
| 32 | 0.03125 | 22.57 | 0.007048 | 0.02683 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.923 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
