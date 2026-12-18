# V-HC-12 — hollow cylinder with different radial and axial conductivities, r–z (steady)

**Tags:** `heat_conduction`, `convective_bc`, `two_dimensional`, `axisymmetric`, `per_axis`, `orientation`, `steady`

**References:**

- separation of variables: the slab eigenvalues in z and the modified Bessel functions I₀, K₀ in r (exact/hollow_cylinder_series.jl, self-tested)

## Problem statement

A wood-like solid (ρ = 500 kg/m³, c = 1500 J/(kg·K)) whose conductivity is
given per material axis, k = (0.8, 0.2, 0.15) W/(m·K) along its
longitudinal, radial and tangential axes, fills the hollow cylinder
a = 0.01 m ≤ r ≤ b = 0.03 m, 0 ≤ z ≤ H = 0.02 m. Its grain runs along the
cylinder's axis and its radial axis along r (grain_along(2; radial = 1)), so
k_z = 0.8 and k_r = 0.2 W/(m·K): the axial conductivity is four times the
radial one, and the azimuth is the tangential axis. The mesh is the
meridian section [a, b] × [0, H] revolved over the full turn, n × n uniform
rectangles, fixed.

The inner wall r = a is held at T∞ + ΔT cos λ₁z, T∞ = 300 K, ΔT = 200 K,
given at each face centre; the outer wall r = b convects to T∞ with
h_r = 40 W/(m²·K) and the end z = H with h_z = 60 W/(m²·K); the end z = 0
is a symmetry plane. With ζ₁ the first root of ζ tan ζ = h_z H/k_z = 1.5,
λ₁ = ζ₁/H and μ₁ = λ₁ √(k_z/k_r), the steady temperature is the first term
of the series of exact/hollow_cylinder_series.jl (weights c = (1, 0)),

  T = T∞ + ΔT R₁(r) cos(λ₁ z),
  R₁ = α₁ I₀(μ₁ r) + β₁ K₀(μ₁ r),   R₁(a) = 1,   −k_r R₁′(b) = h_r R₁(b).

The inner wall's profile is that one mode, so the solution is analytic and
every corner is compatible. The heat leaving through the outer wall is
Θ b h_r ΔT R₁(b) sin(λ₁ H)/λ₁, through the end Θ h_z ΔT cos(λ₁ H) ∫ r R₁ dr
over [a, b], and their sum enters through the inner wall (Θ = 2π).

The solve starts from the exact field at the centroids and runs to 3000 s.
The slowest mode of the operator decays in about 140 s (radially as a slab
of width b − a held on one side with Bi = 4, axially as one with Bi = 1.5),
so at 3000 s what is left of the start is the integrator's tolerance.
Beside each solve, two Newton steps on the energy rows from the exact field
give the discrete steady state T_ss, and the steadiness

  s = ‖T(3000 s) − T_ss‖ / ‖T_ss − T_exact‖

(the volume-weighted L² norm at the centroids) must stay below 10⁻³ on
every rung. The cell temperatures are compared with the exact field at the
centroids of the meridian section, the L² norm weighted by the cells'
volumes of revolution, and the largest error; the heat flows through the
outer wall, the end and the inner wall, each the mean net flux times the
area at 3000 s, with the closed forms (relative errors). The expected
spatial order is 2 in both norms from 16 cells a side on; 8 cells a side
is the CI rung, held to tolerances, and the CI spot check is the L² rate
from 16 to 32.

### Quantities of interest (n = 64 cells a side (the meridian section is n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at 3000 s | 0.01561 | 0 | 0.01561 | 2.906 | yes | 3× observed 0.9687 K (n = 8, both energy forms) |
| L∞ cell-temperature error at 3000 s | 0.05707 | 0 | 0.05707 | 8.787 | yes | 3× observed 2.929 K (n = 8, both energy forms) |
| heat flow out through the outer wall at 3000 s, relative error | 1.505 | 1.505 | 6.873e-05 | 0.01279 | yes | W, net flux × area over the full turn; 3× observed 0.004262 (n = 8, both energy forms) |
| heat flow out through the end z = H at 3000 s, relative error | 4.568 | 4.569 | 0.0002735 | 0.0513 | yes | W, net flux × area over the full turn; 3× observed 0.0171 (n = 8, both energy forms) |
| heat flow in through the inner wall at 3000 s, relative error | 6.073 | 6.074 | 0.0002228 | 0.04176 | yes | W, net flux × area over the full turn; 3× observed 0.01392 (n = 8, both energy forms) |
| steadiness ‖T(3000 s) − T_ss‖ / ‖T_ss − T_exact‖ | 3.148e-10 | 0 | 3.148e-10 | 0.001 | yes | criterion; observed 1.2e-9 and 1.2e-9 (n = 8, temperature and enthalpy forms) |
| steady state's energy-row residual / the start's | 4.701e-12 | 0 | 4.701e-12 | 1e-08 | yes | criterion; observed 6.5e-14 and 1.9e-13 (n = 8, temperature and enthalpy forms) |

![V-HC-12 convergence](assets/V-HC-12/V-HC-12_convergence.png)

### Convergence

| cells a side (the meridian section is n × n) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.007534 | 0.9687 | 2.929 |
| 16 | 0.0625 | 0.02359 | 0.248 | 0.8338 |
| 32 | 0.03125 | 0.08566 | 0.06236 | 0.2216 |
| 64 | 0.01562 | 0.4528 | 0.01561 | 0.05707 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.986 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-10 |
| reltol | 1.0e-8 |
