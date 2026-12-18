# V-HC-08 — finite cylinder cooled on its side and ends, r–z

**Tags:** `heat_conduction`, `convective_bc`, `two_dimensional`, `axisymmetric`

**References:**

- Carslaw & Jaeger (1959) §3.11 (slab) and ch. VII (cylinder) eigenfunction series; the finite cylinder's solution is their product

## Problem statement

A solid cylinder of radius R = 0.02 m and height 2H = 0.04 m of a conductor
(k = 0.5 W/(m·K), ρ = 1000 kg/m³, c = 1000 J/(kg·K): α = 5·10⁻⁷ m²/s),
uniformly at Tᵢ = 400 K, cools to T∞ = 300 K by convection through its side
r = R, h_r = 50 W/(m²·K), and through its ends z = ±H under the member's
condition:

    member   ends z = ±H                     Bi_r = h_r R/k   Bi_z = h_z H/k
    a        convective, h_z = 100 W/(m²·K)   2                4
    b        held at T∞                       2                ∞

The solve takes the upper half: the meridian section [0, R] × [0, H]
revolved about the axis (r–z coordinates, the full turn), n × n uniform
rectangles, fixed; the mid-plane z = 0 is a symmetry plane and the axis
takes no condition. The operator (1/r) ∂_r(r ∂_r T) + ∂²T/∂z² and the
conditions separate, so the exact temperature is the product of the slab
series in z (exact/slab_series.jl; for the held end the eigenvalues
(2n − 1)π/2) and the cylinder series in r (exact/cylinder_series.jl):

  (T − T∞)/(Tᵢ − T∞) = θ(z/H, α t/H²) · Θ(r/R, α t/R²)

with 80 roots each; Fo = α t/R² = 0.2 at 160 s. A held end meets the uniform
start with a jump: member b's largest error at 40 s lies on the axis inside
the held end's thermal layer, and falls at order 2 as the rest.

Compared at 40, 80 and 160 s: the cell temperatures against the exact field
at the cells' centroids in the meridian section, the L² norm weighted by
the cells' volumes of revolution, and the largest error; the mean
temperature of the cells on the axis (the solution's series on the axis,
whose faces have no area: the plain mean of those cells' temperatures)
against the mean of the exact field at their centroids, at r = Δr/2; and the
heat flowing in through the side, its mean net flux times its area, against

  Q = 2π k (Tᵢ − T∞) H ∂Θ/∂r̃(1) ⟨θ⟩

with ⟨θ⟩ the slab factor's mean over [0, H]. The expected spatial order is
2 in both norms at every time, for both members: each pair of the ladder
within 0.1 of it. The two scalar quantities are held to tolerances and not
to an order.

## V-HC-08a — finite cylinder cooled on its side and ends, r–z

_The largest error of member a lies next to the convective end at 40 s, in the axis cell on the mid-plane at 80 s and inside at 160 s; of member b on the axis below the held end at 40 s and inside later._

### Quantities of interest (n = 64 cells along r and along z (the meridian section is n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error, t = 40 s | 0.004397 | 0 | 0.004397 | 0.8424 | yes | 3× observed 0.2808 K (n = 8) |
| L∞ cell-temperature error, t = 40 s | 0.008383 | 0 | 0.008383 | 1.612 | yes | 3× observed 0.5372 K (n = 8) |
| mean temperature of the axis cells, t = 40 s | 388.1 | 388.1 | 0.0003885 | 0.08073 | yes | the exact field at the cells' centroids; 3× observed 0.02691 K (n = 8) |
| heat flow in through the side, t = 40 s (relative) | -6.801 | -6.801 | 3.47e-06 | 6.087e-05 | yes | net flux × area, full turn; 3× observed 2.029e-5 (n = 8) |
| L² cell-temperature error, t = 80 s | 0.003062 | 0 | 0.003062 | 0.5901 | yes | 3× observed 0.1967 K (n = 8) |
| L∞ cell-temperature error, t = 80 s | 0.006717 | 0 | 0.006717 | 1.238 | yes | 3× observed 0.4126 K (n = 8) |
| mean temperature of the axis cells, t = 80 s | 376.9 | 376.9 | 0.002071 | 0.3765 | yes | the exact field at the cells' centroids; 3× observed 0.1255 K (n = 8) |
| heat flow in through the side, t = 80 s (relative) | -5.048 | -5.048 | 3.416e-05 | 0.006357 | yes | net flux × area, full turn; 3× observed 0.002119 (n = 8) |
| L² cell-temperature error, t = 160 s | 0.001574 | 0 | 0.001574 | 0.3048 | yes | 3× observed 0.1016 K (n = 8) |
| L∞ cell-temperature error, t = 160 s | 0.002265 | 0 | 0.002265 | 0.4329 | yes | 3× observed 0.1443 K (n = 8) |
| mean temperature of the axis cells, t = 160 s | 353.4 | 353.4 | 0.0006768 | 0.1265 | yes | the exact field at the cells' centroids; 3× observed 0.04218 K (n = 8) |
| heat flow in through the side, t = 160 s (relative) | -3.142 | -3.142 | 4.645e-05 | 0.008907 | yes | net flux × area, full turn; 3× observed 0.002969 (n = 8) |

![V-HC-08a midplane_profiles](assets/V-HC-08a/V-HC-08a_midplane_profiles.png)

![V-HC-08a midplane_profiles_error](assets/V-HC-08a/V-HC-08a_midplane_profiles_error.png)

![V-HC-08a axis_profiles](assets/V-HC-08a/V-HC-08a_axis_profiles.png)

![V-HC-08a axis_profiles_error](assets/V-HC-08a/V-HC-08a_axis_profiles_error.png)

![V-HC-08a side_heat_flow](assets/V-HC-08a/V-HC-08a_side_heat_flow.png)

![V-HC-08a side_heat_flow_error](assets/V-HC-08a/V-HC-08a_side_heat_flow_error.png)

![V-HC-08a convergence](assets/V-HC-08a/V-HC-08a_convergence.png)

### Convergence

| cells along r and along z (the meridian section is n × n) | h | wall (s) | L2_40s | Linf_40s | L2_80s | Linf_80s | L2_160s | Linf_160s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.005153 | 0.2808 | 0.5372 | 0.1967 | 0.4126 | 0.1016 | 0.1443 |
| 16 | 0.0625 | 0.01868 | 0.07033 | 0.1333 | 0.04904 | 0.1064 | 0.02524 | 0.03622 |
| 32 | 0.03125 | 0.08459 | 0.01759 | 0.03353 | 0.01225 | 0.02682 | 0.0063 | 0.00906 |
| 64 | 0.01562 | 0.5475 | 0.004397 | 0.008383 | 0.003062 | 0.006717 | 0.001574 | 0.002265 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.999 (L2_40s), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-8 |
| reltol | 1.0e-8 |

## V-HC-08b — finite cylinder cooled on its side, ends held, r–z

_The largest error of member a lies next to the convective end at 40 s, in the axis cell on the mid-plane at 80 s and inside at 160 s; of member b on the axis below the held end at 40 s and inside later._

### Quantities of interest (n = 64 cells along r and along z (the meridian section is n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error, t = 40 s | 0.007399 | 0 | 0.007399 | 1.474 | yes | 3× observed 0.4913 K (n = 8) |
| L∞ cell-temperature error, t = 40 s | 0.01462 | 0 | 0.01462 | 2.859 | yes | 3× observed 0.9531 K (n = 8) |
| mean temperature of the axis cells, t = 40 s | 374.6 | 374.6 | 0.003526 | 0.72 | yes | the exact field at the cells' centroids; 3× observed 0.24 K (n = 8) |
| heat flow in through the side, t = 40 s (relative) | -5.759 | -5.758 | 6.834e-05 | 0.01317 | yes | net flux × area, full turn; 3× observed 0.00439 (n = 8) |
| L² cell-temperature error, t = 80 s | 0.003829 | 0 | 0.003829 | 0.7509 | yes | 3× observed 0.2503 K (n = 8) |
| L∞ cell-temperature error, t = 80 s | 0.006355 | 0 | 0.006355 | 1.232 | yes | 3× observed 0.4108 K (n = 8) |
| mean temperature of the axis cells, t = 80 s | 361.7 | 361.7 | 0.0005236 | 0.1303 | yes | the exact field at the cells' centroids; 3× observed 0.04344 K (n = 8) |
| heat flow in through the side, t = 80 s (relative) | -4.049 | -4.049 | 7.927e-05 | 0.01527 | yes | net flux × area, full turn; 3× observed 0.005089 (n = 8) |
| L² cell-temperature error, t = 160 s | 0.002023 | 0 | 0.002023 | 0.3906 | yes | 3× observed 0.1302 K (n = 8) |
| L∞ cell-temperature error, t = 160 s | 0.002677 | 0 | 0.002677 | 0.5157 | yes | 3× observed 0.1719 K (n = 8) |
| mean temperature of the axis cells, t = 160 s | 339.2 | 339.2 | 0.001667 | 0.3201 | yes | the exact field at the cells' centroids; 3× observed 0.1067 K (n = 8) |
| heat flow in through the side, t = 160 s (relative) | -2.307 | -2.307 | 8.502e-05 | 0.0164 | yes | net flux × area, full turn; 3× observed 0.005468 (n = 8) |

![V-HC-08b midplane_profiles](assets/V-HC-08b/V-HC-08b_midplane_profiles.png)

![V-HC-08b midplane_profiles_error](assets/V-HC-08b/V-HC-08b_midplane_profiles_error.png)

![V-HC-08b axis_profiles](assets/V-HC-08b/V-HC-08b_axis_profiles.png)

![V-HC-08b axis_profiles_error](assets/V-HC-08b/V-HC-08b_axis_profiles_error.png)

![V-HC-08b side_heat_flow](assets/V-HC-08b/V-HC-08b_side_heat_flow.png)

![V-HC-08b side_heat_flow_error](assets/V-HC-08b/V-HC-08b_side_heat_flow_error.png)

![V-HC-08b convergence](assets/V-HC-08b/V-HC-08b_convergence.png)

### Convergence

| cells along r and along z (the meridian section is n × n) | h | wall (s) | L2_40s | Linf_40s | L2_80s | Linf_80s | L2_160s | Linf_160s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.005283 | 0.4913 | 0.9531 | 0.2503 | 0.4108 | 0.1302 | 0.1719 |
| 16 | 0.0625 | 0.02043 | 0.1194 | 0.2349 | 0.06158 | 0.1021 | 0.03241 | 0.0428 |
| 32 | 0.03125 | 0.1036 | 0.02965 | 0.05855 | 0.01533 | 0.02545 | 0.008093 | 0.01071 |
| 64 | 0.01562 | 0.7437 | 0.007399 | 0.01462 | 0.003829 | 0.006355 | 0.002023 | 0.002677 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 2.017 (L2_40s), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-8 |
| reltol | 1.0e-8 |
