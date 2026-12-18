# V-HC-09 — annulus on a polar mesh, both circles held at a harmonic field (steady)

**Tags:** `heat_conduction`, `two_dimensional`, `polar_mesh`, `steady`

**References:**

- ln r and r² cos 2θ are harmonic: the steady field is a closed form

## Problem statement

A conductor (k = 0.5 W/(m·K), ρ = c = 1000 in SI units: α = 5·10⁻⁷ m²/s)
fills the annulus r_i ≤ r ≤ r_o = 0.05 m in planar coordinates, 1 m deep.
The mesh is annulus_mesh(r, 6n): n rings of n_θ = 6n quadrilaterals whose
sides are straight chords, so a cell's centre is the planar centroid of its
trapezoid and the mesh's area falls short of the annulus's by the relative
(n_θ/2) sin(2π/n_θ)/π − 1. The radial nodes of every member follow one
rule: with r_t = max(r_i, 0.2 r_o), the first n ÷ 4 rings are uniform in
ln r from r_i to r_t and the others uniform from r_t to r_o; where
r_i ≥ 0.2 r_o all n rings are uniform. A small hole's term in the field
varies on the scale of the hole, the rest on the scale of r_o. A held
temperature is given at each face centre (AtFace), a chord's midpoint,
inside the circle.

V-HC-09a, steady: r_i = 0.2 r_o, both circles held at the harmonic field

    T = 300 + 50 ln(r/r_i)/ln(r_o/r_i) + 50 (r/r_o)² cos 2θ   [K]

from a uniform 325 K, integrated to t_end = 5 (r_o − r_i)²/α. Compared at
the cell centroids at t_end: the L² (volume-weighted) and L∞ errors, the
steadiness max |T(t_end) − T(0.8 t_end)| (below 10⁻⁶ K), and the mesh's
area, whose relative error is the chords' closed form within 10⁻¹².

V-HC-09b to e, the insulated hole: the solid disc's field

    T_disc = 300 + 50 (r/r_o)^p cos pθ

held on the outer circle, the inner circle insulated (no condition), from a
uniform 300 K to t_end = 5 (r_o − r_i)²/α:

    member   p   r_i/r_o   radial nodes
    b        1   0.05      n/4 rings uniform in ln r to 0.2 r_o
    c        1   0.2       uniform
    d        2   0.05      n/4 rings uniform in ln r to 0.2 r_o
    e        2   0.2       uniform

The annulus with an insulated hole has its own harmonic field,

    T = 300 + 50 [(r/r_o)^p + ε (r_o/r)^p] cos pθ / (1 + ε),   ε = (r_i/r_o)^(2p),

against which the L² and L∞ errors and the steadiness are compared as in a.
What the insulated hole leaves against the solid disc is the difference of
the two fields,

    T − T_disc = 50 ε [(r_o/r)^p − (r/r_o)^p] cos pθ / (1 + ε),

largest on the hole's circle (about (r_i/r_o)^p of the amplitude), where no
cell centre lies, and at r_o/2 equal to 50 ε (2^p − 2^(−p))/(1 + ε). The
hole's error, the largest |T − T_disc| over the first ring's cells and over
the ring nearest r_o/2, is compared with this closed form at the ring's
centre radius: they agree within the scheme's error. The mode p = 1, a
uniform gradient across the pith, is the one an insulated hole represents
worst.

V-HC-09f, the annulus against the line: r_i = 0.2 r_o (uniform nodes), the
inner circle adiabatic, the outer convective (h = 50 W/(m²·K), T∞ = 300 K),
from a uniform 400 K to Fo = α t/(r_o − r_i)² = 0.2 (640 s), the first
step 0.1 s. The reference is the package's cylindrical line on the same
n + 1 radial nodes, solved after the annulus. Compared at 160, 320 and
640 s: the largest difference of a ring's mean temperature from the line's
cell, the largest spread within a ring (below 10⁻¹⁰ K: the full ring keeps
the solution axisymmetric) and the step counts (equal). A polar cell's
centre is its planar centroid, at the volume centroid in r times
cos(π/n_θ), where the line takes the cell's midpoint, so the annulus is not
the line's scheme at any n_θ: at a fixed number of rings their difference
stops falling as n_θ grows. Both are second-order schemes for one problem,
and under joint refinement (n rings of 6n cells, n line cells) their
difference falls at order 2.

The expected order is 2, in L² and in the maximum norm, from 16 rings on
(V-HC-09f from 8 on); 8 rings is the CI rung, held to tolerances. The
maximum-norm rate of V-HC-09b reaches the band between 32 and 64 rings:
its largest error sits in the ring beside the small hole, 0.41 of the
hole's radius wide at 16 rings.

## V-HC-09a — annulus on a polar mesh, both circles held at a harmonic field (steady)

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.005685 | 0 | 0.005685 | 1.038 | yes | 3× observed 0.346 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.01673 | 0 | 0.01673 | 2.607 | yes | 3× observed 0.8691 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 7.39e-13 | 0 | 7.39e-13 | 1e-06 | yes | K; criterion; observed 1.7e-13 and 1.1e-13 K (n = 8, temperature and inventory forms) |
| mesh area's relative error against the chords' (n_θ/2) sin(2π/n_θ)/π − 1 | -4.462e-05 | -4.462e-05 | 2.22e-16 | 1e-12 | yes | criterion; observed 2.2e-16 (n = 8, both energy forms) |

![V-HC-09a radial_profile](assets/V-HC-09a/V-HC-09a_radial_profile.png)

![V-HC-09a radial_profile_error](assets/V-HC-09a/V-HC-09a_radial_profile_error.png)

![V-HC-09a convergence](assets/V-HC-09a/V-HC-09a_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.0379 | 0.346 | 0.8691 |
| 16 | 0.0625 | 0.1774 | 0.08982 | 0.2466 |
| 32 | 0.03125 | 1.546 | 0.02268 | 0.06522 |
| 64 | 0.01562 | 12.87 | 0.005685 | 0.01673 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.977 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-09b — annulus on a polar mesh, an insulated hole in the disc's field, p = 1, r_i = 0.05 r_o

_The hole's error is the solution against the solid disc's field: the insulated hole's field less the disc's, 50 ε ((r_o/r)^p − (r/r_o)^p) cos pθ/(1 + ε), ε = (r_i/r_o)^(2p), largest on the hole's circle, where no cell centre lies. It is reported over the first ring's cells and over the ring nearest r_o/2, beside the closed form at the ring's centre radius._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.0004415 | 0 | 0.0004415 | 0.08217 | yes | 3× observed 0.02739 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.006852 | 0 | 0.006852 | 0.8745 | yes | 3× observed 0.2915 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 6.821e-13 | 0 | 6.821e-13 | 1e-06 | yes | K; criterion; observed 9.1e-13 and 1.1e-13 K (n = 8, temperature and inventory forms) |
| hole's error, max \|T − T_disc\| over the first ring, against the closed form at its centre radius | 2.385 | 2.378 | 0.006772 | 0.8643 | yes | K; 3× observed 0.2881 K (n = 8, both energy forms) |
| hole's error, max \|T − T_disc\| over the ring nearest r_o/2, against the closed form at its centre radius | 0.1927 | 0.1923 | 0.0004134 | 0.07014 | yes | K; 3× observed 0.02338 K (n = 8, both energy forms) |

![V-HC-09b radial_profile](assets/V-HC-09b/V-HC-09b_radial_profile.png)

![V-HC-09b radial_profile_error](assets/V-HC-09b/V-HC-09b_radial_profile_error.png)

![V-HC-09b hole_error](assets/V-HC-09b/V-HC-09b_hole_error.png)

![V-HC-09b hole_error_error](assets/V-HC-09b/V-HC-09b_hole_error_error.png)

![V-HC-09b convergence](assets/V-HC-09b/V-HC-09b_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.03344 | 0.02739 | 0.2915 |
| 16 | 0.0625 | 0.1846 | 0.007006 | 0.09361 |
| 32 | 0.03125 | 1.49 | 0.001763 | 0.02607 |
| 64 | 0.01562 | 10.75 | 0.0004415 | 0.006852 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.985 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-09c — annulus on a polar mesh, an insulated hole in the disc's field, p = 1, r_i = 0.2 r_o

_The hole's error is the solution against the solid disc's field: the insulated hole's field less the disc's, 50 ε ((r_o/r)^p − (r/r_o)^p) cos pθ/(1 + ε), ε = (r_i/r_o)^(2p), largest on the hole's circle, where no cell centre lies. It is reported over the first ring's cells and over the ring nearest r_o/2, beside the closed form at the ring's centre radius._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.0007265 | 0 | 0.0007265 | 0.1244 | yes | 3× observed 0.04146 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.002374 | 0 | 0.002374 | 0.4062 | yes | 3× observed 0.1354 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 1.262e-11 | 0 | 1.262e-11 | 1e-06 | yes | K; criterion; observed 7.7e-12 and 3.4e-13 K (n = 8, temperature and inventory forms) |
| hole's error, max \|T − T_disc\| over the first ring, against the closed form at its centre radius | 8.927 | 8.925 | 0.00179 | 0.3603 | yes | K; 3× observed 0.1201 K (n = 8, both energy forms) |
| hole's error, max \|T − T_disc\| over the ring nearest r_o/2, against the closed form at its centre radius | 2.946 | 2.945 | 0.001246 | 0.2398 | yes | K; 3× observed 0.07993 K (n = 8, both energy forms) |

![V-HC-09c radial_profile](assets/V-HC-09c/V-HC-09c_radial_profile.png)

![V-HC-09c radial_profile_error](assets/V-HC-09c/V-HC-09c_radial_profile_error.png)

![V-HC-09c hole_error](assets/V-HC-09c/V-HC-09c_hole_error.png)

![V-HC-09c hole_error_error](assets/V-HC-09c/V-HC-09c_hole_error_error.png)

![V-HC-09c convergence](assets/V-HC-09c/V-HC-09c_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.04021 | 0.04146 | 0.1354 |
| 16 | 0.0625 | 0.191 | 0.01127 | 0.03636 |
| 32 | 0.03125 | 1.337 | 0.002888 | 0.009416 |
| 64 | 0.01562 | 11.85 | 0.0007265 | 0.002374 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.947 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-09d — annulus on a polar mesh, an insulated hole in the disc's field, p = 2, r_i = 0.05 r_o

_The hole's error is the solution against the solid disc's field: the insulated hole's field less the disc's, 50 ε ((r_o/r)^p − (r/r_o)^p) cos pθ/(1 + ε), ε = (r_i/r_o)^(2p), largest on the hole's circle, where no cell centre lies. It is reported over the first ring's cells and over the ring nearest r_o/2, beside the closed form at the ring's centre radius._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.001451 | 0 | 0.001451 | 0.2719 | yes | 3× observed 0.09063 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.003405 | 0 | 0.003405 | 0.5589 | yes | 3× observed 0.1863 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 1.705e-13 | 0 | 1.705e-13 | 1e-06 | yes | K; criterion; observed 5.7e-13 and 1.1e-13 K (n = 8, temperature and inventory forms) |
| hole's error, max \|T − T_disc\| over the first ring, against the closed form at its centre radius | 0.1154 | 0.1143 | 0.001159 | 0.1529 | yes | K; 3× observed 0.05098 K (n = 8, both energy forms) |
| hole's error, max \|T − T_disc\| over the ring nearest r_o/2, against the closed form at its centre radius | 4.702e-05 | 0.001217 | 0.00117 | 0.2293 | yes | K; 3× observed 0.07644 K (n = 8, both energy forms) |

![V-HC-09d radial_profile](assets/V-HC-09d/V-HC-09d_radial_profile.png)

![V-HC-09d radial_profile_error](assets/V-HC-09d/V-HC-09d_radial_profile_error.png)

![V-HC-09d hole_error](assets/V-HC-09d/V-HC-09d_hole_error.png)

![V-HC-09d hole_error_error](assets/V-HC-09d/V-HC-09d_hole_error_error.png)

![V-HC-09d convergence](assets/V-HC-09d/V-HC-09d_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.03192 | 0.09063 | 0.1863 |
| 16 | 0.0625 | 0.1803 | 0.02308 | 0.05117 |
| 32 | 0.03125 | 1.366 | 0.005798 | 0.01335 |
| 64 | 0.01562 | 11.16 | 0.001451 | 0.003405 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.989 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-09e — annulus on a polar mesh, an insulated hole in the disc's field, p = 2, r_i = 0.2 r_o

_The hole's error is the solution against the solid disc's field: the insulated hole's field less the disc's, 50 ε ((r_o/r)^p − (r/r_o)^p) cos pθ/(1 + ε), ε = (r_i/r_o)^(2p), largest on the hole's circle, where no cell centre lies. It is reported over the first ring's cells and over the ring nearest r_o/2, beside the closed form at the ring's centre radius._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.0007161 | 0 | 0.0007161 | 0.132 | yes | 3× observed 0.044 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.001927 | 0 | 0.001927 | 0.3105 | yes | 3× observed 0.1035 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 7.958e-13 | 0 | 7.958e-13 | 1e-06 | yes | K; criterion; observed 7.4e-13 and 1.1e-13 K (n = 8, temperature and inventory forms) |
| hole's error, max \|T − T_disc\| over the first ring, against the closed form at its centre radius | 1.874 | 1.873 | 0.00117 | 0.2106 | yes | K; 3× observed 0.0702 K (n = 8, both energy forms) |
| hole's error, max \|T − T_disc\| over the ring nearest r_o/2, against the closed form at its centre radius | 0.3084 | 0.3081 | 0.0002767 | 0.0657 | yes | K; 3× observed 0.0219 K (n = 8, both energy forms) |

![V-HC-09e radial_profile](assets/V-HC-09e/V-HC-09e_radial_profile.png)

![V-HC-09e radial_profile_error](assets/V-HC-09e/V-HC-09e_radial_profile_error.png)

![V-HC-09e hole_error](assets/V-HC-09e/V-HC-09e_hole_error.png)

![V-HC-09e hole_error_error](assets/V-HC-09e/V-HC-09e_hole_error_error.png)

![V-HC-09e convergence](assets/V-HC-09e/V-HC-09e_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.03294 | 0.044 | 0.1034 |
| 16 | 0.0625 | 0.176 | 0.01133 | 0.02873 |
| 32 | 0.03125 | 1.321 | 0.002858 | 0.007535 |
| 64 | 0.01562 | 12.69 | 0.0007161 | 0.001927 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.981 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-09f — annulus on a polar mesh against the cylindrical line (transient, radial)

_The reference is the package's cylindrical line on the same radial nodes. A polar cell's centre is the planar centroid of its trapezoid, at the volume centroid in r times cos(π/n_θ), where the line takes the cell's midpoint: the annulus is not the line's scheme at any n_θ, and at a fixed number of rings their difference stops falling as n_θ grows. Both are second-order schemes for the same problem, so under joint refinement (n rings of 6n cells against n line cells) their difference falls at order 2._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| ring–line difference, max \|ring mean − line cell\| over rings and output times | 0.004198 | 0 | 0.004198 | 0.7896 | yes | K; 3× observed 0.2632 K (n = 8, both energy forms) |
| largest spread within a ring | 4.377e-12 | 0 | 4.377e-12 | 1e-10 | yes | K; criterion; observed 5.7e-13 and 4.0e-13 K (n = 8, temperature and inventory forms) |
| accepted steps, annulus − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 56 and 72 on both (n = 8, temperature and inventory forms) |
| rejected steps, annulus − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 0 on both (n = 8, both energy forms) |

![V-HC-09f ring_means](assets/V-HC-09f/V-HC-09f_ring_means.png)

![V-HC-09f ring_line_difference](assets/V-HC-09f/V-HC-09f_ring_line_difference.png)

![V-HC-09f convergence](assets/V-HC-09f/V-HC-09f_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | ring_line |
| --- | --- | --- | --- |
| 8 | 0.125 | 0.02884 | 0.2632 |
| 16 | 0.0625 | 0.1465 | 0.06682 |
| 32 | 0.03125 | 1.022 | 0.01677 |
| 64 | 0.01562 | 8.569 | 0.004198 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.99 (ring_line), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| reltol | 1.0e-9 |
