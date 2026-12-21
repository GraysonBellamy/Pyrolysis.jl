# V-HC-11 — ring-orthotropic annulus about its centre, k_R/k_T = 4.0 (steady)

**Tags:** `heat_conduction`, `two_dimensional`, `polar_mesh`, `per_axis`, `orientation`, `steady`

**References:**

- the steady field of K = k_R r̂r̂ᵀ + k_T θ̂θ̂ᵀ about the pith: (ρ/r_o)^m cos nφ with m = n √(k_T/k_R) (closed form)

## Problem statement

A wood-like solid (ρ = c = 1000 in SI units) whose conductivity is given per
material axis, k = (k_L, k_R, k_T) along its longitudinal, radial and
tangential axes with k_L = 0.5 and k_T = 0.2 W/(m·K), fills a cross-section
of a log in planar coordinates, 1 m deep. Its growth rings are centred on
the pith c (rings_about(c)): the grain runs along the log's axis, normal to
the section, and in the section the conductivity is

    K = k_R r̂r̂ᵀ + k_T θ̂θ̂ᵀ

with r̂ pointing away from c and θ̂ along the ring. With (ρ, φ) polar about
c, ∇·(K∇T) = k_R ρ⁻¹ ∂(ρ ∂T/∂ρ)/∂ρ + k_T ρ⁻² ∂²T/∂φ², and

    T = T₀ + ΔT (ρ/r_o)^m cos nφ,   m = n √(k_T/k_R),

T₀ = 400 K, ΔT = 100 K, n = 2, is steady wherever ρ > 0 (the two terms are
k_R m² and −k_T n² times ΔT ρ^(m−2) cos nφ / r_o^m). The field has no mean
over φ.

    member   mesh                                   pith c               k_R/k_T   m
    a        annulus, r_i = 0.2 r_o, 6n cells       (0, 0)               4         1
    b        the same                               (0, 0)               1/4       4
    c        sector r ∈ [0.2, 1] r_o, θ ∈ [0, π/2]   −0.1 r_o (1, 1)/√2   4         1
    d        the same sector                        −0.3 r_o (1, 1)/√2   4         1
    e        the annulus of member a                (0.1 r_o, 0)         4         1

r_o = 0.05 m. The annulus has n rings of 6n quadrilaterals, the sector n
rings of n; their sides are straight chords, and the radial nodes follow
V-HC-09's rule, which at r_i = 0.2 r_o makes the n rings uniform. On the
annulus of a and b the rings are centred on the pith: every face's normal is
a principal direction of K at its centre, and cos nφ is periodic. On the
sector the pith lies outside the mesh, below and to the left of the origin,
so the frame turns across every cell and every face carries the tensor's
cross part; φ about c is single-valued and smooth there, within
[0.066, 1.505] rad for c and [0.173, 1.398] rad for d. In e the pith lies
inside the hole, 0.1 r_o off the centre of the annulus: the frame turns
against the mesh by up to asin(0.1/0.2) = 30° on the inner circle, and φ
about c runs once around with the mesh. Every side of the mesh is held at
the exact field, given at each face centre (AtFace), a chord's midpoint.

Each member starts from a uniform T₀ and runs to t_end = 5 (0.8 r_o)²/α,
α = min(k_R, k_T)/(ρc), which sets the slowest decay. Compared at the cell
centroids at t_end: the L² (area-weighted) and L∞ errors against the exact
field, and the steadiness max |T(t_end) − T(0.8 t_end)| (below 10⁻⁶ K on
every rung).

The expected order is 2 in both norms; what each member's rates show:

- a: order 2 in L² and L∞ from 16 rings on.
- b: L² order 2 from 16 rings on. The m = 4 field curves most in the outer
  ring, where its largest error sits; the L∞ rate rises with refinement and
  reaches the band between 32 and 64 rings, the pair it is held to.
- c, d: the largest error sits in the first column of cells beside a held
  straight side of the sector, where the face carries the tensor's cross
  part and its held value enters the flux with the derivative along the
  face, and decays inward over a few columns. The L∞ rate rises with
  refinement and reaches the band between 128 and 256 rings, the only pair
  it is held to; the L² rate is held on 32 → 64 and 64 → 128.
- e: the largest error sits beside the hole, where the frame turns most
  against the mesh; L² order 2 from 16 rings on, and the L∞ rate, rising
  with refinement, held on 32 → 64.

8 rings is the CI rung, held to tolerances. The CI spot check is the L²
rate from 16 to 32 rings for a, b and e; c and d have none (their held
pairs lie on the report's rungs 32 to 256).

## V-HC-11a — ring-orthotropic annulus about its centre, k_R/k_T = 4.0 (steady)

_The rings are centred on the pith: every face's normal is a principal direction of the conductivity, and the flux is the two-point flux along it._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.0004086 | 0 | 0.0004086 | 0.08079 | yes | 3× observed 0.02693 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.0008239 | 0 | 0.0008239 | 0.1589 | yes | 3× observed 0.05298 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 5.684e-13 | 0 | 5.684e-13 | 1e-06 | yes | K; criterion; observed 5.7e-13 and 2.3e-13 K (n = 8, temperature and enthalpy forms) |

![V-HC-11a convergence](assets/V-HC-11a/V-HC-11a_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.05724 | 0.02693 | 0.05298 |
| 16 | 0.0625 | 0.2818 | 0.006586 | 0.01322 |
| 32 | 0.03125 | 1.916 | 0.001637 | 0.003299 |
| 64 | 0.01562 | 10.22 | 0.0004086 | 0.0008239 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 2.014 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-11b — ring-orthotropic annulus about its centre, k_R/k_T = 0.25 (steady)

_The m = 4 field curves most in the outer ring, where the largest error sits: the maximum norm's rate rises with refinement and is held on 32 → 64 rings only._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.006776 | 0 | 0.006776 | 1.233 | yes | 3× observed 0.4109 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.0227 | 0 | 0.0227 | 3.348 | yes | 3× observed 1.116 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 7.39e-13 | 0 | 7.39e-13 | 1e-06 | yes | K; criterion; observed 4.0e-13 and 4.5e-13 K (n = 8, temperature and enthalpy forms) |

![V-HC-11b convergence](assets/V-HC-11b/V-HC-11b_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.04747 | 0.4109 | 1.116 |
| 16 | 0.0625 | 0.2443 | 0.107 | 0.3271 |
| 32 | 0.03125 | 1.427 | 0.02704 | 0.08781 |
| 64 | 0.01562 | 8.996 | 0.006776 | 0.0227 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.975 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-11c — ring-orthotropic quarter sector, the pith outside it at 0.1 r_o, k_R/k_T = 4 (steady)

_The frame turns against the mesh beside the held straight sides, where the faces carry the tensor's cross part: the largest error sits in the first column of cells beside a held straight side and decays inward. Its rate rises with refinement and is held on 128 → 256 rings only; the L² rate on 32 → 64 and 64 → 128._

### Quantities of interest (n = 256 rings (the sector has n rings of n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.0002576 | 0 | 0.0002576 | 0.6867 | yes | 3× observed 0.2289 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.00113 | 0 | 0.00113 | 1.596 | yes | 3× observed 0.5319 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 5.116e-13 | 0 | 5.116e-13 | 1e-06 | yes | K; criterion; observed 2.8e-13 and 2.3e-13 K (n = 8, temperature and enthalpy forms) |

![V-HC-11c convergence](assets/V-HC-11c/V-HC-11c_convergence.png)

### Convergence

| rings (the sector has n rings of n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.04524 | 0.2289 | 0.5319 |
| 16 | 0.0625 | 0.1736 | 0.063 | 0.1782 |
| 32 | 0.03125 | 0.7558 | 0.01634 | 0.05436 |
| 64 | 0.01562 | 3.587 | 0.004125 | 0.01555 |
| 128 | 0.007812 | 20.36 | 0.001032 | 0.004254 |
| 256 | 0.003906 | 127.9 | 0.0002576 | 0.00113 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.965 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-11d — ring-orthotropic quarter sector, the pith outside it at 0.3 r_o, k_R/k_T = 4 (steady)

_The frame turns against the mesh beside the held straight sides, where the faces carry the tensor's cross part: the largest error sits in the first column of cells beside a held straight side and decays inward. Its rate rises with refinement and is held on 128 → 256 rings only; the L² rate on 32 → 64 and 64 → 128._

### Quantities of interest (n = 256 rings (the sector has n rings of n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.0001792 | 0 | 0.0001792 | 0.4899 | yes | 3× observed 0.1633 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.0008971 | 0 | 0.0008971 | 1.166 | yes | 3× observed 0.3888 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 1.023e-12 | 0 | 1.023e-12 | 1e-06 | yes | K; criterion; observed 2.8e-13 and 6.3e-13 K (n = 8, temperature and enthalpy forms) |

![V-HC-11d convergence](assets/V-HC-11d/V-HC-11d_convergence.png)

### Convergence

| rings (the sector has n rings of n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.04595 | 0.1633 | 0.3888 |
| 16 | 0.0625 | 0.1817 | 0.04494 | 0.1336 |
| 32 | 0.03125 | 0.7529 | 0.01158 | 0.04179 |
| 64 | 0.01562 | 3.659 | 0.0029 | 0.01213 |
| 128 | 0.007812 | 20.91 | 0.0007208 | 0.003353 |
| 256 | 0.003906 | 130.1 | 0.0001792 | 0.0008971 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.973 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-11e — ring-orthotropic annulus, the pith 0.1 r_o off its centre, k_R/k_T = 4.0 (steady)

_The pith lies in the hole, off the centre: the frame turns against the mesh by up to 30° on the inner circle, beside which the largest error sits. The maximum norm's rate rises with refinement and is held on 32 → 64 rings only._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error at t_end | 0.001691 | 0 | 0.001691 | 0.2609 | yes | 3× observed 0.08697 K (n = 8, both energy forms) |
| L∞ cell-temperature error at t_end | 0.008145 | 0 | 0.008145 | 1.074 | yes | 3× observed 0.3581 K (n = 8, both energy forms) |
| steadiness, max \|T(t_end) − T(0.8 t_end)\| | 5.116e-13 | 0 | 5.116e-13 | 1e-06 | yes | K; criterion; observed 6.3e-13 and 7.4e-13 K (n = 8, temperature and enthalpy forms) |

![V-HC-11e convergence](assets/V-HC-11e/V-HC-11e_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 8 | 0.125 | 0.2726 | 0.08697 | 0.3581 |
| 16 | 0.0625 | 1.268 | 0.02463 | 0.1091 |
| 32 | 0.03125 | 6.414 | 0.006562 | 0.0306 |
| 64 | 0.01562 | 34.75 | 0.001691 | 0.008145 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.896 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| reltol | 1.0e-8 |

## V-HC-11f — ring-oriented annulus of a reacting per-axis material against the cylindrical line (transient, radial)

A wood (ρ = 500 kg/m³, c = 1500 J/(kg·K), k = (0.35, 0.15, 0.13) W/(m·K)
along its longitudinal, radial and tangential axes) chars to a char
(ρ = 150, c = 1100, k = (0.10, 0.07, 0.05)) by one first-order reaction
with no gas (A = 10⁴ 1/s, E = 80 kJ/mol, h = 300 kJ/kg, endothermic). It
fills the annulus r_i = 0.2 r_o ≤ r ≤ r_o = 0.02 m, 1 m deep, on the polar
mesh annulus_mesh(r, 6n): n rings of 6n quadrilaterals, the radial nodes by
V-HC-09's rule, which at r_i = 0.2 r_o makes them uniform. Its grain runs
along the cylinder's axis and its rings about the centre
(rings_about((0, 0))): the conductivity is k_R r̂r̂ᵀ + k_T θ̂θ̂ᵀ in the plane,
with k_R ≠ k_T in both components, so a tangential conductance taken where
a radial one is due would show. The outer circle is heated by a hot gas
(ConvectiveBC, h = 25 W/(m²·K), T∞ = 700 K), the inner circle adiabatic
(no condition), from a uniform 300 K of wood to t_end = 800 s: the wood
chars inward from the outer circle (on the line of 64 cells the outer
cell's conversion is 0.634, the cell at r_o/2's 0.075 and the inner's
0.032 at t_end), and the outer ring's conversion is partial (a QoI holds it
inside (0.2, 0.9)), so the oriented kernels mix two components of different
anisotropy along a turning frame through a reaction.

The reference is the package's cylindrical line on the same n + 1 radial
nodes (line_mesh(r; coordinates = Cylindrical(), material_axis = 2)): the
line conducts along the material's second axis, the radial one, which is
what the rings conduct along r. Compared at 200, 400 and 800 s: the largest
difference of a ring's mean temperature from the line's cell, the largest
spread within a ring (below 10⁻¹⁰ K: the full ring under rings about its
centre keeps the solution axisymmetric) and the step counts (equal). As in
V-HC-09f, a polar cell's centre is its planar centroid, where the line takes
the cell's midpoint, so the annulus is not the line's scheme at any n_θ;
under joint refinement (n rings of 6n cells, n line cells) their difference
falls at order 2, every pair of rungs within 0.1 of it. Under the uniform
frame grain_along(3; radial = 1), whose axes do not follow the rings, the
difference does not fall with refinement (7.29, 8.19 and 8.41 K on 8, 16
and 32 rings).

8 rings is the CI rung, held to tolerances; the CI spot check is the rate
from 16 to 32 rings.

_The reference is the package's cylindrical line on the same radial nodes, along the material's radial axis. A polar cell's centre is the planar centroid of its trapezoid, where the line takes the cell's midpoint: the annulus is not the line's scheme at any n_θ, and under joint refinement (n rings of 6n cells against n line cells) their difference falls at order 2._

### Quantities of interest (n = 64 rings (the annulus has n rings of 6n cells))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| ring–line difference, max \|ring mean − line cell\| over rings and output times | 0.01733 | 0 | 0.01733 | 3.279 | yes | K; 3× observed 1.093 K (n = 8, both energy forms) |
| largest spread within a ring | 1.023e-11 | 0 | 1.023e-11 | 1e-10 | yes | K; criterion; observed 1.1e-12 and 8.0e-13 K (n = 8, temperature and enthalpy forms) |
| outer ring's conversion of wood at t_end, inside (0.2, 0.9) | 0.634 | 0.55 | 0.08405 | 0.35 | yes | criterion: the outer ring chars partly, so the run mixes the components; observed 0.4929 (n = 8, both energy forms) |
| accepted steps, annulus − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 147 and 189 on both (n = 8, temperature and enthalpy forms) |
| rejected steps, annulus − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 0 on both (n = 8, both energy forms) |

![V-HC-11f ring_means](assets/V-HC-11f/V-HC-11f_ring_means.png)

![V-HC-11f ring_line_difference](assets/V-HC-11f/V-HC-11f_ring_line_difference.png)

![V-HC-11f convergence](assets/V-HC-11f/V-HC-11f_convergence.png)

### Convergence

| rings (the annulus has n rings of 6n cells) | h | wall (s) | ring_line |
| --- | --- | --- | --- |
| 8 | 0.125 | 0.2372 | 1.093 |
| 16 | 0.0625 | 1.229 | 0.2763 |
| 32 | 0.03125 | 5.881 | 0.06927 |
| 64 | 0.01562 | 31.19 | 0.01733 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 1.993 (ring_line), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| reltol | 1.0e-9 |
