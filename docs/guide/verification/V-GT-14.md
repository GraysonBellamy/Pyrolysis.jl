# V-GT-14 — steady Darcy flow through a slab shrunk with its grain along the mesh lines, sealed ends, a uniform source

**Tags:** `gas_transport`, `darcy`, `two_dimensional`, `ale`, `per_axis`, `orientation`, `steady`, `sealed`

**References:**

- bilinear finite elements at twice the mesh, the permeability tensor convected exactly at each Gauss point (exact/darcy_fe.jl, self-tested)

## Problem statement

One ideal gas (M = 0.029 kg/mol, μ = 2e-5 Pa·s) is produced in the pores of an
inert solid at 300 K, a slab W = 0.10 m long and H = 0.02 m thick, and leaves by
Darcy flow alone (the lumped transfer law with no gas transfer coefficient) into
air at p₀ = 101325 Pa, which meets the open sides in direct contact (no film).
The bottom is sealed. The permeability is κ⊥ = 1e-13 m² across the grain and ρκ⊥
along it, and the grain lies along x in the slab before it shrinks.

The mesh of 5n × n cells, n = 40, moves with the solid, its nodes along their
columns (`closure = :column`). It is set up on the rectangle [0, W] × [0, H] and
its nodes are then placed where a shrinkage along z leaves them,

    (X, Z) ↦ (X, Z h(X)),

the gas of every cell at p₀. The cells are the solid's, so the grain turns with
the rows of the mesh and stays along them. The solver takes the gas along the
line between two cell centres, with the grain's direction at each face from the
mesh's own map; where the rows are tilted it leaves out the flux that a pressure
gradient along the face drives, and the case measures what that costs.

    member  ends    top     source g       ρ              h(X)
    a       sealed  open    1              10², 10³, 10⁴  1 − a sin(πX/W), a = 0.3, 0.5
    b       sealed  open    1 + cos(πX/W)  the same       the same
    c       open    open    1              the same       the same
    d       open    open    1 + cos(πX/W)  the same       the same
    e       sealed  open    1, and b's     0.1            1 − a sin(πX/W), a = 0.0476
    f       open    sealed  1              10²            1 and 0.9964 on alternate
                                                          lines of nodes

The rows of a to d are tilted by up to 10.7° (a = 0.3) and 17.4° (a = 0.5). Those
of e, whose grain is the direction that conducts least, are tilted by up to
1.71°, a slope of 0.0299: the two-point flux leaves out 0.298 of the conductance
along the grain, just under the 0.3 at which the package ends a solve. Those of f
zigzag from one column to the next, the top row by slopes of ±0.144: their
alternation is 0.144, against the 0.2 at which the package ends a solve.

The source is S g [kg/(m³·s)]. With K⊥ = κ⊥ M/(2 μ R T) the steady pressure obeys

    −∇·(K̂ ∇u) = g,   p² = p₀² + u S/K⊥,   K̂ = ρ e eᵀ + e⊥ e⊥ᵀ,

e the grain, along (1, Z h′(X)); the two-point flux is linear in p² as well, so
no relative error depends on S, which raises p² by some 0.2 p₀² at the peak. The
reference is the bilinear finite-element solution of that equation on twice the
mesh, 10n × 2n elements, with K̂ formed at each Gauss point from the exact h and
h′ (exact/darcy_fe.jl).

The answer is the steady state of the discretization at the placed mesh, found by
Newton's iteration on the gas mass rows (`discrete_steady_gas`), the solid and
the temperatures held. Compared, over the flows of a member: the peak of p² − p₀²
with the reference's; the shares of the outflow that leave through each end, each
quarter of the top and the top's left half; the outflow with the source, within
1e-9; and the lowest pressure, which must not fall below p₀.

On 200 × 40 cells the peak errs by at most 0.14 % in a and b and 0.21 % in c and
d, held to 0.3 %. The largest error of a and b, at ρ = 10⁴, falls to 0.04 %
against 800 × 160 elements: most of it is the reference's own. With sealed ends
the share through the top's left half errs by at most 0.11 percentage points, held
to 0.25; with open ends by up to 0.37 at ρ = 10⁴, where the top drains only a
layer W/(π√ρ) = 0.3 mm thick under it, about one cell, and there it is printed and
not held. The peak errs by +1.3 and +1.6 % in e and by −1.4 % in f, held to 5 %.

Each of these bounds is that of its own flows on this mesh. Neither they nor the
package's two limits bound the error of the gas flux on tilted rows in general. A
flow printed with e's, and held to nothing, stays inside both limits and errs by
more than 5 %: ρ = 10, sealed ends, all of the gas from the slab's top fifth
(g = 5 there), and rows shaped by two periods of a cosine,
h = 1 − 0.35 (1 − cos(4πX/W)), whose slope reaches 0.88 (41°). The two-point flux
leaves out 0.087 of the conductance along the grain, the rows do not alternate,
and the peak errs by +5.2 %.

## V-GT-14a — steady Darcy flow through a slab shrunk with its grain along the mesh lines, sealed ends, a uniform source

_The flows are symmetric about the slab's middle, so the share through the top's left half is a half and its error round-off; the graded source of V-GT-14b is where that share can err._

### Quantities of interest (n = 40 cells across the slab)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| peak pressure's error against the reference, the flows' worst | 0.1406 | 0 | 0.1406 | 0.3 | yes | % of the peak of p² − p₀², at ratio 10000, a = 0.5; observed +0.141 and +0.141 |
| share of the outflow through the top's left half, the flows' worst error | 9.198e-12 | 0 | 9.198e-12 | 0.25 | yes | percentage points, at ratio 10000, a = 0.3; observed 9.2e-12 and 8.8e-12 |
| share of the outflow through a quarter of the top, the flows' worst error | 0.2889 | 0 | 0.2889 | Inf | yes | percentage points, at ratio 100, a = 0.5; observed 0.289 and 0.289; reported, not asserted |
| Newton steps to the steady state, the most over the flows | 7 | — | 7 | 26 | yes | at most 25, where the iteration gives up; observed 7 and 9 |
| gas outflow against the source, the flows' worst relative difference | 9.993e-15 | 0 | 9.993e-15 | 1e-09 | yes | relative to the source; criterion, at ratio 1000, a = 0.5; observed 1.0e-14 and 2.0e-14 |
| lowest pressure of the flows less p₀ | 101.9 | — | 0 | 2.225e-308 | yes | Pa; no cell below p₀, the error its deficit; observed +102 and +102 Pa |

![V-GT-14a bottom_pressure](assets/V-GT-14a/V-GT-14a_bottom_pressure.png)

![V-GT-14a bottom_pressure_error](assets/V-GT-14a/V-GT-14a_bottom_pressure_error.png)

![V-GT-14a outflow_shares](assets/V-GT-14a/V-GT-14a_outflow_shares.png)

![V-GT-14a outflow_shares_error](assets/V-GT-14a/V-GT-14a_outflow_shares_error.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| use_ale | true |
| closure | :column |

## V-GT-14b — steady Darcy flow through a slab shrunk with its grain along the mesh lines, sealed ends, a graded source

_The largest error of the peak, at a ratio of 10⁴, is 0.04 % against 800 × 160 elements; the largest of a quarter's share, at 10², is the two-point flux's._

### Quantities of interest (n = 40 cells across the slab)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| peak pressure's error against the reference, the flows' worst | 0.1404 | 0 | 0.1404 | 0.3 | yes | % of the peak of p² − p₀², at ratio 10000, a = 0.5; observed +0.140 and +0.140 |
| share of the outflow through the top's left half, the flows' worst error | -0.1098 | 0 | 0.1098 | 0.25 | yes | percentage points, at ratio 10000, a = 0.3; observed -0.110 and -0.110 |
| share of the outflow through a quarter of the top, the flows' worst error | -0.3488 | 0 | 0.3488 | Inf | yes | percentage points, at ratio 100, a = 0.5; observed -0.349 and -0.349; reported, not asserted |
| Newton steps to the steady state, the most over the flows | 8 | — | 8 | 26 | yes | at most 25, where the iteration gives up; observed 8 and 9 |
| gas outflow against the source, the flows' worst relative difference | -1.173e-14 | 0 | 1.173e-14 | 1e-09 | yes | relative to the source; criterion, at ratio 1000, a = 0.5; observed 1.2e-14 and 2.8e-14 |
| lowest pressure of the flows less p₀ | 78.47 | — | 0 | 2.225e-308 | yes | Pa; no cell below p₀, the error its deficit; observed +78 and +78 Pa |

![V-GT-14b bottom_pressure](assets/V-GT-14b/V-GT-14b_bottom_pressure.png)

![V-GT-14b bottom_pressure_error](assets/V-GT-14b/V-GT-14b_bottom_pressure_error.png)

![V-GT-14b outflow_shares](assets/V-GT-14b/V-GT-14b_outflow_shares.png)

![V-GT-14b outflow_shares_error](assets/V-GT-14b/V-GT-14b_outflow_shares_error.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| use_ale | true |
| closure | :column |

## V-GT-14c — steady Darcy flow through a slab shrunk with its grain along the mesh lines, open ends, a uniform source

_With open ends most of the gas leaves along the grain: 82 to 84 % of it at a ratio of 10² and 98 to 99 % at 10⁴._

### Quantities of interest (n = 40 cells across the slab)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| peak pressure's error against the reference, the flows' worst | -0.2132 | 0 | 0.2132 | 0.3 | yes | % of the peak of p² − p₀², at ratio 100, a = 0.5; observed -0.213 and -0.213 |
| share of the outflow through the top's left half, the flows' worst error | -0.2104 | 0 | 0.2104 | Inf | yes | percentage points, at ratio 10000, a = 0.3; observed -0.210 and -0.210; reported, not asserted |
| share of the outflow through a quarter of the top, the flows' worst error | -0.1477 | 0 | 0.1477 | Inf | yes | percentage points, at ratio 10000, a = 0.5; observed -0.148 and -0.148; reported, not asserted |
| share of the outflow through an end, the flows' worst error | 0.2104 | 0 | 0.2104 | Inf | yes | percentage points, at ratio 10000, a = 0.3; observed +0.210 and +0.210; reported, not asserted |
| Newton steps to the steady state, the most over the flows | 9 | — | 9 | 26 | yes | at most 25, where the iteration gives up; observed 9 and 7 |
| gas outflow against the source, the flows' worst relative difference | 3.104e-14 | 0 | 3.104e-14 | 1e-09 | yes | relative to the source; criterion, at ratio 10000, a = 0.3; observed 3.1e-14 and 4.5e-14 |
| lowest pressure of the flows less p₀ | 11.18 | — | 0 | 2.225e-308 | yes | Pa; no cell below p₀, the error its deficit; observed +11.2 and +11.2 Pa |

![V-GT-14c bottom_pressure](assets/V-GT-14c/V-GT-14c_bottom_pressure.png)

![V-GT-14c bottom_pressure_error](assets/V-GT-14c/V-GT-14c_bottom_pressure_error.png)

![V-GT-14c outflow_shares](assets/V-GT-14c/V-GT-14c_outflow_shares.png)

![V-GT-14c outflow_shares_error](assets/V-GT-14c/V-GT-14c_outflow_shares_error.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| use_ale | true |
| closure | :column |

## V-GT-14d — steady Darcy flow through a slab shrunk with its grain along the mesh lines, open ends, a graded source

_The graded source sends 64 to 75 % of the gas through the left end. The errors of the shares are largest at a ratio of 10⁴; they are printed and not held._

### Quantities of interest (n = 40 cells across the slab)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| peak pressure's error against the reference, the flows' worst | -0.1903 | 0 | 0.1903 | 0.3 | yes | % of the peak of p² − p₀², at ratio 100, a = 0.5; observed -0.190 and -0.190 |
| share of the outflow through the top's left half, the flows' worst error | -0.3746 | 0 | 0.3746 | Inf | yes | percentage points, at ratio 10000, a = 0.3; observed -0.375 and -0.375; reported, not asserted |
| share of the outflow through a quarter of the top, the flows' worst error | -0.2837 | 0 | 0.2837 | Inf | yes | percentage points, at ratio 10000, a = 0.5; observed -0.284 and -0.284; reported, not asserted |
| share of the outflow through an end, the flows' worst error | 0.3293 | 0 | 0.3293 | Inf | yes | percentage points, at ratio 10000, a = 0.3; observed +0.329 and +0.329; reported, not asserted |
| Newton steps to the steady state, the most over the flows | 8 | — | 8 | 26 | yes | at most 25, where the iteration gives up; observed 8 and 8 |
| gas outflow against the source, the flows' worst relative difference | -1.791e-14 | 0 | 1.791e-14 | 1e-09 | yes | relative to the source; criterion, at ratio 10000, a = 0.5; observed 1.8e-14 and 2.2e-14 |
| lowest pressure of the flows less p₀ | 1.313 | — | 0 | 2.225e-308 | yes | Pa; no cell below p₀, the error its deficit; observed +1.31 and +1.31 Pa |

![V-GT-14d bottom_pressure](assets/V-GT-14d/V-GT-14d_bottom_pressure.png)

![V-GT-14d bottom_pressure_error](assets/V-GT-14d/V-GT-14d_bottom_pressure_error.png)

![V-GT-14d outflow_shares](assets/V-GT-14d/V-GT-14d_outflow_shares.png)

![V-GT-14d outflow_shares_error](assets/V-GT-14d/V-GT-14d_outflow_shares_error.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| use_ale | true |
| closure | :column |

## V-GT-14e — steady Darcy flow through a slab shrunk with its grain along the mesh lines, the grain the less permeable direction

_The rows of the flow at a ratio of 10 are far steeper than those of the two flows held to the bound. Its error past 5 % is one that both of the package's limits let a solve carry; it is printed and not held._

### Quantities of interest (n = 40 cells across the slab)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| peak pressure's error against the reference, the flows' worst | 1.565 | 0 | 1.565 | 5 | yes | % of the peak of p² − p₀², at ratio 0.1, graded source; observed +1.57 and +1.57 |
| ratio 0.1, uniform source: share of the outflow through quarter 1 of the top from the left | 25.3 | 25.16 | 0.1351 | Inf | yes | %, the error in percentage points; observed 0.135 and 0.135; reported, not asserted |
| ratio 0.1, uniform source: share of the outflow through quarter 2 of the top from the left | 24.7 | 24.84 | 0.1351 | Inf | yes | %, the error in percentage points; observed 0.135 and 0.135; reported, not asserted |
| ratio 0.1, uniform source: share of the outflow through quarter 3 of the top from the left | 24.7 | 24.84 | 0.1351 | Inf | yes | %, the error in percentage points; observed 0.135 and 0.135; reported, not asserted |
| ratio 0.1, uniform source: share of the outflow through quarter 4 of the top from the left | 25.3 | 25.16 | 0.1351 | Inf | yes | %, the error in percentage points; observed 0.135 and 0.135; reported, not asserted |
| ratio 0.1, uniform source: share of the conductance left out by the two-point flux | 0.2977 | — | 0.2977 | Inf | yes | the largest over the faces; the package ends a solve above 0.3; observed 0.298 and 0.298; reported, not asserted |
| ratio 0.1, uniform source: alternation of the rows | 0 | — | 0 | Inf | yes | the package ends a solve above 0.2; observed 0 and 0; reported, not asserted |
| ratio 0.1, graded source: share of the outflow through quarter 1 of the top from the left | 47.83 | 47.6 | 0.2305 | Inf | yes | %, the error in percentage points; observed 0.230 and 0.230; reported, not asserted |
| ratio 0.1, graded source: share of the outflow through quarter 2 of the top from the left | 33.85 | 34.08 | 0.2287 | Inf | yes | %, the error in percentage points; observed 0.229 and 0.229; reported, not asserted |
| ratio 0.1, graded source: share of the outflow through quarter 3 of the top from the left | 15.56 | 15.6 | 0.04152 | Inf | yes | %, the error in percentage points; observed 0.042 and 0.042; reported, not asserted |
| ratio 0.1, graded source: share of the outflow through quarter 4 of the top from the left | 2.767 | 2.727 | 0.03974 | Inf | yes | %, the error in percentage points; observed 0.040 and 0.040; reported, not asserted |
| ratio 0.1, graded source: share of the conductance left out by the two-point flux | 0.2977 | — | 0.2977 | Inf | yes | the largest over the faces; the package ends a solve above 0.3; observed 0.298 and 0.298; reported, not asserted |
| ratio 0.1, graded source: alternation of the rows | 0 | — | 0 | Inf | yes | the package ends a solve above 0.2; observed 0 and 0; reported, not asserted |
| Newton steps to the steady state, the most over the flows | 7 | — | 7 | 26 | yes | at most 25, where the iteration gives up; observed 7 and 8 |
| gas outflow against the source, the flows' worst relative difference | 4.121e-15 | 0 | 4.121e-15 | 1e-09 | yes | relative to the source; criterion, at ratio 0.1, graded source; observed 4.1e-15 and 3.9e-15 |
| lowest pressure of the flows less p₀ | 3.13 | — | 0 | 2.225e-308 | yes | Pa; no cell below p₀, the error its deficit; observed +3.13 and +3.13 Pa |
| ratio 10, rows tilted to 41°: peak pressure's error against the reference | 5.156 | — | 5.156 | Inf | yes | % of the peak of p² − p₀²; observed +5.16 and +5.16; reported, not asserted |
| ratio 10, rows tilted to 41°: largest slope of the rows | 0.8791 | — | 0.8791 | Inf | yes | the top row's; observed 0.879 and 0.879; reported, not asserted |
| ratio 10, rows tilted to 41°: share of the outflow through quarter 1 of the top from the left | 25 | 25 | 4.476e-13 | Inf | yes | %, the error in percentage points; observed at most 1e-12 and 1e-12; reported, not asserted |
| ratio 10, rows tilted to 41°: share of the outflow through quarter 2 of the top from the left | 25 | 25 | 3.055e-13 | Inf | yes | %, the error in percentage points; observed at most 1e-12 and 1e-12; reported, not asserted |
| ratio 10, rows tilted to 41°: share of the outflow through quarter 3 of the top from the left | 25 | 25 | 7.212e-13 | Inf | yes | %, the error in percentage points; observed at most 1e-12 and 1e-12; reported, not asserted |
| ratio 10, rows tilted to 41°: share of the outflow through quarter 4 of the top from the left | 25 | 25 | 9.237e-13 | Inf | yes | %, the error in percentage points; observed at most 1e-12 and 1e-12; reported, not asserted |
| ratio 10, rows tilted to 41°: share of the conductance left out by the two-point flux | 0.08681 | — | 0.08681 | Inf | yes | the largest over the faces; the package ends a solve above 0.3; observed 0.0868 and 0.0868; reported, not asserted |
| ratio 10, rows tilted to 41°: alternation of the rows | 2.498e-15 | — | 2.498e-15 | Inf | yes | the package ends a solve above 0.2; observed 2.5e-15 and 2.5e-15; reported, not asserted |

![V-GT-14e bottom_pressure](assets/V-GT-14e/V-GT-14e_bottom_pressure.png)

![V-GT-14e bottom_pressure_error](assets/V-GT-14e/V-GT-14e_bottom_pressure_error.png)

![V-GT-14e outflow_shares](assets/V-GT-14e/V-GT-14e_outflow_shares.png)

![V-GT-14e outflow_shares_error](assets/V-GT-14e/V-GT-14e_outflow_shares_error.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| use_ale | true |
| closure | :column |

## V-GT-14f — steady Darcy flow along the grain of a slab whose rows zigzag from one column to the next

_The two-point flux takes the gas straight from one cell centre to the next, where the grain follows the bent row; the error grows about as the square of the zigzag's slope._

### Quantities of interest (n = 40 cells across the slab)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| peak pressure's error against the reference, the flows' worst | -1.449 | 0 | 1.449 | 5 | yes | % of the peak of p² − p₀², at ratio 100, zigzag rows; observed -1.45 and -1.45 |
| ratio 100, zigzag rows: share of the outflow through the left end | 50 | 50 | 7.319e-13 | Inf | yes | %, the error in percentage points; observed 7e-13 and 1e-12; reported, not asserted |
| ratio 100, zigzag rows: share of the outflow through the right end | 50 | 50 | 7.105e-13 | Inf | yes | %, the error in percentage points; observed 7e-13 and 1e-12; reported, not asserted |
| ratio 100, zigzag rows: share of the conductance left out by the two-point flux | 0.001422 | — | 0.001422 | Inf | yes | the largest over the faces; the package ends a solve above 0.3; observed 0.00142 and 0.00142; reported, not asserted |
| ratio 100, zigzag rows: alternation of the rows | 0.144 | — | 0.144 | Inf | yes | the package ends a solve above 0.2; observed 0.144 and 0.144; reported, not asserted |
| Newton steps to the steady state, the most over the flows | 8 | — | 8 | 26 | yes | at most 25, where the iteration gives up; observed 8 and 7 |
| gas outflow against the source, the flows' worst relative difference | -3.094e-15 | 0 | 3.094e-15 | 1e-09 | yes | relative to the source; criterion, at ratio 100, zigzag rows; observed 3.1e-15 and 5.3e-14 |
| lowest pressure of the flows less p₀ | 101 | — | 0 | 2.225e-308 | yes | Pa; no cell below p₀, the error its deficit; observed +101 and +101 Pa |

![V-GT-14f bottom_pressure](assets/V-GT-14f/V-GT-14f_bottom_pressure.png)

![V-GT-14f bottom_pressure_error](assets/V-GT-14f/V-GT-14f_bottom_pressure_error.png)

![V-GT-14f outflow_shares](assets/V-GT-14f/V-GT-14f_outflow_shares.png)

![V-GT-14f outflow_shares_error](assets/V-GT-14f/V-GT-14f_outflow_shares_error.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| use_ale | true |
| closure | :column |
