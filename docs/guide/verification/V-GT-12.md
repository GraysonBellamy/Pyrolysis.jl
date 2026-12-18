# V-GT-12 — a species front carried obliquely by Darcy flow

**Tags:** `gas_transport`, `darcy`, `two_dimensional`, `species`, `steady`

**References:**

- the sharp front of a uniform flow along the diagonal (closed form): A above z = x, B below

## Problem statement

Two ideal gases, A and B, of equal molar mass (M = 0.029 kg/mol) and equal
properties, flow by Darcy's law alone (the lumped transfer law with no gas
transfer coefficient, so nothing mixes them but the discretization) through
the pores (porosity 0.5, κ = 1e-12 m², μ = 2e-5 Pa·s) of an inert solid at
300 K filling the square [0, L]², L = 0.01 m, 1 m deep. Every side opens to
a reservoir at the solid's temperature, in direct contact (no film), whose
pressure is held at each face's centre at

    p = √u,   u = u₀ − G (x + z),   u₀ = (1.01 p₀)²,   G = (u₀ − p₀²)/(2L),

p₀ = 1e5 Pa: u = p² is linear, so the steady flow is uniform, along the
diagonal x = z, its mass flux K G/√2 per unit area on each axis, with
K = κM/(2μRT). A enters through the left side, B through the bottom; the
right side and the top let out what reaches them. In the exact steady field
the front between the two gases is the sharp diagonal z = x: A fills the
triangle above it and leaves through the top alone, B fills the one below
and leaves through the right side.

The answer is the steady state of the discretization, found by Newton's
iteration on the gas mass rows (`discrete_steady_gas`), on n × n uniform
cells of a fixed mesh. The two-point Darcy flux holds a linear u exactly,
so the gases are carried by a uniform flow: on 16 cells a side every cell
pressure is √u at its centroid to 6e-11 Pa. On the finer meshes the
pressures depart from √u by up to 0.13 Pa (1.3e-4 of the rise) where one
gas's partial pressure falls below its share of the pressure tolerance
(1 Pa among the two gases), on which budget its mass is guarded. The gases'
composition at a face is the upwind cell's, so the scheme mixes A into B
across the stream over a layer some √(h L) wide, h = L/n. Compared:

  - the share of the A leaving the square that leaves through the right
    side, 0 for the sharp front; with a layer of width √(h L) it falls as
    h^(1/2), and its order is held in (0.4, 0.6) on 16 → 32, 32 → 64 and
    64 → 128;
  - the L¹ error of A's mole fraction, p_A/P, against the cell averages of
    the sharp front (1 above the diagonal, 0 below it, 1/2 in the cells it
    bisects), volume-weighted; its order approaches 1/2 from below, at 0.33
    on 16 → 32, and is held in (0.4, 0.6) on 64 → 128.

On every mesh each gas's outflow through the four sides balances its inflow
to 1e-9.

_The share falls by 29 % of itself at each refinement (4.1, 2.9 and 2.1 points of A's outflow from 16 to 128 cells a side), as an order of one half makes it, so its change between a mesh and its refinement stays above 2 % of the outflow down to 128 cells and above 2 % of itself at every size. The L¹ error's order rises toward one half from below (0.33, 0.39, 0.42). The pressures depart from the uniform flow's by up to 0.13 Pa where a gas is guarded on its share of the pressure tolerance, which moves the share by 3e-5 of itself._

### Quantities of interest (n = 128 cells a side)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| gas A's balance through the open tags, relative to its inflow | 1.657e-12 | 0 | 1.657e-12 | 1e-09 | yes | criterion; the outflow through the four sides less the inflow |
| gas B's balance through the open tags, relative to its inflow | 5.091e-13 | 0 | 5.091e-13 | 1e-09 | yes | criterion; the outflow through the four sides less the inflow |

![V-GT-12 mole_fraction](assets/V-GT-12/V-GT-12_mole_fraction.png)

![V-GT-12 mole_fraction_error](assets/V-GT-12/V-GT-12_mole_fraction_error.png)

![V-GT-12 convergence](assets/V-GT-12/V-GT-12_convergence.png)

### Convergence

| cells a side | h | wall (s) | wrong_side_share | L1_xA |
| --- | --- | --- | --- | --- |
| 16 | 0.0625 | 0.01595 | 0.1399 | 0.1299 |
| 32 | 0.03125 | 0.07354 | 0.09935 | 0.1033 |
| 64 | 0.01562 | 0.3547 | 0.07039 | 0.07895 |
| 128 | 0.007812 | 1.966 | 0.04982 | 0.05887 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 0.4968 (wrong_side_share), expected 0.5.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
