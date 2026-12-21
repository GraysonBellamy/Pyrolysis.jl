# V-HC-10 — a meridian section uniform along z is the cylindrical line

**Tags:** `heat_conduction`, `radiative_bc`, `two_dimensional`, `axisymmetric`, `reduction`

**References:**

- the line's solve of the same problem (this code)

## Problem statement

The conductor of V-HC-07 (ρ = 500 kg/m³, c = 1000 + T J/(kg·K),
k = 0.1 + 2·10⁻⁴ T W/(m·K), ε = 0.9), uniformly at 300 K, is heated on one
face by 30 kW/m² while it reradiates and convects (h = 10 W/(m²·K)) to
300 K surroundings; every other face is adiabatic. An axisymmetric meridian
section (the full turn) on which the solution does not vary along one axis
is solved beside the line of the other axis, made by the same code from the
same node coordinates to the last bit: the reference is the line's solve.

Member a: a solid cylinder of radius 10 mm heated on its side, as n rings
× 2 rows each 1 m high, against the cylindrical line on the same node
radii, whose measure is its unit axial length. The radii are the nodes of n
cells growing by 1.05 from the side inward. Each box cell is its line cell's
ring over 1 m, of the line cell's volume, its radial faces of the line's
face areas; the faces between the rows and at the ends carry no heat, so
each row is the line. The box's surface is its side and its back the axis,
read as the plain mean of the axis cells' temperatures, against the line's
face at r = 0.

Member b: a slab 10 mm thick heated on top, as 2 unequal rings about the
axis (radii 0, 0.3 and 0.5 m) × n cells along z, against the planar line on
the same node heights, whose measure is its unit area. The heights are the
nodes of n cells growing by 1.05 from the top down. Ring c has top and
bottom faces of area a_c = π (ρ_c² − ρ_{c−1}²) and cells of a_c times their
line cell's volume, so every radial weight cancels in a temperature row and
an extensive unknown carries a_c; the faces between the rings and the side
carry no heat, so each ring is the line.

Both solves start with a 0.1 s step and run to 300 s, the box first.
Compared at every output time: the step counts (equal), every box cell's
temperature against its line cell's, the surface and back temperatures
(within 1e-8 K), the spread across the uniform direction (within 1e-10 K)
and the box's energy against the line's times the box's measure over the
line's, 2 for the two rows and π ρ₂² = π/4 m² for the rings (within 1e-12
relative). The reradiation and the temperature-dependent properties make
the rows nonlinear, so the identity is not one of a linear system. A first
step of 0.1 s keeps the first error estimate clear of round-off: from a
uniform start a first step of 10⁻⁴ s carries round-off into the estimate,
the next step amplifies it to the size of the tolerance, and the two
solves' step sequences part.

## V-HC-10a — a meridian section uniform along z is the cylindrical line

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step, which keeps the first error estimate clear of round-off._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, box − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 111 and 160 on both |
| rejected steps, box − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 2 and 3 on both |
| largest \|T_box − T_line\| over cells and output times | 2.046e-12 | — | 2.046e-12 | 1e-08 | yes | observed 1.5e-12 and 5.5e-12 K |
| largest \|surface T_box − surface T_line\| | 1.933e-12 | — | 1.933e-12 | 1e-08 | yes | observed 1.0e-12 and 4.8e-12 K |
| largest \|back T_box − back T_line\| | 6.821e-13 | — | 6.821e-13 | 1e-08 | yes | observed 8.0e-13 and 9.1e-13 K |
| largest spread across the uniform direction | 9.095e-13 | — | 9.095e-13 | 1e-10 | yes | observed 1.7e-12 and 1.7e-12 K |
| largest \|box energy / 2 − line energy\| / line energy | 1.563e-15 | — | 1.563e-15 | 1e-12 | yes | live energy, every output time; observed 1.9e-15 and 1.9e-15 |

![V-HC-10a surface_T_history](assets/V-HC-10a/V-HC-10a_surface_T_history.png)

![V-HC-10a difference_history](assets/V-HC-10a/V-HC-10a_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| abstol | 1.0e-10 |
| reltol | 1.0e-8 |

## V-HC-10b — a meridian section uniform in r is the planar line

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step, which keeps the first error estimate clear of round-off._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, box − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 103 and 153 on both |
| rejected steps, box − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 2 and 3 on both |
| largest \|T_box − T_line\| over cells and output times | 1.819e-12 | — | 1.819e-12 | 1e-08 | yes | observed 1.4e-12 and 2.3e-12 K |
| largest \|surface T_box − surface T_line\| | 1.251e-12 | — | 1.251e-12 | 1e-08 | yes | observed 1.0e-12 and 1.7e-12 K |
| largest \|back T_box − back T_line\| | 4.547e-13 | — | 4.547e-13 | 1e-08 | yes | observed 4.5e-13 and 4.5e-13 K |
| largest spread across the uniform direction | 1.137e-12 | — | 1.137e-12 | 1e-10 | yes | observed 8.0e-13 and 1.5e-12 K |
| largest \|box energy / (π ρ₂²) − line energy\| / line energy | 1.414e-15 | — | 1.414e-15 | 1e-12 | yes | live energy, every output time; observed 1.6e-15 and 1.5e-15 |

![V-HC-10b surface_T_history](assets/V-HC-10b/V-HC-10b_surface_T_history.png)

![V-HC-10b difference_history](assets/V-HC-10b/V-HC-10b_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| abstol | 1.0e-10 |
| reltol | 1.0e-8 |
