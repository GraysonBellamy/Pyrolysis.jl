# V-HC-07 — a box of columns with adiabatic sides is the line

**Tags:** `heat_conduction`, `radiative_bc`, `two_dimensional`, `reduction`

**References:**

- the line's solve of the same problem (this code)

## Problem statement

A 10 mm conductor whose specific heat and conductivity rise linearly with
temperature (ρ = 500 kg/m³, c = 1000 + T J/(kg·K), k = 0.1 + 2·10⁻⁴ T
W/(m·K), ε = 0.9), uniformly at 300 K, is heated on its top by 30 kW/m²
while it reradiates and convects (h = 10 W/(m²·K)) to 300 K surroundings;
its bottom is adiabatic. The line has n cells growing by 1.05 from the top;
the box is four columns of 1 m width over the same node heights, its sides
adiabatic, so each box cell has its line cell's volume. Heat then crosses no
side face, and every column of the box is the line: the reference is the
line's solve of the same problem, made by the same code.

Both solves start with a 0.1 s step and run to 300 s. Compared at every
output time: the step counts (equal), every box cell's temperature against
its line cell's and the surface temperatures (within 1e-8 K), the spread
across the columns (within 1e-10 K) and the box's energy per column against
the line's (within 1e-12 relative). The reradiation and the temperature-
dependent properties make the rows nonlinear, so the identity is not one of
a linear system. A first step of 0.1 s keeps the first error estimate clear
of round-off: from a uniform start a first step of 10⁻⁴ s carries round-off
into the estimate, the next step amplifies it to the size of the tolerance,
and the two solves' step sequences part.

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step, which keeps the first error estimate clear of round-off._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, box − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 103 and 153 on both |
| rejected steps, box − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 2 and 3 on both |
| largest \|T_box − T_line\| over cells and output times | 2.387e-12 | — | 2.387e-12 | 1e-08 | yes | K; observed 2.4e-12 and 6.1e-12 K |
| largest \|surface T_box − surface T_line\| | 2.331e-12 | — | 2.331e-12 | 1e-08 | yes | K; observed 2.3e-12 and 3.4e-12 K |
| largest spread across the columns | 1.137e-12 | — | 1.137e-12 | 1e-10 | yes | K; observed 1.1e-12 and 3.4e-12 K |
| largest \|box energy / 4 − line energy\| / line energy | 1.124e-15 | — | 1.124e-15 | 1e-12 | yes | live energy, every output time; observed 1.8e-15 |

![V-HC-07 surface_T_history](assets/V-HC-07/V-HC-07_surface_T_history.png)

![V-HC-07 difference_history](assets/V-HC-07/V-HC-07_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| abstol | 1.0e-10 |
| reltol | 1.0e-8 |
