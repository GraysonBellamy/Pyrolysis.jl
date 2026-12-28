# V-CPL-07 — a shrinking planar box of columns is its moving line

**Tags:** `ale`, `volume_change`, `two_dimensional`, `reduction`

**References:**

- the line's solve of the same problem (this code)

## Problem statement

A wood 10 mm thick (ρ = 500 kg/m³, c = 1500 J/(kg·K), k = 0.15 W/(m·K),
ε = 0.9) chars by one first-order reaction (A = 10¹⁰ 1/s, E = 150 kJ/mol,
300 kJ/kg released) to a quarter of its mass (ρ = 150 kg/m³,
c = 1100 J/(kg·K), k = 0.08 W/(m·K), ε = 0.95) and gives the rest off as a
gas that stays in its cell. It is heated on one face by 50 kW/m² while it
reradiates and convects (h = 10 W/(m²·K)) to 300 K surroundings, every other
face adiabatic, for 60 s, and shrinks as it chars: a volume of wood leaves
0.25 · 500/150 = 5/6 of it. The mesh moves with the solid. A section of two
dimensions on which nothing varies along one axis is solved beside the
moving line of the other, made by the same code from the same node
coordinates: the reference is the line's solve. Every node of the section
keeps to its column (closure = :column), and the volume balances of the cells
with the least motion that meets them must give every column the line's motion.

The line has n cells growing by 1.05 from the heated face. Members a to c
start at 300 K with 450 kg/m³ of wood, 15 of char and 0.5 of gas:

  a  a planar box of four columns 1 m wide on the line's node heights,
     heated on top, against the planar line;
  b  a meridian section of two unequal rings about the axis (radii 0, 0.3 and
     0.5 m) on the line's node heights, its columns along the axis, heated on
     top, against the planar line;
  c  a meridian section of n rings from the axis by two rows 1 m high, its
     columns along the radius, heated on its side, against the cylindrical
     line on the same radii.

Members d and e add a lateral shrinkage law, A/A₀ = 1 − 0.3 χ̄ with χ̄ the
conversion of the whole body, to the sections of a and b and to the planar
line; the columns then close up by the law's uniform stretch. They start
reacting: 600 K at the bottom rising by 20 K per mm of height, 450 kg/m³ of
wood falling by 10 per mm, 15 of char rising by 1 per mm, and 0.5 of gas. By
their densities these solids fill 0.87 to 1 of a cell's volume, which setup
warns of, on section and line alike.

  d  the planar box, which shrinks towards its middle; its width and its
     depth each take the factor (A/A₀)^½;
  e  the meridian section, whose radii take that factor towards the axis.

Section and line are solved at relative tolerances of 10⁻⁶ and 10⁻⁸, each
from a first step of 0.1 s. The section's state holds unknowns the line's does
not, which enter its error estimates, so each takes steps of its own and the
two differ by the integrators' errors. Each difference is therefore bounded
from the tolerance, at both tolerances and at every output time (every 10 s,
under the law every 5 s): a temperature within 10³ K times the tolerance (10⁻³
and 10⁻⁵ K), and within 10² times the tolerance (10⁻⁴ and 10⁻⁶) the position
of the heated face over the 10 mm of the start, A/A₀ against the line's, and
the stretch x/x₀ of every node across the columns, taken from the plane or the
axis the section shrinks towards, against (A/A₀)^½. That the columns move as
one does not depend on the tolerance: their temperatures agree within 10⁻¹⁰ K
and the positions of their heated ends within 10⁻¹² m at both. The algebraic
rows, which hold the motion and under the law the cross section, stay within
their tolerances over the whole run (a scaled residual below 1, the solver's
own test of every step). How far each difference falls from one tolerance to
the other, and the steps of section and line, are reported and not asserted.

## V-CPL-07a — a shrinking planar box of columns is its moving line

_The reference is the line's solve of the same problem. Section and line are each solved at relative tolerances of 1e-6 and 1e-8 from a first step of 0.1 s, the section under closure = :column._

### Quantities of interest (n = 20 cells along the line)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-6 | 1.749e-05 | — | 1.749e-05 | 0.001 | yes | observed 1.7e-5 and 4.3e-6 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-6 | 7.486e-10 | — | 7.486e-10 | 0.0001 | yes | observed 7.5e-10 and 3.5e-10 |
| largest spread of the temperatures across the four columns, reltol 1.0e-6 | 1.319e-11 | — | 1.319e-11 | 1e-10 | yes | observed 1.3e-11 and 9.9e-12 K |
| largest spread of the top across the four columns, reltol 1.0e-6 | 3.296e-17 | — | 3.296e-17 | 1e-12 | yes | observed 3.3e-17 and 4.3e-17 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-6 | 0.005011 | — | 0.005011 | 1 | yes | observed 0.005 and 0.001 |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-8 | 5.87e-07 | — | 5.87e-07 | 1e-05 | yes | observed 5.9e-7 and 1.4e-6 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-8 | 1.047e-10 | — | 1.047e-10 | 1e-06 | yes | observed 1.0e-10 and 9.4e-11 |
| largest spread of the temperatures across the four columns, reltol 1.0e-8 | 8.185e-12 | — | 8.185e-12 | 1e-10 | yes | observed 8.2e-12 and 1.4e-11 K |
| largest spread of the top across the four columns, reltol 1.0e-8 | 3.469e-17 | — | 3.469e-17 | 1e-12 | yes | observed 3.5e-17 and 3.5e-17 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-8 | 0.01684 | — | 0.01684 | 1 | yes | observed 0.017 and 0.0069 |
| fall of the temperature difference, reltol 1.0e-6 over 1.0e-8 | 29.8 | — | 29.8 | Inf | yes | times; observed 30 and 3; reported, not asserted |
| fall of the top difference, reltol 1.0e-6 over 1.0e-8 | 7.149 | — | 7.149 | Inf | yes | times; observed 7.1 and 3.8; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-6 | 115 | 113 | 2 | Inf | yes | observed 115 against 113 and 122 against 123; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-6 | 10 | 7 | 3 | Inf | yes | observed 10 against 7 and 12 against 12; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-8 | 238 | 270 | 32 | Inf | yes | observed 238 against 270 and 262 against 293; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-8 | 23 | 25 | 2 | Inf | yes | observed 23 against 25 and 24 against 26; reported, not asserted |

![V-CPL-07a surface_position_history](assets/V-CPL-07a/V-CPL-07a_surface_position_history.png)

![V-CPL-07a difference_history](assets/V-CPL-07a/V-CPL-07a_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| use_ale | true |

## V-CPL-07b — a shrinking meridian section of axial columns is the planar moving line

_The reference is the line's solve of the same problem. Section and line are each solved at relative tolerances of 1e-6 and 1e-8 from a first step of 0.1 s, the section under closure = :column._

### Quantities of interest (n = 20 cells along the line)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-6 | 1.651e-05 | — | 1.651e-05 | 0.001 | yes | observed 1.7e-5 and 6.5e-6 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-6 | 4.959e-10 | — | 4.959e-10 | 0.0001 | yes | observed 5.0e-10 and 1.1e-10 |
| largest spread of the temperatures across the two rings, reltol 1.0e-6 | 1.933e-12 | — | 1.933e-12 | 1e-10 | yes | observed 1.9e-12 and 5.5e-12 K |
| largest spread of the top across the two rings, reltol 1.0e-6 | 2.429e-17 | — | 2.429e-17 | 1e-12 | yes | observed 2.4e-17 and 1.9e-17 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-6 | 0.004325 | — | 0.004325 | 1 | yes | observed 0.0043 and 0.00093 |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-8 | 1.193e-06 | — | 1.193e-06 | 1e-05 | yes | observed 1.2e-6 and 1.3e-6 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-8 | 1.159e-10 | — | 1.159e-10 | 1e-06 | yes | observed 1.2e-10 and 1.1e-10 |
| largest spread of the temperatures across the two rings, reltol 1.0e-8 | 1.023e-12 | — | 1.023e-12 | 1e-10 | yes | observed 1.0e-12 and 1.4e-12 K |
| largest spread of the top across the two rings, reltol 1.0e-8 | 3.469e-18 | — | 3.469e-18 | 1e-12 | yes | observed 3.5e-18 and 1.0e-17 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-8 | 0.01926 | — | 0.01926 | 1 | yes | observed 0.019 and 0.0057 |
| fall of the temperature difference, reltol 1.0e-6 over 1.0e-8 | 13.84 | — | 13.84 | Inf | yes | times; observed 14 and 5.1; reported, not asserted |
| fall of the top difference, reltol 1.0e-6 over 1.0e-8 | 4.279 | — | 4.279 | Inf | yes | times; observed 4.3 and 1.1; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-6 | 115 | 113 | 2 | Inf | yes | observed 115 against 113 and 120 against 123; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-6 | 11 | 7 | 4 | Inf | yes | observed 11 against 7 and 13 against 12; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-8 | 235 | 270 | 35 | Inf | yes | observed 235 against 270 and 260 against 293; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-8 | 20 | 25 | 5 | Inf | yes | observed 20 against 25 and 24 against 26; reported, not asserted |

![V-CPL-07b surface_position_history](assets/V-CPL-07b/V-CPL-07b_surface_position_history.png)

![V-CPL-07b difference_history](assets/V-CPL-07b/V-CPL-07b_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| use_ale | true |

## V-CPL-07c — a shrinking meridian section of radial columns is the cylindrical moving line

_The reference is the line's solve of the same problem. Section and line are each solved at relative tolerances of 1e-6 and 1e-8 from a first step of 0.1 s, the section under closure = :column._

### Quantities of interest (n = 20 cells along the line)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-6 | 7.687e-06 | — | 7.687e-06 | 0.001 | yes | observed 7.7e-6 and 8.2e-6 K |
| largest \|outer radius − the line's\| / initial thickness, reltol 1.0e-6 | 2.167e-10 | — | 2.167e-10 | 0.0001 | yes | observed 2.2e-10 and 3.2e-10 |
| largest spread of the temperatures across the two rows, reltol 1.0e-6 | 1.592e-12 | — | 1.592e-12 | 1e-10 | yes | observed 1.6e-12 and 1.4e-12 K |
| largest spread of the outer radius across the two rows, reltol 1.0e-6 | 8.674e-18 | — | 8.674e-18 | 1e-12 | yes | observed 8.7e-18 and 1.0e-17 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-6 | 0.005665 | — | 0.005665 | 1 | yes | observed 0.0057 and 0.0011 |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-8 | 1.443e-06 | — | 1.443e-06 | 1e-05 | yes | observed 1.4e-6 and 4.9e-7 K |
| largest \|outer radius − the line's\| / initial thickness, reltol 1.0e-8 | 6.172e-11 | — | 6.172e-11 | 1e-06 | yes | observed 6.2e-11 and 1.5e-11 |
| largest spread of the temperatures across the two rows, reltol 1.0e-8 | 1.023e-12 | — | 1.023e-12 | 1e-10 | yes | observed 1.0e-12 and 8.0e-13 K |
| largest spread of the outer radius across the two rows, reltol 1.0e-8 | 6.939e-18 | — | 6.939e-18 | 1e-12 | yes | observed 6.9e-18 and 6.9e-18 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-8 | 0.01692 | — | 0.01692 | 1 | yes | observed 0.017 and 0.009 |
| fall of the temperature difference, reltol 1.0e-6 over 1.0e-8 | 5.326 | — | 5.326 | Inf | yes | times; observed 5.3 and 17; reported, not asserted |
| fall of the outer radius difference, reltol 1.0e-6 over 1.0e-8 | 3.511 | — | 3.511 | Inf | yes | times; observed 3.5 and 22; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-6 | 134 | 147 | 13 | Inf | yes | observed 134 against 147 and 148 against 150; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-6 | 11 | 14 | 3 | Inf | yes | observed 11 against 14 and 18 against 14; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-8 | 312 | 359 | 47 | Inf | yes | observed 312 against 359 and 336 against 372; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-8 | 31 | 26 | 5 | Inf | yes | observed 31 against 26 and 32 against 25; reported, not asserted |

![V-CPL-07c surface_position_history](assets/V-CPL-07c/V-CPL-07c_surface_position_history.png)

![V-CPL-07c difference_history](assets/V-CPL-07c/V-CPL-07c_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| use_ale | true |

## V-CPL-07d — a planar box under a lateral shrinkage law is its moving line

_The reference is the line's solve of the same problem. Section and line are each solved at relative tolerances of 1e-6 and 1e-8 from a first step of 0.1 s, the section under closure = :column._

### Quantities of interest (n = 20 cells along the line)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-6 | 6.196e-05 | — | 6.196e-05 | 0.001 | yes | observed 6.2e-5 and 1.2e-4 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-6 | 4.148e-09 | — | 4.148e-09 | 0.0001 | yes | observed 4.1e-9 and 7.5e-9 |
| largest \|A/A₀ − the line's\|, reltol 1.0e-6 | 6.322e-09 | — | 6.322e-09 | 0.0001 | yes | observed 6.3e-9 and 1.2e-8 |
| largest \|x/x₀ − (A/A₀)^½\| of a node across the columns, reltol 1.0e-6 | 1.831e-10 | — | 1.831e-10 | 0.0001 | yes | observed 1.8e-10 and 1.8e-10 |
| largest spread of the temperatures across the four columns, reltol 1.0e-6 | 2.49e-11 | — | 2.49e-11 | 1e-10 | yes | observed 2.5e-11 and 3.4e-11 K |
| largest spread of the top across the four columns, reltol 1.0e-6 | 7.98e-17 | — | 7.98e-17 | 1e-12 | yes | observed 8.0e-17 and 1.1e-16 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-6 | 0.5976 | — | 0.5976 | 1 | yes | observed 0.6 and 0.78 |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-8 | 1.603e-06 | — | 1.603e-06 | 1e-05 | yes | observed 1.6e-6 and 1.3e-6 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-8 | 1.115e-10 | — | 1.115e-10 | 1e-06 | yes | observed 1.1e-10 and 8.5e-11 |
| largest \|A/A₀ − the line's\|, reltol 1.0e-8 | 1.684e-10 | — | 1.684e-10 | 1e-06 | yes | observed 1.7e-10 and 1.3e-10 |
| largest \|x/x₀ − (A/A₀)^½\| of a node across the columns, reltol 1.0e-8 | 4.942e-12 | — | 4.942e-12 | 1e-06 | yes | observed 4.9e-12 and 3.4e-12 |
| largest spread of the temperatures across the four columns, reltol 1.0e-8 | 2.501e-11 | — | 2.501e-11 | 1e-10 | yes | observed 2.5e-11 and 4.7e-11 K |
| largest spread of the top across the four columns, reltol 1.0e-8 | 1.37e-16 | — | 1.37e-16 | 1e-12 | yes | observed 1.4e-16 and 8.7e-17 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-8 | 0.5144 | — | 0.5144 | 1 | yes | observed 0.51 and 0.39 |
| fall of the temperature difference, reltol 1.0e-6 over 1.0e-8 | 38.66 | — | 38.66 | Inf | yes | times; observed 39 and 91; reported, not asserted |
| fall of the top difference, reltol 1.0e-6 over 1.0e-8 | 37.21 | — | 37.21 | Inf | yes | times; observed 37 and 88; reported, not asserted |
| fall of the A/A₀ difference, reltol 1.0e-6 over 1.0e-8 | 37.55 | — | 37.55 | Inf | yes | times; observed 38 and 90; reported, not asserted |
| fall of the stretch difference, reltol 1.0e-6 over 1.0e-8 | 37.06 | — | 37.06 | Inf | yes | times; observed 37 and 53; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-6 | 551 | 616 | 65 | Inf | yes | observed 551 against 616 and 544 against 623; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-6 | 79 | 88 | 9 | Inf | yes | observed 79 against 88 and 65 against 85; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-8 | 1303 | 1528 | 225 | Inf | yes | observed 1303 against 1528 and 1307 against 1528; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-8 | 124 | 145 | 21 | Inf | yes | observed 124 against 145 and 123 against 137; reported, not asserted |

![V-CPL-07d surface_position_history](assets/V-CPL-07d/V-CPL-07d_surface_position_history.png)

![V-CPL-07d difference_history](assets/V-CPL-07d/V-CPL-07d_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| use_ale | true |

## V-CPL-07e — a meridian section under a lateral shrinkage law is its moving line

_The reference is the line's solve of the same problem. Section and line are each solved at relative tolerances of 1e-6 and 1e-8 from a first step of 0.1 s, the section under closure = :column._

### Quantities of interest (n = 20 cells along the line)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-6 | 4.846e-05 | — | 4.846e-05 | 0.001 | yes | observed 4.8e-5 and 6.0e-5 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-6 | 3.382e-09 | — | 3.382e-09 | 0.0001 | yes | observed 3.4e-9 and 4.0e-9 |
| largest \|A/A₀ − the line's\|, reltol 1.0e-6 | 5.046e-09 | — | 5.046e-09 | 0.0001 | yes | observed 5.0e-9 and 6.2e-9 |
| largest \|x/x₀ − (A/A₀)^½\| of a node across the columns, reltol 1.0e-6 | 1.924e-10 | — | 1.924e-10 | 0.0001 | yes | observed 1.9e-10 and 1.5e-10 |
| largest spread of the temperatures across the two rings, reltol 1.0e-6 | 1.33e-11 | — | 1.33e-11 | 1e-10 | yes | observed 1.3e-11 and 1.8e-11 K |
| largest spread of the top across the two rings, reltol 1.0e-6 | 1.561e-17 | — | 1.561e-17 | 1e-12 | yes | observed 1.6e-17 and 5.7e-17 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-6 | 0.7136 | — | 0.7136 | 1 | yes | observed 0.71 and 0.39 |
| largest \|T_section − T_line\| over cells and output times, reltol 1.0e-8 | 1.453e-06 | — | 1.453e-06 | 1e-05 | yes | observed 1.5e-6 and 1.1e-6 K |
| largest \|top − the line's\| / initial thickness, reltol 1.0e-8 | 1.008e-10 | — | 1.008e-10 | 1e-06 | yes | observed 1.0e-10 and 7.7e-11 |
| largest \|A/A₀ − the line's\|, reltol 1.0e-8 | 1.528e-10 | — | 1.528e-10 | 1e-06 | yes | observed 1.5e-10 and 1.2e-10 |
| largest \|x/x₀ − (A/A₀)^½\| of a node across the columns, reltol 1.0e-8 | 4.514e-12 | — | 4.514e-12 | 1e-06 | yes | observed 4.5e-12 and 2.9e-12 |
| largest spread of the temperatures across the two rings, reltol 1.0e-8 | 1.091e-11 | — | 1.091e-11 | 1e-10 | yes | observed 1.1e-11 and 9.2e-11 K |
| largest spread of the top across the two rings, reltol 1.0e-8 | 4.684e-17 | — | 4.684e-17 | 1e-12 | yes | observed 4.7e-17 and 1.4e-16 m |
| largest scaled constraint residual of the section's run, reltol 1.0e-8 | 0.3611 | — | 0.3611 | 1 | yes | observed 0.36 and 0.3 |
| fall of the temperature difference, reltol 1.0e-6 over 1.0e-8 | 33.36 | — | 33.36 | Inf | yes | times; observed 33 and 52; reported, not asserted |
| fall of the top difference, reltol 1.0e-6 over 1.0e-8 | 33.56 | — | 33.56 | Inf | yes | times; observed 34 and 51; reported, not asserted |
| fall of the A/A₀ difference, reltol 1.0e-6 over 1.0e-8 | 33.03 | — | 33.03 | Inf | yes | times; observed 33 and 51; reported, not asserted |
| fall of the stretch difference, reltol 1.0e-6 over 1.0e-8 | 42.63 | — | 42.63 | Inf | yes | times; observed 43 and 53; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-6 | 537 | 616 | 79 | Inf | yes | observed 537 against 616 and 546 against 623; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-6 | 68 | 88 | 20 | Inf | yes | observed 68 against 88 and 77 against 85; reported, not asserted |
| accepted steps, section against line, reltol 1.0e-8 | 1310 | 1528 | 218 | Inf | yes | observed 1310 against 1528 and 1310 against 1528; reported, not asserted |
| rejected steps, section against line, reltol 1.0e-8 | 138 | 145 | 7 | Inf | yes | observed 138 against 145 and 139 against 137; reported, not asserted |

![V-CPL-07e surface_position_history](assets/V-CPL-07e/V-CPL-07e_surface_position_history.png)

![V-CPL-07e difference_history](assets/V-CPL-07e/V-CPL-07e_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| use_ale | true |
