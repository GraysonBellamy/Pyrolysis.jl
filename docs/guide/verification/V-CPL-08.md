# V-CPL-08 — a wood slab of four columns that shrinks by 40 % is its line

**Tags:** `ale`, `volume_change`, `kinetics`, `gas_transport`, `two_dimensional`, `orientation`, `reduction`, `coupled`

**References:**

- the line's solve of the same problem (this code)

## Problem statement

A 12 mm board of Douglas fir at 6 % moisture is heated on its top by
50 kW/m² for 600 s, while the top reradiates and convects (h = 10 W/(m²·K))
to 300 K surroundings and exchanges gas with the ambient air through a film;
its back is adiabatic and sealed. The deck is examples/douglas_fir_deck.jl:
the wood, four intermediates and the char, the bound water, five pyrolysis
gases, the water vapour and the air; five pyrolysis steps; the two-way phase
change of the bound water; gas moved through the pores by lumped transfer
and Darcy flow. The solid shrinks as it reacts and the mesh moves with it:
7.22 mm of the 12 mm are left at the end.

The line has n equal cells. The slab is four columns of n cells, 5 cm wide,
its sides adiabatic and sealed, and the column closure keeps every node to
its column. No heat and no gas then crosses the faces between the columns,
and every column of the slab is the line: the reference is the line's solve
of the same problem, made by the same code. The slab is solved twice. With
the grain off the wood carries gas alike in every direction. With the grain
on the grain lies along the slab's width, where the permeability is a
thousand times and the transfer coefficient ten times that through the
depth, and the material's axes are convected with the solid; through the
depth the wood is the line's, so the reference is the same line.

Every solve holds a relative tolerance of 1e-8, the gas masses to what
0.1 Pa of pore pressure holds, and takes its own steps. Compared at the 3601
output times, 1/6 s apart, for each of the two slabs: the largest mass-loss
rate (within 1e-6 relative) and its time (within one output interval); the
temperature of the back in every column (within 1e-5 K); the thickness
through the run and at the end (within 1e-6 of the 12 mm); and the spread of
the thickness across the slab (within 1e-10 m). Each solve must reach 600 s
with no event ending it.

Reported beside them and not asserted: the largest tilt of a row of the
slab, the largest share of a face's gas conductance its two-point flux
leaves out, the least corner fraction of a cell, the matrices the split
linear solve factored whole, the steps of the slab and the line, and, for
the grain off, the fall of the differences: slab and line are solved again
at a relative tolerance of 1e-9 and 0.01 Pa, and each difference at 1e-8 and
0.1 Pa is divided by the one found there. The differences at 1e-8 are of the
size of the two solves' own errors in time or below it, so no factor is
asked of their fall.

_The reference is the line's solve of the same problem; the slab's mesh moves by the column closure, the line's by its balance rows._

### Quantities of interest (n = 20 cells through the thickness)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| grain off: largest mass-loss rate, slab against line | 0.02408 | 0.02408 | 1.314e-10 | 1e-06 | yes | kg/(m²·s), the error relative to the line's; observed 1.3e-10 and 8.9e-10 |
| grain off: time of the largest mass-loss rate | 376.5 | 376.5 | 0 | 0.1667 | yes | s, one output interval; observed 0 in both forms |
| grain off: largest \|T_back, slab − line\| over columns and output times | 2.619e-07 | — | 2.619e-07 | 1e-05 | yes | K; observed 2.6e-7 and 3.4e-7 K |
| grain off: largest \|thickness, slab − line\| over output times | 1.202e-10 | — | 1.202e-10 | 1e-06 | yes | over the 12 mm at the start; observed 1.2e-10 and 4.6e-11 |
| grain off: thickness at the end | 0.007223 | 0.007223 | 2.795e-12 | 1e-06 | yes | m, the error over the 12 mm at the start; observed 2.8e-12 and 5.2e-13 |
| grain off: largest spread of the thickness across the slab | 1.128e-16 | — | 1.128e-16 | 1e-10 | yes | m, over its five lines of nodes, every output time; observed 1.1e-16 and 2.4e-16 m |
| grain off: solves of slab and line that an event or a failure ended | 0 | — | 0 | 0.5 | yes | of two, each to return :Success with outcome :none; observed 0 in both forms |
| grain off: largest tilt of a row | 9.645e-15 | 0 | 9.645e-15 | Inf | yes | rad; observed 9.6e-15 and 1.7e-14 rad; reported, not asserted |
| grain off: largest share of a face's gas conductance left out | 2.558e-12 | 0 | 2.558e-12 | Inf | yes | observed 2.6e-12 and 3.0e-12; reported, not asserted |
| grain off: least corner fraction of a cell | 1 | 1 | 1.736e-13 | Inf | yes | 1 for a rectangle; observed 1.7e-13 and 2.2e-13 below it; reported, not asserted |
| grain off: matrices factored whole | 0 | 0 | 0 | Inf | yes | by the slab's split linear solve; observed 0 in both forms; reported, not asserted |
| grain off: accepted steps | 3653 | 3634 | 19 | Inf | yes | the slab's against the line's; observed 3653 against 3634 and 3579 against 3565; reported, not asserted |
| grain off: rejected steps | 83 | 87 | 4 | Inf | yes | the slab's against the line's; observed 83 against 87 and 72 against 70; reported, not asserted |
| grain on: largest mass-loss rate, slab against line | 0.02408 | 0.02408 | 3.735e-09 | 1e-06 | yes | kg/(m²·s), the error relative to the line's; observed 3.7e-9 and 4.6e-10 |
| grain on: time of the largest mass-loss rate | 376.5 | 376.5 | 0 | 0.1667 | yes | s, one output interval; observed 0 in both forms |
| grain on: largest \|T_back, slab − line\| over columns and output times | 1.93e-06 | — | 1.93e-06 | 1e-05 | yes | K; observed 1.9e-6 and 2.4e-7 K |
| grain on: largest \|thickness, slab − line\| over output times | 4.608e-10 | — | 4.608e-10 | 1e-06 | yes | over the 12 mm at the start; observed 4.6e-10 and 4.1e-11 |
| grain on: thickness at the end | 0.007223 | 0.007223 | 4.469e-11 | 1e-06 | yes | m, the error over the 12 mm at the start; observed 4.5e-11 and 2.6e-13 |
| grain on: largest spread of the thickness across the slab | 2.073e-16 | — | 2.073e-16 | 1e-10 | yes | m, over its five lines of nodes, every output time; observed 2.1e-16 and 5.6e-16 m |
| grain on: solves of slab and line that an event or a failure ended | 0 | — | 0 | 0.5 | yes | of two, each to return :Success with outcome :none; observed 0 in both forms |
| grain on: largest tilt of a row | 1.658e-14 | 0 | 1.658e-14 | Inf | yes | rad; observed 1.7e-14 and 4.5e-14 rad; reported, not asserted |
| grain on: largest share of a face's gas conductance left out | 2.501e-13 | 0 | 2.501e-13 | Inf | yes | observed 2.5e-13 and 7.0e-13; reported, not asserted |
| grain on: least corner fraction of a cell | 1 | 1 | 1.921e-13 | Inf | yes | 1 for a rectangle; observed 1.9e-13 and 5.5e-13 below it; reported, not asserted |
| grain on: matrices factored whole | 0 | 0 | 0 | Inf | yes | by the slab's split linear solve; observed 0 in both forms; reported, not asserted |
| grain on: accepted steps | 3593 | 3634 | 41 | Inf | yes | the slab's against the line's; observed 3593 against 3634 and 3577 against 3565; reported, not asserted |
| grain on: rejected steps | 71 | 87 | 16 | Inf | yes | the slab's against the line's; observed 71 against 87 and 71 against 70; reported, not asserted |
| grain off: fall of the difference in the largest mass-loss rate, reltol 1.0e-8 over 1.0e-9 | 0.683 | — | 0.683 | Inf | yes | times, from 1.31e-10 at a relative tolerance of 1e-8 to 1.92e-10 at 1e-9; observed 0.68 and 30; reported, not asserted |
| grain off: fall of the difference in the back's temperature, reltol 1.0e-8 over 1.0e-9 | 0.54 | — | 0.54 | Inf | yes | times, from 2.62e-7 K at a relative tolerance of 1e-8 to 4.85e-7 K at 1e-9; observed 0.54 and 14; reported, not asserted |
| grain off: fall of the difference in the thickness history, reltol 1.0e-8 over 1.0e-9 | 1.081 | — | 1.081 | Inf | yes | times, from 1.2e-10 of the 12 mm at a relative tolerance of 1e-8 to 1.11e-10 of the 12 mm at 1e-9; observed 1.1 and 18; reported, not asserted |

![V-CPL-08 mass_loss_rate](assets/V-CPL-08/V-CPL-08_mass_loss_rate.png)

![V-CPL-08 thickness_history](assets/V-CPL-08/V-CPL-08_thickness_history.png)

![V-CPL-08 back_difference_history](assets/V-CPL-08/V-CPL-08_back_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-9 |
| reltol | 1.0e-8 |
| dtmin | 1.0e-14 |
| radiation_model | SURFACE_ABSORPTION |
| min_thickness | 0.0005 |
| use_ale | true |
| closure | :column |
| pressure_tolerance | 0.1 |
| fall | true |
