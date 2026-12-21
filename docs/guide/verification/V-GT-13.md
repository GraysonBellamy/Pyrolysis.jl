# V-GT-13 — two columns exchanging gas by lumped transfer are the line

**Tags:** `gas_transport`, `two_dimensional`, `reduction`, `lumped`

**References:**

- the line's solve of the same problem (this code)

## Problem statement

A wood (ρ = 500 kg/m³ of a skeleton of 1500 kg/m³, c = 1500 J/(kg·K),
k = 0.15 W/(m·K), ε = 0.9) pyrolyses, at A = 1e10 1/s, E = 150 kJ/mol and
h = −300 kJ/kg, into a char (ρ = 150 of 1800 kg/m³, c = 1100, k = 0.08,
ε = 0.95) and a gas (M = 0.06 kg/mol), its yields 0.25 and 0.75. Its pores
(two thirds of its volume) start full of air (M = 0.029 kg/mol) at 1.01
times the pressure of the air outside, 101325 Pa, the solid at 300 K. One
face is heated by 50 kW/m² while it reradiates and convects
(h = 10 W/(m²·K)) to 300 K surroundings and exchanges gas with that air
through the analogy film; every other face is adiabatic and sealed. The gas
moves under one of three laws:

    member   law                                         section
    a        lumped transfer, λ = 1e-5 (char 3λ)         two unit columns
    b        lumped transfer, λ = 1e-6, Darcy flow,       two unit columns
             κ = 1e-13 m² (char 10κ), μ the gases'
    c        dusty gas, κ = 1e-13 m² (char 10κ),          two unit columns
             tortuosity 2, D = 2e-5 m²/s at 300 K, 1 atm
    d        as b                                        two rows of a meridian
                                                         section, the side heated
    e        as b                                        two rings of a meridian
                                                         section, the top heated

The line is 10 mm long in n = 20 equal cells, planar for a, b, c and e,
cylindrical (radius 10 mm, the outer face heated, the axis its back) for d.
The section's nodes along the line are the line's to the last bit: in a to c
two columns each 1 m wide, in d two rows each 1 m high, in e two rings
about the axis of radii 0.3 and 0.5 m. No gas or heat crosses the faces
between the copies, so each copy is the line: the reference is the line's
solve of the same problem, made by the same code.

Both solves start with a 0.1 s step and run to 30 s at a relative
tolerance of 1e-6, the section first. Compared at every output time (every
3 s): the largest |T_section − T_line| over the cells; the outward mass flux
through the heated face against the line's, relative to the line's largest;
the largest pore pressure against the line's, relative to the line's
largest. Under the lumped law, with or without Darcy flow (a, b, d, e), the
two solves take the same accepted and rejected steps, and the temperatures
agree within 1e-8 K, the flux and the pressure within 1e-8. The dusty-gas
law's interface solve accepts a guess within 2e-10, so the net flux at a
nearly uniform face holds some 1e-6 of itself and the two solves' steps
may part: c is held to the tolerance, its temperatures within 1e-6 times the
line's largest, the flux and the pressure within 1e-5, each component's mass
per copy within 1e-4 of the line's largest of that component, and its
accepted steps within 5 % of the line's. The pores start above the outside
pressure because at that pressure the start is a knife-edge: the last bit
of the cell under the heated face decides the sign of the first pressure
difference there, and with it the first steps.

## V-GT-13a — two columns exchanging gas by lumped transfer are the line

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step from pores 1 % above the outside pressure._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 151 and 154 on both |
| rejected steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 24 and 22 on both |
| largest \|T_section − T_line\| over cells and output times | 1.171e-11 | — | 1.171e-11 | 1e-08 | yes | K; observed 1.0e-11 and 8.3e-11 K |
| largest \|outflow_section − outflow_line\| over the output times, relative to the line's largest | 1.614e-13 | — | 1.614e-13 | 1e-08 | yes | the outward mass flux through the heated face; observed 1.4e-13 and 2.6e-12 |
| largest \|peak pressure_section − peak pressure_line\| over the output times, relative to the line's largest | 2.509e-14 | — | 2.509e-14 | 1e-08 | yes | observed 2.2e-14 and 8.2e-13 |

![V-GT-13a outflow_history](assets/V-GT-13a/V-GT-13a_outflow_history.png)

![V-GT-13a difference_history](assets/V-GT-13a/V-GT-13a_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| reltol | 1.0e-6 |

## V-GT-13b — two columns moving gas by Darcy flow are the line

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step from pores 1 % above the outside pressure._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 205 and 249 on both |
| rejected steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 21 and 27 on both |
| largest \|T_section − T_line\| over cells and output times | 8.527e-12 | — | 8.527e-12 | 1e-08 | yes | K; observed 8.5e-12 and 1.0e-11 K |
| largest \|outflow_section − outflow_line\| over the output times, relative to the line's largest | 1.366e-13 | — | 1.366e-13 | 1e-08 | yes | the outward mass flux through the heated face; observed 1.2e-13 and 1.8e-13 |
| largest \|peak pressure_section − peak pressure_line\| over the output times, relative to the line's largest | 1.136e-15 | — | 1.136e-15 | 1e-08 | yes | observed 2.4e-15 and 1.7e-15 |

![V-GT-13b outflow_history](assets/V-GT-13b/V-GT-13b_outflow_history.png)

![V-GT-13b difference_history](assets/V-GT-13b/V-GT-13b_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| reltol | 1.0e-6 |

## V-GT-13c — two columns moving gas under the dusty-gas law are the line, to the tolerance

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step from pores 1 % above the outside pressure._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, \|section − line\| relative to the line's | 0 | — | 0 | 0.05 | yes | observed 0 and 0 (210 and 262 on both) |
| largest \|T_section − T_line\| over cells and output times, relative to the line's largest T | 1.168e-14 | — | 1.168e-14 | 1e-06 | yes | the relative tolerance; observed 5.1e-14 and 1.1e-12 |
| largest \|outflow_section − outflow_line\| over the output times, relative to the line's largest | 6.038e-14 | — | 6.038e-14 | 1e-05 | yes | the outward mass flux through the heated face; observed 1.1e-12 and 8.3e-11 |
| largest \|peak pressure_section − peak pressure_line\| over the output times, relative to the line's largest | 3.128e-15 | — | 3.128e-15 | 1e-05 | yes | observed 2.4e-14 and 8.6e-12 |
| largest \|m_section − m_line\| of the wood per copy, relative to the line's largest | 6.267e-14 | — | 6.267e-14 | 0.0001 | yes | observed 4.3e-13 and 8.1e-12 |
| largest \|m_section − m_line\| of the char per copy, relative to the line's largest | 6.383e-14 | — | 6.383e-14 | 0.0001 | yes | observed 4.4e-13 and 8.1e-12 |
| largest \|m_section − m_line\| of the gas per copy, relative to the line's largest | 6.678e-14 | — | 6.678e-14 | 0.0001 | yes | observed 2.0e-12 and 6.5e-11 |
| largest \|m_section − m_line\| of the air per copy, relative to the line's largest | 4.856e-14 | — | 4.856e-14 | 0.0001 | yes | observed 1.4e-12 and 4.7e-11 |

![V-GT-13c outflow_history](assets/V-GT-13c/V-GT-13c_outflow_history.png)

![V-GT-13c difference_history](assets/V-GT-13c/V-GT-13c_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| reltol | 1.0e-6 |

## V-GT-13d — a meridian section moving gas by Darcy flow, uniform along z, is the cylindrical line

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step from pores 1 % above the outside pressure._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 237 and 278 on both |
| rejected steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 26 and 32 on both |
| largest \|T_section − T_line\| over cells and output times | 6.48e-12 | — | 6.48e-12 | 1e-08 | yes | K; observed 3.4e-12 and 2.3e-10 K |
| largest \|outflow_section − outflow_line\| over the output times, relative to the line's largest | 2.995e-14 | — | 2.995e-14 | 1e-08 | yes | the outward mass flux through the heated face; observed 4.6e-14 and 6.9e-11 |
| largest \|peak pressure_section − peak pressure_line\| over the output times, relative to the line's largest | 2.112e-15 | — | 2.112e-15 | 1e-08 | yes | observed 2.5e-15 and 1.5e-12 |

![V-GT-13d outflow_history](assets/V-GT-13d/V-GT-13d_outflow_history.png)

![V-GT-13d difference_history](assets/V-GT-13d/V-GT-13d_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| reltol | 1.0e-6 |

## V-GT-13e — a meridian section moving gas by Darcy flow, uniform in r, is the planar line

_The reference is the line's solve of the same problem; both solves start with a 0.1 s step from pores 1 % above the outside pressure._

### Quantities of interest (n = 20)

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| accepted steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 205 and 249 on both |
| rejected steps, section − line | 0 | — | 0 | 0.5 | yes | must be equal; observed 21 and 27 on both |
| largest \|T_section − T_line\| over cells and output times | 1.023e-12 | — | 1.023e-12 | 1e-08 | yes | K; observed 3.5e-10 and 1.6e-11 K |
| largest \|outflow_section − outflow_line\| over the output times, relative to the line's largest | 7.886e-14 | — | 7.886e-14 | 1e-08 | yes | the outward mass flux through the heated face; observed 3.6e-11 and 3.4e-11 |
| largest \|peak pressure_section − peak pressure_line\| over the output times, relative to the line's largest | 2.413e-15 | — | 2.413e-15 | 1e-08 | yes | observed 1.1e-12 and 9.3e-13 |

![V-GT-13e outflow_history](assets/V-GT-13e/V-GT-13e_outflow_history.png)

![V-GT-13e difference_history](assets/V-GT-13e/V-GT-13e_difference_history.png)

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| dt | 0.1 |
| reltol | 1.0e-6 |
