# V-HC-06 — rectangle cooled on two sides, isotropic

**Tags:** `heat_conduction`, `convective_bc`, `two_dimensional`

**References:**

- Carslaw & Jaeger (1959) §3.11 (slab eigenfunction series); the rectangle's solution is the product of two of them

## Problem statement

A section L_x × L_z = 0.04 m × 0.02 m of a conductor (k = 0.2 W/(m·K),
ρ = 1000 kg/m³, c = 1000 J/(kg·K)), uniformly at Tᵢ = 473.15 K, convects
to T∞ = 293.15 K with h = 20 W/(m²·K) on its right (x = L_x) and top
(z = L_z) sides; the left and bottom sides are adiabatic. The conductivity
is k a_x along x and k a_z along z: isotropic in member a; in member b
PerAxis(4k, k, k), the material's first axis along x and its second along z
(grain_along(1; radial = 2)):

    member   (a_x, a_z)   Bi_x = hL_x/(k a_x)   Bi_z   Fo_x(600 s)   Fo_z(600 s)
    a        (1, 1)       4                     2      0.075         0.3
    b        (4, 1)       1                     2      0.3           0.3

In member b, L_x/√a_x = L_z: both directions diffuse at the same rate. The
problem separates, so the exact temperature is the product of two slab
series (exact/slab_series.jl), each with its own Biot and Fourier number:

  (T − T∞)/(Tᵢ − T∞) = θ(x/L_x, Fo_x) · θ(z/L_z, Fo_z),  Fo_• = α a_• t/L_•²

with 80 roots, machine-accurate from Fo = 1.1e-3 (Fo_x at 60 s is 7.5e-3 in
member a). A side's mean temperature is the factor at the side times the
other factor's mean over its slab.

The mesh is 2n × n uniform rectangles, the faces normal to the material's
axes, so no face has a tangential part: this case verifies the conduction
normal to the faces along each material axis and the convective sides;
V-MMS-06 verifies a frame oblique to the faces. Fields are compared
at the cell centroids, the L² norm weighted by the cell volumes; the sides'
means are the area-weighted face temperatures of the solve's per-tag series.
The expected spatial order is 2, every pair of the ladder within 0.1 of it.

## V-HC-06a — rectangle cooled on two sides, isotropic

### Quantities of interest (n = 80 cells along z (the mesh is 2n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error, t = 60 s | 0.003236 | 0 | 0.003236 | 0.1548 | yes | 3× observed 0.0516 K (n = 20) |
| L∞ cell-temperature error, t = 60 s | 0.009717 | 0 | 0.009717 | 0.4674 | yes | 3× observed 0.1558 K (n = 20) |
| mean right temperature, t = 60 s | 413.8 | 413.8 | 0.004841 | 0.2354 | yes | area-weighted face temperatures; 3× observed 0.07848 K (n = 20) |
| mean top temperature, t = 60 s | 416.8 | 416.8 | 0.005538 | 0.2689 | yes | area-weighted face temperatures; 3× observed 0.08962 K (n = 20) |
| L² cell-temperature error, t = 150 s | 0.002716 | 0 | 0.002716 | 0.1303 | yes | 3× observed 0.04342 K (n = 20) |
| L∞ cell-temperature error, t = 150 s | 0.006089 | 0 | 0.006089 | 0.2912 | yes | 3× observed 0.09706 K (n = 20) |
| mean right temperature, t = 150 s | 388.5 | 388.5 | 0.0002769 | 0.01397 | yes | area-weighted face temperatures; 3× observed 0.004655 K (n = 20) |
| mean top temperature, t = 150 s | 394.1 | 394.1 | 0.0009047 | 0.0441 | yes | area-weighted face temperatures; 3× observed 0.0147 K (n = 20) |
| L² cell-temperature error, t = 300 s | 0.002133 | 0 | 0.002133 | 0.1024 | yes | 3× observed 0.03413 K (n = 20) |
| L∞ cell-temperature error, t = 300 s | 0.003904 | 0 | 0.003904 | 0.1872 | yes | 3× observed 0.06241 K (n = 20) |
| mean right temperature, t = 300 s | 366.1 | 366.1 | 0.0008696 | 0.04158 | yes | area-weighted face temperatures; 3× observed 0.01386 K (n = 20) |
| mean top temperature, t = 300 s | 374.4 | 374.4 | 0.000303 | 0.01434 | yes | area-weighted face temperatures; 3× observed 0.00478 K (n = 20) |
| L² cell-temperature error, t = 600 s | 0.00138 | 0 | 0.00138 | 0.0663 | yes | 3× observed 0.0221 K (n = 20) |
| L∞ cell-temperature error, t = 600 s | 0.002135 | 0 | 0.002135 | 0.1025 | yes | 3× observed 0.03417 K (n = 20) |
| mean right temperature, t = 600 s | 342.5 | 342.5 | 0.001005 | 0.04818 | yes | area-weighted face temperatures; 3× observed 0.01606 K (n = 20) |
| mean top temperature, t = 600 s | 353.4 | 353.4 | 0.0002304 | 0.01106 | yes | area-weighted face temperatures; 3× observed 0.003687 K (n = 20) |

![V-HC-06a T_profiles](assets/V-HC-06a/V-HC-06a_T_profiles.png)

![V-HC-06a T_profiles_error](assets/V-HC-06a/V-HC-06a_T_profiles_error.png)

![V-HC-06a side_T_history](assets/V-HC-06a/V-HC-06a_side_T_history.png)

![V-HC-06a side_T_history_error](assets/V-HC-06a/V-HC-06a_side_T_history_error.png)

![V-HC-06a convergence](assets/V-HC-06a/V-HC-06a_convergence.png)

### Convergence

| cells along z (the mesh is 2n × n) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 10 | 0.1 | 0.01384 | 0.08846 | 0.1368 |
| 20 | 0.05 | 0.06013 | 0.02209 | 0.03417 |
| 40 | 0.025 | 0.3776 | 0.005521 | 0.00854 |
| 80 | 0.0125 | 2.346 | 0.00138 | 0.002135 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 2.001 (L2), expected 2.0.

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-10 |
| reltol | 1.0e-8 |

## V-HC-06b — rectangle cooled on two sides, conductivity 4.0k along x and 1.0k along z

### Quantities of interest (n = 80 cells along z (the mesh is 2n × n))

| QoI | value | exact | error | tolerance | within tol | provenance |
| --- | --- | --- | --- | --- | --- | --- |
| L² cell-temperature error, t = 60 s | 0.002672 | 0 | 0.002672 | 0.1279 | yes | 3× observed 0.04262 K (n = 20) |
| L∞ cell-temperature error, t = 60 s | 0.006742 | 0 | 0.006742 | 0.3165 | yes | 3× observed 0.1055 K (n = 20) |
| mean right temperature, t = 60 s | 435.7 | 435.7 | 0.0001608 | 0.007998 | yes | area-weighted face temperatures; 3× observed 0.002666 K (n = 20) |
| mean top temperature, t = 60 s | 416.5 | 416.5 | 0.005979 | 0.2899 | yes | area-weighted face temperatures; 3× observed 0.09665 K (n = 20) |
| L² cell-temperature error, t = 150 s | 0.002254 | 0 | 0.002254 | 0.1081 | yes | 3× observed 0.03603 K (n = 20) |
| L∞ cell-temperature error, t = 150 s | 0.004483 | 0 | 0.004483 | 0.215 | yes | 3× observed 0.07167 K (n = 20) |
| mean right temperature, t = 150 s | 414.4 | 414.4 | 0.0008011 | 0.03837 | yes | area-weighted face temperatures; 3× observed 0.01279 K (n = 20) |
| mean top temperature, t = 150 s | 393.1 | 393.1 | 0.001335 | 0.06474 | yes | area-weighted face temperatures; 3× observed 0.02158 K (n = 20) |
| L² cell-temperature error, t = 300 s | 0.001711 | 0 | 0.001711 | 0.08214 | yes | 3× observed 0.02738 K (n = 20) |
| L∞ cell-temperature error, t = 300 s | 0.002856 | 0 | 0.002856 | 0.1369 | yes | 3× observed 0.04562 K (n = 20) |
| mean right temperature, t = 300 s | 392.5 | 392.5 | 0.001072 | 0.05142 | yes | area-weighted face temperatures; 3× observed 0.01714 K (n = 20) |
| mean top temperature, t = 300 s | 372.4 | 372.4 | 7.407e-05 | 0.003747 | yes | area-weighted face temperatures; 3× observed 0.001249 K (n = 20) |
| L² cell-temperature error, t = 600 s | 0.0009589 | 0 | 0.0009589 | 0.04605 | yes | 3× observed 0.01535 K (n = 20) |
| L∞ cell-temperature error, t = 600 s | 0.001441 | 0 | 0.001441 | 0.06918 | yes | 3× observed 0.02306 K (n = 20) |
| mean right temperature, t = 600 s | 365.3 | 365.3 | 0.001032 | 0.04953 | yes | area-weighted face temperatures; 3× observed 0.01651 K (n = 20) |
| mean top temperature, t = 600 s | 349.8 | 349.8 | 4.229e-05 | 0.002028 | yes | area-weighted face temperatures; 3× observed 0.0006759 K (n = 20) |

![V-HC-06b T_profiles](assets/V-HC-06b/V-HC-06b_T_profiles.png)

![V-HC-06b T_profiles_error](assets/V-HC-06b/V-HC-06b_T_profiles_error.png)

![V-HC-06b side_T_history](assets/V-HC-06b/V-HC-06b_side_T_history.png)

![V-HC-06b side_T_history_error](assets/V-HC-06b/V-HC-06b_side_T_history_error.png)

![V-HC-06b convergence](assets/V-HC-06b/V-HC-06b_convergence.png)

### Convergence

| cells along z (the mesh is 2n × n) | h | wall (s) | L2 | Linf |
| --- | --- | --- | --- | --- |
| 10 | 0.1 | 0.01701 | 0.0615 | 0.09222 |
| 20 | 0.05 | 0.07461 | 0.01535 | 0.02305 |
| 40 | 0.025 | 0.4352 | 0.003836 | 0.005763 |
| 80 | 0.0125 | 2.716 | 0.0009589 | 0.001441 |

Wall time: median of up to five warm runs of problem construction and solve on one pinned core, after a discarded compiling run.

Observed order 2.001 (L2).

### Solver configuration

| setting | value |
| --- | --- |
| integrator | Rodas5P (default) |
| abstol | 1.0e-10 |
| reltol | 1.0e-8 |
