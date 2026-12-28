# OpenFOAM: the finite cylinder of V-HC-08a

OpenFOAM's solution of V-HC-08a's problem, a finite cylinder cooled through
its side and its ends, at two resolutions, with the case directories that
produced it. No verification page reads these files. V-HC-08a is verified
against the exact product series; this record compares both codes with that
series. OpenFOAM's errors are recorded here, not gated.

- OpenFOAM-dev at commit `a953bced6f120f631b70b458074850c143b98a07`
  ([repository](https://github.com/OpenFOAM/OpenFOAM-dev)), platform
  `linux64GccDPInt32Opt`, one process.
- `foamRun` with the solid module (`solver solid;` in `controlDict`).
- `foamRun` SHA-256: `38e3da9499bba470d4b80e36a596b03f02340b53343bf0954fdcbd8b533451db`.
- `blockMesh` SHA-256: `d2e6671e46572a6d4ca6511caff5fcf53afc91421f9d99305d69dd6bf6c23a2d`.
- `provenance.json` records the binaries, the inputs' and outputs' SHA-256 and
  the runs.

| File(s) | What it holds |
|---|---|
| `wedge_cylinder/`, `wedge_cylinder_fine/` | The case directories as run: 20 × 20 and 40 × 40 cells in (r, z) |
| `wedge_cylinder_cells.csv`, `wedge_cylinder_fine_cells.csv` | At 40, 80 and 160 s, per cell in OpenFOAM's order (r fastest, then z): the volume centroid `x`, `y`, `z` [m], the volume [m³] of the 5° wedge cell and `T` [K], at ten significant digits |
| `wedge_cylinder_probes.csv`, `wedge_cylinder_fine_probes.csv` | At 40, 80 and 160 s, `T` [K] at the four probe points `x`, `y`, `z` [m] of the plane `y = 0`, as OpenFOAM writes it |

Each CSV has a names row and a units row. In OpenFOAM's coordinates `z` is
the axis and the radius is `hypot(x, y)`; a cell centre's `y` is zero to
round-off (below 1e-19 m).

## The case

A cylinder of radius R = 0.02 m and height 2H = 0.04 m (k = 0.5 W/(m·K),
ρ = 1000 kg/m³, c = 1000 J/(kg·K)) starts uniformly at 400 K and cools to
300 K through its side (h = 50 W/(m²·K)) and its ends (h = 100 W/(m²·K)).
The case solves the half above the mid-plane:
- **Mesh.** `blockMesh` builds a 5° wedge one cell thick from one block with
  the axis edge collapsed. Its corners lie at `y = ±x tan 2.5°`, so every
  face area and cell volume is the revolved one times the same factor
  `tan 2.5° / (2.5° in radians) = 1 + 6.3e-4`, which cancels in the
  conduction operator. `blockMesh` removes the collapsed faces: the `axis`
  patch has no face, and the cells on the axis are prisms. Nothing is
  evaluated on the axis.
- **Conditions.** `externalTemperature` with `h` and `Ta` on the side and the
  end; the mid-plane is a `symmetryPlane`, the wedge sides `wedge`.
- **Solid.** `heSolidThermo` with `constIsoSolid` transport, `eConst`
  thermodynamics and `rhoConst`.
- **Time.** Crank–Nicolson (`CrankNicolson 1`) at 0.05 s, 3200 steps;
  halving the step moves no cell value by more than 1.1e-5 K.
- **Linear solver.** `PCG` with `DIC` to an absolute tolerance of 1e-12.
- **Discretization.** `Gauss linear corrected`.
- **Outputs.** `writeCellCentres` and `writeCellVolumes` give each cell's
  volume centroid and volume; the `probes` function object samples `T` at
  every step with `cellPoint` interpolation.

The cell centres are volume centroids: in r the r-weighted centroid, which
is `(2/3) Δr` for a prism on the axis. The package's cell centres are the
centroids of the meridian section, so the cell values of the two codes are
not compared with each other. Each code is compared with the exact series
at its own centres, and both at the four probe points, which lie off the
mesh lines of both resolutions.

## Reproduce

In a copy of a case directory, with OpenFOAM-dev's `etc/bashrc` sourced:

```sh
blockMesh
foamRun
foamPostProcess -func writeCellCentres -time '40,80,160'
foamPostProcess -func writeCellVolumes -time '40,80,160'
```

The cells' CSV lists, at each time and in cell order, the internal fields
`C`, `Vc` and `T` of the time directories `40`, `80` and `160`, rounded to
ten significant digits. The probes' CSV lists the rows of
`postProcessing/probes/0/T` at 40, 80 and 160 s, with the points from its
header. The runs are deterministic: two runs of each case give byte-identical
fields, and `provenance.json` records the SHA-256 of the native fields and of
the extracted files.

## What the comparison found

The exact product series of V-HC-08a arbitrates; OpenFOAM's values are not a
reference for the package. Pyrolysis.jl solves V-HC-08a's deck (`box_mesh`
with `Cylindrical` coordinates, n × n cells, the mid-plane a symmetry tag) at
`abstol = reltol = 1e-8`. Its probe values are
`probe(sol, :T, (r, z); snapshot, interpolate = true)`. Each code's cell
values are compared with the series at its own cell centres; the L² norm is
weighted by the cells' volumes. Errors in K:

| t [s] | | Pyrolysis.jl 20 × 20 | 40 × 40 | ratio | OpenFOAM 20 × 20 | 40 × 40 | ratio |
|---|---|---|---|---|---|---|---|
| 40 | L² | 4.50e-2 | 1.13e-2 | 4.00 | 4.93e-2 | 1.23e-2 | 4.00 |
| | max | 8.58e-2 | 2.14e-2 | 4.00 | 9.55e-2 | 2.39e-2 | 4.00 |
| 80 | L² | 3.14e-2 | 7.84e-3 | 4.00 | 3.64e-2 | 9.11e-3 | 4.00 |
| | max | 6.84e-2 | 1.72e-2 | 3.98 | 9.07e-2 | 2.51e-2 | 3.62 |
| 160 | L² | 1.61e-2 | 4.03e-3 | 4.00 | 2.04e-2 | 5.10e-3 | 4.01 |
| | max | 2.32e-2 | 5.80e-3 | 4.00 | 5.12e-2 | 1.57e-2 | 3.26 |
| all | largest probe error | 7.59e-2 | 2.05e-2 | 3.69 | 1.67e-1 | 2.56e-2 | 6.50 |

The comparison holds Pyrolysis.jl to three conditions, met in both energy
forms:
1. its largest cell error falls by at least 3 between the two resolutions at
   each time: 4.00, 3.98 and 4.00;
2. its largest error over the four probe points and three times is at most
   1.5 times OpenFOAM's at each resolution: 0.46 at 20 × 20 and 0.80 at
   40 × 40;
3. that largest probe error falls by at least 2.5: 3.69.

The figures are those of the temperature form; in the enthalpy form every
error is within 1.3e-7 K of them and every ratio is the same to the digits
shown.

Both codes converge at second order. Pyrolysis.jl's errors are below
OpenFOAM's at every time and resolution: 0.79 to 0.91 of them in L², 0.37 to
0.90 in the maximum. At 80 and 160 s OpenFOAM's largest error lies in the
prism on the axis next to the mid-plane, compared at its r-weighted centroid
`(2/3) Δr`; there it falls by 3.6 and 3.3 rather than 4. The package's cells
on the axis have faces of zero area on it and take the mirror datum in their
gradient fits. OpenFOAM's wedge has no counterpart: its axis cells have no
face on the axis.

The second condition takes the largest error over the probe points, not a
ratio at each point. A single point's error can pass through zero:
OpenFOAM's error at (12.9, 15.4) mm on 40 × 40 is −2.5e-3 K at 80 s and
+9.0e-4 K at 160 s. Near such a crossing a ratio of the two codes' errors at
that point is unbounded. Without interpolation, the package's value at a
probe point is its cell's, off by up to 1.5 K at 20 × 20.
