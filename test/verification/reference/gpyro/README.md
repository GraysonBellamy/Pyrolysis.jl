# Gpyro reference data

The matched comparisons with Gpyro V2 revision
`bff0126c68f2a35c084ef04490ae327185f281a3`, native-input runs retained with
their inputs, native outputs, refinements and cost, are in
[`../matched/`](../matched/README.md). This directory keeps two further Gpyro
V2 records: one output read by the burnout gradient gates, and Gpyro's
solution of V-GT-10c's steady Darcy problem, which no page reads.

## vbo01 — V-BO-01 (MaCFP PMMA gasification, 50 kW/m²)

`vbo01_gpyro_v2_pmma.csv` is the **Gpyro V2** (
<https://github.com/Gedeben/GPYRO-V2>) run made here on the authors' MaCFP
PMMA deck (`PMMA.data` in that repository: 5.9 mm PMMA on 12 mm Kaowool,
50 kW/m², power-law k(T) and c(T) fits), unmodified. Gpyro V2 was built from
that repository without a system gfortran:

```
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e GPYRO_FCOMPL_GNU=gfortran \
  -v $PWD:/gp -w /gp/build/linux gcc:14 \
  bash -c "mkdir -p gpyro && cd gpyro && make -j8 -f ../../Makefile_gpyro gnu_linux"
```

and run from the deck's directory with `OMP_NUM_THREADS=1 gpyro PMMA.data`. The
first header row names the columns; column 2 (`001_MLR`) is the mass loss rate
in **g m⁻² s⁻¹**, column 6 the remaining thickness in m, columns 3–5 the
temperatures (°C) at the surface, 12 mm and 17.9 mm. This file is not a
matched V-BO-01 dataset: native gas transport, burnout and surface
closures differ, and escaped mass loss is not our gas-generation observable.
The retained file does not identify the source commit
or executable hash used for this run, so it must not be attributed to a
specific V2 revision. The source inspected for the comparison audit is
`bff0126c68f2a35c084ef04490ae327185f281a3`; that inspection does not establish
that this revision produced the CSV.

## vgt10c — V-GT-10c (steady Darcy flow through a rectangle, κ_x/κ_z = 10)

`vgt10c/` holds Gpyro V2's solution of V-GT-10c's problem on four grids, with
the decks that produced it. No verification page reads these files and
nothing is gated on them. V-GT-10c is verified against the exact series of
`test/verification/exact/darcy_series.jl`; this record compares Gpyro with the same series,
which arbitrates any disagreement between the two codes.

- Gpyro V2 at revision `bff0126c68f2a35c084ef04490ae327185f281a3`, the
  matched study's executable (SHA-256
  `65d6891bd87ec5f9eeee08dbe7e6ef21ef43970bdbc6fa570bb13ccd665b1fd0`, as in
  `../matched/gpyro_provenance.json`), one thread.
- `vgt10c/provenance.json` records the executable, the problem's parameters,
  the generator of the decks and, for each run, its time step, steps, wall
  time, peak memory, steady check, exit status and the SHA-256 of its deck
  and samples.

| File(s) | What it holds |
|---|---|
| `vgt10c/vgt10c_<2n>x<n>.data`, n = 8, 16, 32, 64 | The deck as run: 2n × n intervals |
| `vgt10c/vgt10c_<2n>x<n>_samples.csv` | One row per node, x fastest, then z from the sealed bottom upward: `x_m`, `z_m` [m] and the absolute pressure `p_Pa` [Pa] at the last dump, 0.01 s |
| `vgt10c/provenance.json` | The runs and their inputs, as above |

### The case

The rectangle W = 0.02 m by H = 0.01 m, z from its sealed bottom, its left
side, right side and top held at p₀ = 1e5 Pa; one gas (M = 0.029 kg/mol,
μ = 2e-5 Pa·s) at 300 K in pores of porosity 0.5; κ_x = 1e-11 m²,
κ_z = 1e-12 m²; the uniform source S = 1.1801725 kg/(m³·s) puts the
series' peak, at (W/2, 0), at 1.001 p₀.
- **Grid.** `NCELLX = 2n + 1`, `NCELLZ = n + 1`, `HALF_CELLS_AT_BC = .TRUE.`:
  Gpyro's nodes lie on the grid's vertices, those on the boundary with half
  cells. Gpyro's z points down from the top face.
- **Gas.** `M = 29`, `SIGMA = 3.965473809316032` and `EPSOK = 100` make
  Gpyro's D12·P equal μRT/M to round-off, so its Darcy flux is the
  package's. `PERMX = 1e-11` and `PERMZ = 1e-12` m².
- **Source.** Gpyro has no volumetric gas source. The zero-order reaction
  A → B with E = 0 (`R0` 1000 and 500 kg/m³, `RS0` 2000 and 1000 kg/m³, so
  both have porosity 0.5 and both take the same permeabilities) releases
  `Z R0(A) (1 − R0(B)/R0(A))` = S; Gpyro's `GOMEGA3` output reads
  1.18017251 along the centre column and at a corner.
- **Conditions.** `PRES = 1e5` Pa on the left, the right and the top; on
  the bottom `PRES < 0` with `MDOTPP = 0`, a sealed face.
  `FIX_DOMAIN_TEMPERATURE` holds 300 K and gravity is off.
- **Steady state.** Gpyro marches to it in time: dt such that
  D_x dt/dx² = 2 (D_x = κ_x p₀/(φμ) = 0.1 m²/s), to 0.01 s, 27 times the
  slowest decay time; `PTOL = 1e-9` and `NTDMA_ITERATIONS = 3000`. Between
  the last two dumps, at 0.009 and 0.01 s, no node moves by more than
  1.7e-5 Pa, under 0.2 % of the smallest error below.

### Reproduce

In a directory holding a deck, run `OMP_NUM_THREADS=1 gpyro
vgt10c_32x16.data`. Gpyro writes one `PRESSURE` profile along x per row of
nodes, `vgt10c_32x16_profile_01_KK_PRESSURE.csv` with K = 1 … n + 1 from the
top (in two dimensions Gpyro takes the row's depth from `PROFILE_COORD2`):
its first line holds the nodes' x, each further line a dump, the time then
P − P₀ at each node in `E16.9`. A samples file holds the last line of each
profile: `p_Pa` is 100000 plus that value, written as the exact decimal, at
z = H − (K − 1) H/n. Gpyro names a profile's file by its index in two
digits, so profiles past the 99th share one file name; one profile per row
keeps every grid here within that, 65 at n = 64.

### What the comparison found

The exact series arbitrates; Gpyro's values are not a reference for the
package. Gpyro's nodes include the boundary, where p is held, and the
package's cell centres lie off it, so the two codes' values are not compared
with each other: each is compared with the series at its own points. The L²
norm is weighted by the control volumes, half cells on Gpyro's boundary
nodes. Gpyro's outflows are rebuilt from its field with its own face rule:
the mass balance of each node held at p₀ (a corner's split evenly between
the top and its side). They sum to S W H within 1.1e-7 of it, and the balance
of every other node closes to within 4.4e-6 of its own source, the residue of
the pressure iteration's tolerance and of the nine written digits. The
package's figures are those of V-GT-10c's own ladder.

| n | Gpyro L∞ [Pa] | L² [Pa] | Pyrolysis.jl L∞ [Pa] | L² [Pa] | Gpyro top outflow | Gpyro each side | Pyrolysis.jl top outflow, magnitude | Gpyro `MLR` against S W H |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.600 | 0.292 | 2.89 | 0.967 | +6.76 % | −1.40 % | 5.23 % | −12.2 % |
| 16 | 0.153 | 0.0755 | 0.865 | 0.262 | +2.05 % | −0.425 % | 1.67 % | −6.19 % |
| 32 | 0.0385 | 0.0191 | 0.232 | 0.0672 | +0.602 % | −0.125 % | 0.507 % | −3.12 % |
| 64 | 0.00964 | 0.00479 | 0.0600 | 0.0169 | +0.173 % | −0.0358 % | 0.149 % | −1.57 % |

Gpyro's pressure errors fall at second order (L∞ 1.97, 1.99, 2.00; L² 1.95,
1.98, 1.99), the largest at x = W/2, about 0.75 H above the sealed bottom,
where Gpyro's field lies below the series. Its outflows converge at 1.72,
1.77 and 1.80, the package's at 1.65, 1.72 and 1.77: both are held below 2 by
the two corners where an open side meets the open top. No node lies below
p₀.

Two properties of Gpyro's scheme bear on these figures. At a face beside a
boundary node Gpyro weights the harmonic mean of K P/c by the control
volumes' widths, 2/3 toward the inner node, though the face lies midway
between the nodes; at this problem's rise of 0.1 % of p₀ the values of K P/c
on the two sides of a face differ by less than 1e-3, and the same scheme with the weight 1/2 moves
L∞ by 0.22 to 0.34 %. Gpyro's native boundary flux copies the first
interior face's onto the boundary face, so `MLR`, which sums it over every
boundary node, is first order low (order 0.98 to 0.99).
