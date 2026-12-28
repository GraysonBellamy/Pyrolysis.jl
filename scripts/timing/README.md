# Timing protocol

Wall times on this repository's development machine (Intel Core Ultra 7 155H:
performance cores 0–11 as hyperthread pairs, efficiency cores 12–19,
low-power cores 20–21) move by tens of percent with load, core type and
thermal state. Every timing in the guides, the gate records and the
cross-code comparisons follows this protocol so that it can be repeated and
judged afterwards.

## Rules

1. **One timed process at a time, pinned to CPU 1, with its sibling CPU 2
   idle.** CPUs 1–2 are a 4.8 GHz performance core. The drivers move
   themselves onto the efficiency cores (`quiet.keep_driver_off`) and block
   in `wait4` while a timed process runs.
2. **A quiet gate before every timed process:** one-minute load below 2, and,
   over 0.3 s, the sibling at most 5 % and the other cores on average at most
   10 % busy (`quiet.wait_quiet`). Nothing is compiled or built while a
   campaign runs; every environment is instantiated and precompiled first.
3. **Every run records its disturbance:** busy fractions of the timed core,
   its sibling and the rest over the run (from `/proc/stat`), involuntary
   context switches, the load and the package temperature before it. Runs are
   kept and judged on that record, never dropped silently.
4. **The machine configuration is recorded and checked:** AC power, turbo on,
   platform profile `performance`, the timed CPU a performance core
   (`quiet.environment`, `quiet.check_environment`).
5. **Warm-up, then repeats, then the median.** Julia: one discarded solve per
   problem type (compilation), then 5 solves when one takes under 1 s, 3 under
   10 s, otherwise 1, each after `GC.gc()`. External codes: one first pass per
   configuration (binary and page cache warm-up, and the duration that sizes
   the repeats), then fresh processes with the same 5/3/1 rule. Report the
   median with the range.
6. **Comparisons between commits are paired and interleaved** (`paired.py`):
   rounds A B, B A, A B, ..., so drift falls on both sides. Retired
   instructions (`benchmark/instructions`) are the load-independent second
   reading; steps, residuals and allocations must be reported beside any time.
7. **Times between codes are compared only at matched accuracy.** Every timed
   external run must reproduce the committed outputs byte for byte, so its time
   belongs to the computation whose error the comparison pages report.
   `pyrolysis_matched.jl` scores this code on the same curves and analytical
   references over its resolution ladder and looser solver tolerances, the
   counterpart of the external codes' coarser steps. A cost comparison reads
   both at the same error, never at the same mesh or tolerance.
8. **Measure commits, not working trees.** Run from clean detached worktrees
   (`git worktree add --detach`), and record the commit and tree.

## Running a campaign

```sh
# Clean checkouts of the commits to compare, environments built first:
git worktree add --detach ../wt_new <commit>
git worktree add --detach ../wt_base <commit>
for wt in ../wt_new ../wt_base; do
  (cd $wt && julia --project=test -e 'using Pkg; Pkg.instantiate(); using Pyrolysis' &&
   julia --project=benchmark/instructions -e 'using Pkg; Pkg.instantiate()')
done
(cd ../wt_new && julia --project=scripts/verification -e 'using Pkg; Pkg.instantiate(); using Pyrolysis')

# Then, on a quiet machine on AC power (about 2–3 hours for everything):
FDS=~/FDS/FDS6/bin/fds GPYRO=/path/to/gpyro THERMAKIN=docs/refs/thermakin_build/thermakin \
  scripts/timing/campaign.sh OUTDIR ../wt_new ../wt_base
```

The steps, each serial and pinned:

| step | what | output |
|---|---|---|
| `recheck` | warm solves of `test/gates/performance_recheck.jl`, 3 paired rounds | `recheck/`, `paired_runs.jsonl` |
| `instructions` | retired instructions of `benchmark/instructions`, 1 paired round | `instructions/` |
| `ttfx` | first-solve latency of `test/gates/ttfx.jl`, 2 paired rounds | `ttfx/` |
| `external` | FDS, Gpyro V2 and ThermaKin2Ds on every matched deck at all seven levels | `external/external_summary.csv` |
| `matched` | this code on the matched cases' curves over its ladder, at the report tolerances and 10×, 100×, 1000× looser | `matched/matched_{times,errors}.csv` |

The other committed reference decks are timed by `external.py --deck-runs`,
for example `fds:test/verification/reference/fds/custom/*.fds`. The verification pages'
`wall (s)` columns come from
`scripts/verification/run_reports.jl --timings=true`, which applies the same
repeat rule. Run it pinned on the same quiet machine with `taskset -c 1`.

The executables: FDS is the official 6.11.1 Linux bundle. Gpyro V2 and
ThermaKin2Ds are built as described in
`test/verification/reference/matched/README.md` and
`test/verification/reference/matched/build_thermakin.sh`. Their hashes must
equal the provenance files beside the matched data. `external.py` records them.

## The linear solve of a two-dimensional deck

`douglas_fir_section_run.jl` makes one run of the Douglas fir section of
`examples/douglas_fir_deck.jl`, on a fixed mesh or, with `--moving`, on one that
moves with the solid.

The fixed run times the solve in its parts (`setup`, the first residual and
Jacobian, the solve) and prints its counts, its linear solver and its resident
peak.

The moving run solves the section with its bottom held and its columns through
its depth, by the mesh's own linear solver (`SplitUMFPACK`), and reads the solve
as it goes without changing a bit of it: a recorder around the linear solver
forms every solution's residual against the matrix it was asked to solve, and an
observer reads the mesh at every accepted step. Beside the fixed run's figures it
prints the largest row tilt, dropped conductance and alternation of the rows, the
least corner fraction, the columns' thickness at the end, and the linear solve's
products, whole factorizations and largest residuals; one `MARK` line of
`key=value` pairs at 1, 10, 30, 60, 120, 300 and 600 s, where they lie within the
run, and at its end, with the wall time, the counts, the factors' entries and the
resident peak so far; and one `END` line. It exits 3 where the largest relative
residual `‖W x − b‖/‖b‖` of a linear solve is not below 1e-8, a residual is not
finite, the recorder's count of solves is not the solver's, or no residual above
zero was recorded between two marks; and 4 where the solve does not end `Success`
at the end time. Its output times are one second apart, or `S` seconds with
`--output-every S`. The section at 100 × 50 cells over 600 s, an output every
10 s:

```sh
OPENBLAS_NUM_THREADS=1 taskset -c 1 julia --project=test --startup-file=no \
    --threads=1 scripts/timing/douglas_fir_section_run.jl 100 50 600 10 \
    --moving --output-every 10
```

With `--unit-costs` beside `--moving`, the run makes the same solve and, once it has
read the solve's resident peak, measures at the solve's last state the bytes its
arrays hold, `setup` again, compiled, one residual and one Jacobian with the bytes
each allocates, the Jacobians' share of the solve's wall, and the parts of the linear
solve on its last matrix: each block's factorization on its analysis and afresh, a
solve and a product with the union. Each time is the least and the median of its
repeats. The resident peak of the `END` line is the solve's own; the process's grows
past it with the second `setup` and the second Jacobian.

`factorization_regression.jl` holds the linear solve of the fixed section to the
figures below: it solves the section at 40 × 20 cells over 600 s at a pressure
tolerance of 10 Pa under the default policy, checks the solver's counts against
the ones it records, and times the solve's unit costs at the last state. Both
headers give their arguments and every line they print. Run each pinned and
alone, by the rules above:

```sh
OPENBLAS_NUM_THREADS=1 taskset -c 1 julia --project=test --startup-file=no \
    --threads=1 scripts/timing/factorization_regression.jl
```

Recorded on the machine above, CPU 1 with its sibling idle, platform profile
`performance` on AC power with turbo on, one BLAS thread and one Julia thread,
Julia 1.13.0 with the SuiteSparse 7.10.1 bundled with it:

| figure | value |
|---|---|
| linear solver | `StructuredUMFPACK` |
| accepted / rejected steps | 1377 / 50 |
| the union of the matrices' patterns the solver factors on: its growths; its entries after the last growth | 194; 486,400 |
| fill of the final factor (entries of L and U) | 1,722,628 |
| relative residual of a solve with the final factor | 2.2e-14 |
| refactorization, median of 5 | 39.0 ms |
| back-solve, median of 5 | 1.99 ms |
| `residual!`, median of 5 | 2.31 ms |
| `jacobian!`, median of 5 | 47.0 ms |
| analysis and factorization afresh, median of 5 | 47.9 ms |
| the solve's wall | 230 s |

The script fails a run whose solver or counts differ from these, or whose
relative residual exceeds 1e-12. A later run on this machine under these rules
is set against the rest: the fill within 2 % and the refactorization and
back-solve medians within 10 %.
