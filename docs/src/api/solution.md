```@meta
CurrentModule = Pyrolysis
```

# Solution

See the User Guide's
[solution chapter](../guide/user_guide/09_solution-plotting.md) for
post-processing.

```@docs
PyrolysisSolution
Outputs.SolutionExtras
Outputs.ColumnSeries
SolverStatistics
GasDiagnostics
```

## Accessors

```@docs
get_gas_composition
get_boundary_exchange
succeeded
completed
get_profile
interior_events
displaced_residue
```

## Snapshots and fields in two or three dimensions

On a mesh of two or three dimensions the solution's arrays shaped by cells and
nodes are empty: it keeps its states as snapshots (the `snapshots` field), its
series per boundary tag at the output times, and the cell values of its
`probes`. The User Guide's
[saving section](../guide/user_guide/08_running-solver.md) and
[solution chapter](../guide/user_guide/09_solution-plotting.md) describe them;
[`write_vtk`](@ref) writes the snapshots for ParaView.

```@docs
SnapshotStore
snapshot
snapshot_times
open_snapshots
probe
line_profile
boundary_distribution
contour
```

## Conservation

```@docs
ConservationRecorder
conservation_audit
gas_species_audit
Outputs.ledger_rates
Outputs.live_inventories
```
