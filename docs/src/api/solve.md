```@meta
CurrentModule = Pyrolysis
```

# Solving

[`solve`](@ref) integrates a problem in time; its keywords select the moving
mesh, the radiation model, deactivation, the energy state, tolerances, the
integrator policy and the linear solver, and observers. [`setup`](@ref) and
[`integrate`](@ref) split it for custom loops. The User Guide's
[solver chapter](../guide/user_guide/08_running-solver.md) documents every
option with examples, and
[parameter sweeps](../guide/user_guide/12_parameter-sweeps.md) covers the
sweep harness.

```@docs
solve(::PyrolysisProblem)
setup
integrate
PreparedProblem
parameter_sweep
Integration.lineage_references
```

## Integrator policies and the linear solve

```@docs
default_policy
rodas5p_policy
fbdf_policy
kencarp4_policy
StructuredKLU
StructuredUMFPACK
SplitUMFPACK
Integration.SPLIT_PRODUCTS
Integration.SPLIT_TOLERANCE
Integration.SPLIT_ACCEPT
Integration.bind_mesh_unknowns!
Integration.DomainCheck
Integration.transport_margin
Integration.domain_materials
Integration.inadmissible
Integration.consistent_state!
Integration.default_linear_solver
Integration.constraint_residual
Integration.bind_error_test!
Integration.below_absolute_zero
Integration.FAILURE_MEMORY_GROWTH
```

## The stops of a moving mesh

On a moving mesh of two or three dimensions `solve` ends where a live cell is
about to fold, and with gas transport where the two-point flux leaves out too
much of a face's conductance or the rows of the mesh alternate too far from
one column to the next; on a mesh that declares its columns its thickness
stop reads the lines of nodes along them.

```@docs
Integration.CORNER_FRACTION_LIMIT
Integration.least_corner_fraction
Integration.DROPPED_CONDUCTANCE_LIMIT
Integration.ROW_ALTERNATION_LIMIT
Integration.ColumnEnds
```

## The mesh correction

```@docs
NoCorrection
EquidistributionCorrection
ActivationTime
Integration.CORRECTION_BAND
```
