```@meta
CurrentModule = Pyrolysis
```

# Kernels and closures

Each kernel reads the derived state, the mesh topology and metrics, the
material and its boundary conditions, and adds face fluxes and cell sources
to a contributions buffer; the mesh closure sets the node velocities.
Reached through `Pyrolysis.Kernels` and `Pyrolysis.Closures` or
[`Pyrolysis.Internal`](internal.md).

## Kernels

```@docs
Kernels.ReactionKernel
Kernels.PhaseChangeKernel
Kernels.phase_change_exchange
Kernels.ConductionKernel
Kernels.gradient_support
Kernels.GasTransportKernel
Kernels.face_peclet
Kernels.gas_orthogonality
Kernels.dropped_conductance
Kernels.steady_direction
Kernels.ConvectedFrames
Kernels.HoopStretch
Kernels.DepthStretch
Kernels.face_map_gradient
Kernels.RadiativeTransferKernel
Kernels.MirrorBack
Kernels.OpenBack
Kernels.BeamSource
Kernels.consistent_radiation!
Kernels.radiation_crossing
Kernels.incoming_radiation
Kernels.arriving_radiation
Kernels.radiation_reach
Kernels.radiative_transfer_rows
Kernels.DIFFUSIVITY
Kernels.INTERFACE_FLOOR
Kernels.ThermalBoundaryKernel
Kernels.boundary_conductivity
Kernels.exchanging_faces
Kernels.HeldValue
Kernels.RelativeFluxKernel
Kernels.BoundaryPatch
Kernels.exposed_face
Kernels.van_albada
```

## Closures

```@docs
Closures.BalanceRowClosure
Closures.PotentialClosure
Closures.NodeDirections
Closures.nodes_at_rest
Closures.held_positions
Closures.LayerCorrection
Closures.LateralShrinkage
Closures.LateralStretch
Closures.Correction
Closures.PrescribedCorrection
Closures.bind_correction
Closures.residues
Closures.retained_volumes
Closures.vanishes
Closures.consistent_multipliers
Closures.correction!
Closures.rank_check
```
