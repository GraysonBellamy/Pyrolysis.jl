"""
	Outputs

The solution: the saved times and, at each, the
fields reconstructed from the state through the state mapping and the
kernels; its accessors, among them the fields at points, along segments, on
boundary faces and at level sets; and the conservation ledger of the live region with
its per-step recorder and the audit that closes it.
"""
module Outputs

using LinearAlgebra: det, dot, norm, tr
using StaticArrays: SMatrix, SVector
using ..Meshes
using ..States
using ..States: state_length
using ..Materials: is_gas, has_gas, T_REF, gas_component_indices
using ..Physics: pore_state, TransportFailure
using ..BoundaryConditions: compute_boundary_heat_fluxes, BlowingFace, DirichletThermalBC
using ..Kernels
using ..Assembly
using ..Deactivation
using ..Closures: nodes_at_rest

include("gas_diagnostics.jl")
include("snapshots.jl")
include("locate.jl")
include("solution.jl")
include("conservation.jl")
include("accessors.jl")
include("probes.jl")
include("vtk.jl")

export GasDiagnostics, get_gas_composition, get_boundary_exchange, gas_species_audit
export PyrolysisSolution, SolutionExtras, SolverStatistics, series_tags
export succeeded, completed
export SnapshotStore, snapshot, snapshot_times, open_snapshots
export probe, line_profile, boundary_distribution, contour
export get_profile, interior_events, displaced_residue
export ConservationRecorder, conservation_audit, ledger_rates, live_inventories
export write_vtk

end # module Outputs
