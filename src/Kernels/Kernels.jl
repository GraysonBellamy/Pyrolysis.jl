"""
	Kernels

Physics kernels. Each kernel reads the derived
state, the mesh topology and metrics, the material and its boundary
conditions, and adds face fluxes and cell sources to a
[`Contributions`](@ref) buffer; the assembler turns those into row
derivatives. Face fluxes are per unit area along the face normal; the
assembler scatters `±F_f A_f` into the two cells of each face.
"""
module Kernels

using StaticArrays
using LinearAlgebra: I, dot, det, tr, issymmetric, isposdef, eigen, SymTridiagonal
using ForwardDiff: ForwardDiff, value
using ..Materials
using ..BoundaryConditions
import ..BoundaryConditions
using ..BoundaryConditions: BoundaryState, solve_boundary_temperature!
using ..Properties:
    guarded_harmonic_mean, FACE_MEAN_GUARD, transport_coefficients, closed_transport_channel
using ..Properties: conductivity_of_fractions, mixing_volume_fractions, MU_FLOOR
using ..States: CONDUCTIVITY_FLOOR
using ..Physics:
    interface_flux,
    lumped_interface_flux,
    pore_half_flux,
    _pore_half_flux,
    _total_pressure_difference,
    bounded_transport_root,
    bracketed_transport_start,
    implicit_transport_root,
    primal,
    TransportFailure
using ..Physics:
    evaluate_reactions!, species_source_terms!, reaction_heat_source, apply_vapour_limits!
using ..Physics: moisture_content, phase_change_rate, phase_change_heat
using ..Meshes
using ..States
import ..States: _convect!, _convected_rows

include("contributions.jl")
include("reactions.jl")
include("phase_change.jl")
include("conduction.jl")
include("gas_transport.jl")
include("radiative_transfer.jl")
include("thermal_boundary.jl")
include("orientation.jl")
include("gas_boundary.jl")
include("gas_orientation.jl")
include("two_point.jl")
include("relative_flux.jl")

export Kernel, Contributions, reset!, contribute!, find_kernel
export ReactionKernel
export PhaseChangeKernel, phase_change_exchange
export ConductionKernel, with_mirror, cell_gradient, gradient_support
export face_conductivity
export FaceFrames, HeldFaces, held_faces, with_frames, axis_rows, axis_conductivities
export ConvectedFrames
export GasTransportKernel, face_peclet
export transport_rows, axis_weights, axis_coefficients, gas_orthogonality
export dropped_conductance
export exchanging_faces, steady_direction
export TwoPoint, with_two_point
export RadiativeTransferKernel, MirrorBack, OpenBack, consistent_radiation!
export radiative_transfer_rows, radiation_reach, incoming_radiation, arriving_radiation
export radiation_crossing, entry_face
export BeamSource
export DIFFUSIVITY, INTERFACE_FLOOR
export exposed_face
export BoundaryPatch, ThermalBoundaryKernel, boundary_energy_flux, boundary_condition
export conducted_flux, boundary_conductivity, solved_surface_fractions, bound_condition
export with_fresh_states
export RelativeFluxKernel, with_area_floors, van_albada

end # module Kernels
