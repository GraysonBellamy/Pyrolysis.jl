"""
	Closures

How the node velocities of a moving mesh are determined. A closure turns the
cells' strain rates into algebraic rows, so every row of the system stays
local: on a line the discrete volume balance of each cell on the node
velocities, swept from the pinned node; on a mesh of more dimensions the
balances on one multiplier per cell, the node velocities the multipliers'
local function of least lumped-volume norm, along the mesh's columns or in
every direction no wall holds; or under verification a prescribed mesh
velocity. A correction moves the mesh relative to the solid,
the node velocities then being the solid's plus the correction's. A variable
cross section adds its two algebraic rows, the area and its lateral strain
rate, which close the volume balance laterally: on a line as a change of the
cross section, on a section of two dimensions as a uniform lateral stretch,
which also gives every node its velocity across the columns.
"""
module Closures

using StaticArrays
using SparseArrays: sparse
using LinearAlgebra:
    dot, norm, tr, rank, qr, cholesky, issuccess, Symmetric, Diagonal, BLAS, I
using ForwardDiff
using ..Materials
using ..Physics: volume_change_rate
using ..Meshes
using ..States
using ..Kernels: Contributions, DISTANCE_FLOOR_FRACTION

include("correction.jl")
include("balance.jl")
include("potential.jl")
include("lateral.jl")

export Closure, BalanceRowClosure, closure_rows!, consistent_velocities!, rank_check
export hold_components
export PotentialClosure, NodeDirections, consistent_multipliers, multiplier_rows!
export nodes_at_rest, held_positions
export Correction, NoCorrection, PrescribedCorrection, EquidistributionCorrection
export LayerCorrection, EQUIDISTRIBUTION_TIME, bind_correction, activation, correction!
export ActivationTime, ACTIVATION_TIME_FACTOR, estimates_layer_times, reset_layer_times!
export slot_gains!, switches
export layer_time_margin, estimate_layer_times!
export residues, retained_volumes, vanishes
export LateralShrinkage, LATERAL_CLAMP_WIDTH, chi_bar, lateral_rows, consistent_lateral
export LateralStretch

end # module Closures
