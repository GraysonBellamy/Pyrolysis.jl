"""
	BoundaryConditions

Concrete boundary-condition types for the Pyrolysis.jl package.

Holds the thermal / mass / pressure boundary-condition types, the type-stable
`BoundaryConditionSet` container, and the per-species ambient-concentration
helper.

It also holds the face-local, mesh-free evaluation of those conditions: the
surface energy balance of a boundary face (`solve_boundary_temperature!`) with
the flux and derivative of every thermal condition, the blowing models' effect
on a convective face (`BlowingFace`, `blowing_state`), the mass film and the
complete reservoir and species closures of the mass conditions, the heat-flux
decomposition for diagnostics, and the `BoundaryState` that records a converged
balance.

Depends on `Materials` for the abstract BC supertypes (`AbstractThermalBC`,
`AbstractMassBC`), the property-function
hierarchy, the component accessors, and physical constants, and on
`Properties` for the gas diffusivity of the blowing models.
"""
module BoundaryConditions

using ..Materials

include("boundary_conditions.jl")
include("face_parameters.jl")
include("boundary_state.jl")
include("blowing.jl")
include("boundary_fluxes.jl")
include("surface_balance.jl")

# Thermal boundary conditions
export AdiabaticBC, HeatFluxBC, ConvectiveBC, RadiativeBC, DirichletThermalBC
export CombinedThermalBC, RadiativeFluxBC
export AngularDistribution, Diffuse, Collimated, Cone

# Mass boundary conditions
export ImpermeableBC, MassFluxBC, GasReservoir, AmbientGasBC, MassTransferFilm, AnalogyFilm
export validate_gas_boundary, mass_film_flux, molar_film_flux

# Pressure boundary conditions (Darcy flow)
export NeumannPressureBC, ConvectivePressureBC

# Type-stable boundary-condition container
export BoundaryConditionSet, reads_time
export thermal_condition, mass_condition, check_condition_tags

# Parameters of position and time, and their binding at a face
export AtFace, FaceValue, bind_face, primal_face, face_dependent, face_bound, map_parameters

# Surface energy balance of a boundary face and its diagnostics
export BoundaryState
export solve_boundary_temperature!
export evaluate_bc_flux_and_derivative
export compute_boundary_heat_fluxes

# Blowing models evaluated at a face
export blowing_factor, BlowingFace, blowing_state, blowing_ratio

end # module BoundaryConditions
