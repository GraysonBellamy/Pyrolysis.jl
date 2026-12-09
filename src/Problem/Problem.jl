"""
	Problem

Problem definition for the Pyrolysis.jl package.

This module provides:
- PyrolysisProblem type
- Initial condition specification and the initial fields at the cell centres
- Problem validation
"""
module Problem

using ..Materials
using ..BoundaryConditions
using ..Materials: n_reactions
using ..BoundaryConditions: ImpermeableBC
import ..Materials: n_components  # Import to extend
import ..Meshes
using ..Properties
using ..Physics

# Include subfiles
include("pyrolysis_problem.jl")
include("initial_conditions.jl")
include("regions.jl")
include("problem_validation.jl")

# Exports
export PyrolysisProblem, Region, Contact, trivial_contact

# Initial conditions
export initial_fields
export step_profile, linear_profile, gaussian_profile, tanh_profile

# Validation
export validate_problem, mass_conditions_at, held_components, resolve_axis

end # module Problem
