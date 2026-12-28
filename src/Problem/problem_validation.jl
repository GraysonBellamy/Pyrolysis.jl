"""
Problem validation utilities.
"""

# ============================================================================
# Main Validation Function
# ============================================================================

"""
	validate_problem(problem::PyrolysisProblem) -> true

Validate a PyrolysisProblem for consistency, as `solve` does first. Throws
an error listing every check that failed:

1. The mesh's node positions are finite and match its nodes
2. Every reaction names components the material has
3. Boundary conditions are defined for all boundaries
4. The time span and the first step are valid
5. There is one initial concentration per component
6. Gas-bearing problems start with physical pore volume and complete boundary data

Setup additionally checks the pore-volume uncertainty margin and matrix support.
"""
function validate_problem(problem::PyrolysisProblem)
    problem = resolve_axis(problem)
    errors = String[]
    append!(errors, validate_mesh(problem.mesh))
    append!(errors, validate_material_for_problem(problem.material))
    append!(errors, validate_boundary_conditions(problem))
    append!(errors, validate_tspan(problem.tspan, problem.dt_initial))
    append!(errors, validate_initial_condition_funcs(problem))
    # Pore reconstruction depends on valid geometry and initial fields.
    isempty(errors) && append!(errors, validate_initial_pore_state(problem))

    if !isempty(errors)
        error_msg = "Problem validation failed with $(length(errors)) error(s):\n"
        for (i, err) in enumerate(errors)
            error_msg *= "  $i. $err\n"
        end
        error(error_msg)
    end
    return true
end

# ============================================================================
# Component Validation Functions
# ============================================================================

"""
	validate_mesh(mesh) -> Vector{String}

Validate mesh structure.
"""
function validate_mesh(mesh)
    errors = String[]
    topo = mesh.topology
    if length(mesh.positions) != Meshes.n_nodes(topo)
        push!(
            errors,
            "Mesh has $(length(mesh.positions)) node positions for $(Meshes.n_nodes(topo)) nodes",
        )
    end
    all(p -> all(isfinite, p), mesh.positions) ||
        push!(errors, "Mesh node positions are not all finite")
    return errors
end

"""
	validate_material_for_problem(material) -> Vector{String}

Validate material for use in a problem.
"""
function validate_material_for_problem(material)
    errors = String[]

    NC = n_components(material)

    # Must have at least one component
    if NC < 1
        push!(errors, "Material must have at least one component")
    end

    # Check reactions reference valid components
    for (i, rxn) in enumerate(material.reactions)
        idx = rxn.reactant
        (idx < 1 || idx > NC) && push!(
            errors,
            "Reaction $i ($(rxn.name)): reactant index $idx out of range [1, $NC]",
        )
        for (idx, _ν) in rxn.products
            (idx < 1 || idx > NC) && push!(
                errors,
                "Reaction $i ($(rxn.name)): product index $idx out of range [1, $NC]",
            )
        end
    end

    return errors
end

"""
	validate_boundary_conditions(problem) -> Vector{String}

Validate that the boundary conditions name boundary tags of the mesh only (a
tag they leave unnamed is adiabatic and impermeable) and that every gas
boundary is complete at the start of the time span.
"""
function validate_boundary_conditions(problem)
    errors = String[]
    bc_set = problem.bc_set
    _validate_boundaries!(errors, problem.mesh, bc_set)

    t = problem.tspan[1]
    for tag in keys(bc_set.mass), bc in mass_conditions_at(problem.mesh, bc_set, tag, t)
        try
            validate_gas_boundary(bc, problem.material, t)
        catch err
            push!(errors, sprint(showerror, err))
        end
    end

    return errors
end

"""
	mass_conditions_at(mesh, bc_set, tag, t)

The mass condition `bc_set` gives `tag`, once; where it has
[`AtFace`](@ref) parameters, the condition bound at each of the tag's faces,
at its reference centre and the time `t` (none when the mesh lacks the tag).
"""
function mass_conditions_at(mesh, bc_set, tag::Symbol, t)
    bc = mass_condition(bc_set, tag)
    face_dependent(bc) || return (bc,)
    tag in Meshes.boundary_tags(mesh.topology) || return ()
    centers = Meshes.reference_face_centers(mesh)
    return [bind_face(bc, centers[f], t) for f in Meshes.boundary_faces(mesh.topology, tag)]
end

# The boundary conditions name boundary tags of the mesh only.
function _validate_boundaries!(errors, mesh, bc_set)
    try
        check_condition_tags(bc_set, Meshes.boundary_tags(mesh.topology))
    catch err
        err isa ArgumentError || rethrow()
        push!(errors, err.msg)
    end
    return errors
end

"""
	validate_tspan(tspan, dt_initial) -> Vector{String}

Validate time span and initial timestep.
"""
function validate_tspan(tspan, dt_initial)
    errors = String[]

    t_start, t_end = tspan

    if t_start >= t_end
        push!(errors, "Invalid time span: t_start ($t_start) >= t_end ($t_end)")
    end

    if t_start < 0
        push!(errors, "Negative start time: t_start = $t_start")
    end

    if dt_initial <= 0
        push!(errors, "Non-positive initial timestep: dt_initial = $dt_initial")
    end

    if dt_initial > (t_end - t_start)
        push!(
            errors,
            "Initial timestep ($dt_initial) larger than time span ($(t_end - t_start))",
        )
    end

    return errors
end

"""
	validate_initial_condition_funcs(problem) -> Vector{String}

Validate initial condition functions match component count.
"""
function validate_initial_condition_funcs(problem)
    errors = String[]

    NC = n_components(problem.material)

    # Check ξ_initial length
    if length(problem.ξ_initial) != NC
        push!(
            errors,
            "Number of initial concentration functions ($(length(problem.ξ_initial))) doesn't match component count ($NC)",
        )
    end

    return errors
end

"""Check actual initialized gas-bearing cells, independently of mobility; a
cell whose region holds no gas has no pore state to check."""
function validate_initial_pore_state(problem)
    errors=String[]
    material=problem.material
    has_gas(material) || return errors
    NC=n_components(material)
    length(problem.ξ_initial)==NC || return errors
    held=held_components(problem)
    gas=findall(is_gas, material.components)
    for (i, z) in enumerate(cell_centers(problem.mesh))
        held===nothing || held[first(gas), i] || continue
        T=Float64(problem.T_initial(z))
        ξ=ntuple(j->Float64(problem.ξ_initial[j](z)), NC)
        φ=1-Properties.skeletal_volume_fraction(ξ, T, material)
        if !(φ>=2Physics.POROSITY_FLOOR)
            push!(
                errors,
                "cell $i: gas-bearing material needs positive initial physical pore volume in the guard identity region (raw φ=$φ)",
            )
        end
        domain=Properties.transport_domain(ξ, T, material)
        domain.admissible || push!(
            errors,
            "cell $i: $(domain.outcome), matrix occupancy $(domain.q), skeletal occupancy $(domain.skeletal); supply applicable endpoint data or stay in the declared matrix domain",
        )
    end
    return errors
end
