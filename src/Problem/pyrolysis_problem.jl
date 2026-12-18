"""
The PyrolysisProblem type.
"""

# ============================================================================
# PyrolysisProblem Type
# ============================================================================

"""
	PyrolysisProblem{M,Mat,BCS,FT,Fξ,R,I,O}

Complete specification of a pyrolysis simulation problem.

# Type Parameters
- `M`: Mesh type
- `Mat`: Material type
- `BCS`: BoundaryConditionSet type
- `FT`: Initial temperature function type
- `Fξ`: Initial concentration functions type
- `R`, `I`: Regions and interfaces types
- `O`: Orientation type

# Fields
- `mesh::M`: The computational mesh
- `material::Mat`: Material definition with components and reactions
- `bc_set::BCS`: BoundaryConditionSet with all boundary conditions
- `T_initial::FT`: Initial temperature function z -> T(z)
- `ξ_initial::Vector{Fξ}`: Initial concentration functions [z -> ξⱼ(z)]
- `tspan::Tuple{Float64,Float64}`: Simulation time span (t_start, t_end)
- `dt_initial::Float64`: Initial timestep [s]
- `output_times::Vector{Float64}`: Times at which to save output
- `regions::R`, `interfaces::I`: the regions and the contacts between them, or
  `nothing`
- `orientation::O`: the material's orientation on a mesh of two or three
  dimensions (a frame, or a function of the reference position returning
  one), or `nothing`

# Example
```julia
bc_set = BoundaryConditionSet(
	thermal = (top = HeatFluxBC(50e3), bottom = AdiabaticBC()),
	mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)

problem = PyrolysisProblem(
	mesh = uniform_mesh(0.01, 100),
	material = pmma,
	bc_set = bc_set,
	T_initial = z -> 300.0,
	ξ_initial = [z -> 1190.0, z -> 0.0],
	tspan = (0.0, 100.0)
)
```
"""
struct PyrolysisProblem{M,Mat,BCS,FT,Fξ,R,I,O}
    mesh::M
    material::Mat
    bc_set::BCS
    T_initial::FT
    ξ_initial::Vector{Fξ}
    tspan::Tuple{Float64,Float64}
    dt_initial::Float64
    output_times::Vector{Float64}
    regions::R
    interfaces::I
    orientation::O
end

"""
	resolve_axis(problem) -> PyrolysisProblem

`problem` with its material along a material axis ([`along_axis`](@ref)),
every other field as it is: the problem `setup` and `validate_problem` work
on. On a line, the axis the line declares. On a mesh of more than one
dimension, the first axis of the problem's orientation: there the conduction
and thermal boundary kernels mix the conductivity along each axis themselves,
and the material's scalar conductivity, which the derived state holds, is the
one along the first axis. `problem` itself when the material has no
[`PerAxis`](@ref) property. Refused when it has one and the line declares no
axis or the problem gives no orientation, and on a mesh of more than one
dimension where a permeability or gas transfer coefficient per axis is not
identically zero: the gas transport there reads one set of transport
coefficients per cell.
"""
function resolve_axis(problem::PyrolysisProblem)
    material = problem.material
    per_axis(material) || return problem
    topo = problem.mesh.topology
    axis = topo isa Meshes.MeshTopology{1} ? topo.material_axis : _oriented_axis(problem)
    if axis === nothing
        c = first(c for c in material.components if Materials._per_axis(c))
        where_ =
            topo isa Meshes.MeshTopology{1} ?
            "the line declares no material axis: line_mesh(x; material_axis = 1, 2 or 3)" :
            "on a mesh of more than one dimension the problem gives the material's " *
            "orientation: PyrolysisProblem(...; orientation = ...)"
        throw(
            ArgumentError(
                "component :$(c.name) of material $(material.name) has a property per " *
                "material axis, and $where_",
            ),
        )
    end
    return PyrolysisProblem(
        problem.mesh,
        along_axis(material, axis),
        problem.bc_set,
        problem.T_initial,
        problem.ξ_initial,
        problem.tspan,
        problem.dt_initial,
        problem.output_times,
        problem.regions,
        problem.interfaces,
        problem.orientation,
    )
end

# The axis a problem on a mesh of more than one dimension is set up along: the
# first, where it gives an orientation; `nothing` without one. A permeability
# or gas transfer coefficient per axis is refused unless it vanishes along
# every axis: such a material moves gas, and the gas transport on such a mesh
# reads one set of transport coefficients per cell.
function _oriented_axis(problem::PyrolysisProblem)
    for c in problem.material.components
        Materials._per_axis(c) || continue
        for (what, p) in (
            "permeability" => c.permeability,
            "gas transfer coefficient" => c.gas_transfer_coeff,
        )
            p isa PerAxis &&
                !identically_zero(p) &&
                throw(
                    ArgumentError(
                        "component :$(c.name) of material $(problem.material.name) has a " *
                        "$what per material axis, and on a mesh of more than one dimension " *
                        "the gas transport reads one $what per cell",
                    ),
                )
        end
    end
    return problem.orientation === nothing ? nothing : 1
end

# ============================================================================
# Constructors
# ============================================================================

"""
	PyrolysisProblem(; mesh, material, bc_set::BoundaryConditionSet,
					 T_initial=z->300.0, ξ_initial=nothing, regions=nothing,
					 interfaces=nothing, orientation=nothing, tspan, dt_initial=1e-4,
					 output_times=Float64[])

Create a PyrolysisProblem. Radiative heating, convective coupling and ambient
temperatures are carried by `bc_set` (`RadiativeFluxBC`, `ConvectiveBC`,
`RadiativeBC`).

# Arguments
- `mesh`: The computational mesh
- `material`: Material definition
- `bc_set`: BoundaryConditionSet with all boundary conditions
- `T_initial=z->300.0`: Initial temperature function
- `ξ_initial=nothing`: Initial concentration functions (defaults from material)
- `regions=nothing`: a named tuple of [`Region`](@ref)s, which then give the
  initial concentrations in place of `ξ_initial`
- `interfaces=nothing`: a named tuple of [`Contact`](@ref)s between regions,
  by interface name; the problem's `mesh` is then the given mesh with each
  interface's interior faces tagged with its name
- `orientation=nothing`: on a mesh of two or three dimensions, the frame of
  the material's three axes (in priority order: for wood the grain, the radial
  and the tangential axis) at each reference position: a 3 × 3 matrix whose
  columns are the axes in the mesh's directions followed by the one it does
  not resolve, the same everywhere, or a function of the position (an
  `SVector`) returning one, such as [`grain_along`](@ref) and
  [`rings_about`](@ref) give. `setup` evaluates it at every face centre and
  refuses a frame that is not orthonormal to within `1e-8`; it needs a fixed
  mesh (`use_ale = false`). A line takes none: its material runs along the
  axis its mesh declares, `line_mesh(x; material_axis)`
- `tspan`: Simulation time span (required)
- `dt_initial=1e-4`: Initial timestep
- `output_times=Float64[]`: Times to save output (auto-generated if empty)

A problem rebuilt from the fields of another passes `regions =
problem.regions`, `interfaces = problem.interfaces` and `orientation =
problem.orientation` with the other fields, and `ξ_initial` only when
`regions` is `nothing`.

# Example
```julia
bc_set = BoundaryConditionSet(
	thermal = (top = HeatFluxBC(50e3) + RadiativeBC(ε = 0.9, T_inf = 300),
	           bottom = AdiabaticBC()),
	mass    = (top = AmbientGasBC(GasReservoir(P=0., T=300.)), bottom = ImpermeableBC()),
)

problem = PyrolysisProblem(
	mesh = mesh,
	material = pmma,
	bc_set = bc_set,
	T_initial = z -> 300.0,
	tspan = (0.0, 100.0)
)
```
"""
function PyrolysisProblem(;
    mesh,
    material,
    bc_set::BoundaryConditionSet,
    T_initial = z -> 300.0,
    ξ_initial = nothing,
    regions::Union{Nothing,NamedTuple} = nothing,
    interfaces::Union{Nothing,NamedTuple} = nothing,
    orientation = nothing,
    tspan::Tuple{Real,Real},
    dt_initial::Real = 1e-4,
    output_times::Vector{<:Real} = Float64[],
)
    orientation === nothing ||
        !(mesh.topology isa Meshes.MeshTopology{1}) ||
        throw(
            ArgumentError(
                "a line takes no orientation: its material runs along the axis its mesh " *
                "declares, line_mesh(x; material_axis)",
            ),
        )
    NC = n_components(material)
    if regions === nothing
        interfaces === nothing ||
            throw(ArgumentError("interfaces lie between regions: give the regions"))
    else
        ξ_initial === nothing || throw(
            ArgumentError(
                "a problem with regions takes its initial concentrations from them: " *
                "give no ξ_initial",
            ),
        )
        ξ_initial = _region_compositions(material, regions)
        owner = _cell_regions(mesh, regions)
        mesh = _interface_mesh(mesh, regions, something(interfaces, (;)))
        _check_gas_boundaries(mesh, material, regions, something(interfaces, (;)), owner)
    end

    # Create default initial concentration functions if not provided
    if ξ_initial === nothing
        # Default: first solid component at full density, others at zero
        ξ_funcs = Vector{Function}(undef, NC)
        for j = 1:NC
            comp = material.components[j]
            if j == 1 && is_solid(comp)
                # First solid at reference density
                ρ_ref = comp.density(300.0)
                ξ_funcs[j] = z -> ρ_ref
            else
                ξ_funcs[j] = z -> 0.0
            end
        end
        ξ_initial = ξ_funcs
    end

    # Convert ξ_initial to vector of functions if needed
    if ξ_initial isa Function
        ξ_initial = [ξ_initial for _ = 1:NC]
    end

    # Auto-generate output times if empty
    output_times_float = Float64.(output_times)
    if isempty(output_times_float)
        t_start, t_end = Float64.(tspan)
        n_outputs = min(101, max(11, round(Int, (t_end - t_start) / dt_initial / 100)))
        output_times_float = collect(range(t_start, t_end, length = n_outputs))
    end

    PyrolysisProblem(
        mesh,
        material,
        bc_set,
        T_initial,
        ξ_initial,
        (Float64(tspan[1]), Float64(tspan[2])),
        Float64(dt_initial),
        output_times_float,
        regions,
        interfaces,
        orientation,
    )
end

# ============================================================================
# Display
# ============================================================================

function Base.show(io::IO, prob::PyrolysisProblem)
    t_start, t_end = prob.tspan
    n_cells = Meshes.n_cells(prob.mesh.topology)
    NC = n_components(prob.material)
    print(
        io,
        "PyrolysisProblem($(prob.material.name), $n_cells cells, $NC components, t∈[$t_start, $t_end])",
    )
end

# What a problem's display says of its orientation.
_orientation_summary(o::AbstractMatrix) = "the uniform frame " * sprint(show, o)
_orientation_summary(o::Function) = "a function of the reference position"
_orientation_summary(o) = sprint(show, o)

function Base.show(io::IO, ::MIME"text/plain", prob::PyrolysisProblem)
    t_start, t_end = prob.tspan
    n_cells = Meshes.n_cells(prob.mesh.topology)
    NC = n_components(prob.material)
    NR = n_reactions(prob.material)

    println(io, "PyrolysisProblem")
    println(io, "  Material: $(prob.material.name)")
    println(io, "  Components: $NC")
    println(io, "  Reactions: $NR")
    println(io, "  Mesh: $n_cells cells")
    println(io, "  Time span: [$t_start, $t_end] s")
    println(io, "  Initial dt: $(prob.dt_initial) s")
    println(io, "  Output times: $(length(prob.output_times))")
    prob.regions === nothing ||
        println(io, "  Regions: ", join((":$r" for r in keys(prob.regions)), ", "))
    prob.interfaces === nothing ||
        println(io, "  Interfaces: ", join((":$r" for r in keys(prob.interfaces)), ", "))
    prob.orientation === nothing ||
        println(io, "  Orientation: ", _orientation_summary(prob.orientation))
    println(io, "  Boundary conditions:")
    for tag in Meshes.boundary_tags(prob.mesh.topology)
        thermal = nameof(typeof(thermal_condition(prob.bc_set, tag)))
        mass = nameof(typeof(mass_condition(prob.bc_set, tag)))
        println(io, "    :$tag: $thermal, $mass")
    end
end
