# ============================================================================
# Accessors
# ============================================================================

"""
	succeeded(sol::PyrolysisSolution) -> Bool

Whether the solve finished: with return code `:Success`, or `:Terminated`
by a complete burnout (outcome `:burned_out`) or the `min_thickness` stop
(outcome `:min_thickness`). Every other end is not a success: `:Terminated`
with an interior void (`:interior`), a cell about to fold (`:invalid_cell`), the
end of the transport domain (`:matrix_exhausted`,
`:unsupported_endpoint_occupancy`) or a face whose gas conductance the two-point
flux does not hold (`:misaligned`), a termination by a callback of the caller's,
and `:Failure` (among them an event that leaves the state inadmissible or the
node velocities inconsistent). [`completed`](@ref) is the strict test.
"""
succeeded(sol::PyrolysisSolution) =
    sol.retcode === :Success ||
    (sol.retcode === :Terminated && sol.outcome in (:burned_out, :min_thickness))

"""
	completed(sol::PyrolysisSolution) -> Bool

Whether the solve reached the end of its time span: return code `:Success`.
"""
completed(sol::PyrolysisSolution) = sol.retcode === :Success

"""
	get_profile(sol::PyrolysisSolution, field, i) -> Array

The field `field` at the saved time `sol.t[i]`: `:T` (the cell
temperatures), `:ξ` (the concentrations, `NC × n_cells`) or `:ξj` for
component `j`, `:m` (the component masses, `NC × n_cells`) or `:mj`, and `:z`
(the node positions; on a fixed mesh the mesh's). Deactivated cells are
`NaN`, and so are the nodes beyond the outermost live one. A line's only: on a
mesh of more dimensions the fields are those of [`snapshot`](@ref), at points
[`probe`](@ref) and along segments [`line_profile`](@ref).
"""
function get_profile(sol::PyrolysisSolution, field::Symbol, i::Integer)
    _refuse_fields(sol, "get_profile")
    checkbounds(sol.t, i)
    field === :T && return sol.T[:, i]
    field === :ξ && return sol.ξ[:, :, i]
    if field === :m
        m = sol.m[:, :, i]
        m[:, isnan.(sol.T[:, i])] .= NaN
        return m
    end
    if field === :z
        isempty(sol.z) || return sol.z[:, i]
        z = reduce(vcat, sol.problem.mesh.positions)
        live = findlast(isfinite, view(sol.T, :, i))
        z[(isnothing(live) ? 1 : live+2):end] .= NaN
        return z
    end
    s = string(field)
    for (prefix, f) in (("ξ", :ξ), ("xi", :ξ), ("m", :m))
        startswith(s, prefix) || continue
        j = tryparse(Int, chopprefix(s, prefix))
        j === nothing && continue
        return get_profile(sol, f, i)[j, :]
    end
    throw(ArgumentError("unknown field :$field; use :T, :ξ, :ξj, :m, :mj or :z"))
end

# The line-shaped fields exist on a line only.
_refuse_fields(sol::PyrolysisSolution, name) =
    sol.snapshots === nothing || throw(
        ArgumentError(
            "$name reads a line's fields; on a mesh of more than one dimension read " *
            "the kept states with snapshot(sol, k) at snapshot_times(sol), a field " *
            "at a point with probe and along a segment with line_profile",
        ),
    )

"""
	snapshot_times(sol::PyrolysisSolution) -> Vector{Float64}

The times of the solution's snapshots [s]: on a mesh of more than one
dimension those of its [`SnapshotStore`](@ref), on a line the saved times
`sol.t`.
"""
snapshot_times(sol::PyrolysisSolution) =
    sol.snapshots === nothing ? sol.t : snapshot_times(sol.snapshots)

"""
	snapshot(sol::PyrolysisSolution, k) -> NamedTuple

The fields of snapshot `k`, at `snapshot_times(sol)[k]`: `(; t, T, ξ, m, x,
cell_centers, active, P, φ, p, cross_section)`, the cell temperatures [K], the
concentrations [kg/m³] and the component masses [kg] (`NC × n_cells`), the
node positions and the cell centres as `SVector`s [m], which cells are live,
and the pore pressure [Pa], the porosity and the partial pressures [Pa]
(`NC × n_cells`, zero for a condensed component); `T`, `ξ`, `P`, `φ` and `p`
are `NaN` in a cell that is not live, and `P`, `φ` and `p` in every cell of a
material without gas; `cross_section` is the mesh's cross-section measure at
that time (`extras.cross_section_area_history`). On a mesh of more than one
dimension they are derived from the kept state through the state mapping, the
masses those of the mesh's cross-section measure on a mesh of two dimensions;
on a line they are the saved time `k`'s columns of `sol.T`, `sol.ξ`, `sol.m`,
`sol.z` (the mesh's nodes on a fixed line), `sol.cell_centers`, the gas
diagnostics' `pressure`, `porosity` and `partial_pressure`
([`GasDiagnostics`](@ref)) and `extras.cross_section_area_history`.
"""
function snapshot(sol::PyrolysisSolution, k::Integer)
    sol.snapshots === nothing || return snapshot(sol.snapshots, sol.definition, k)
    checkbounds(sol.t, k)
    T = sol.T[:, k]
    x = isempty(sol.z) ? copy(sol.problem.mesh.positions) : SVector{1}.(sol.z[:, k])
    return (;
        t = sol.t[k],
        T,
        ξ = sol.ξ[:, :, k],
        m = sol.m[:, :, k],
        x,
        cell_centers = SVector{1}.(sol.cell_centers[:, k]),
        active = isfinite.(T),
        _line_gas(sol, k)...,
        cross_section = sol.extras.cross_section_area_history[k],
    )
end

# The pore pressure [Pa], the porosity and the partial pressures [Pa]
# (`NC × n_cells`, zero for a condensed component) of a line at saved time
# `k`, from its gas diagnostics: `NaN` in a cell whose pressure is not known
# (a cell that is not live) and in every cell of a material without gas.
function _line_gas(sol::PyrolysisSolution, k::Integer)
    NC, n = size(sol.ξ, 1), size(sol.ξ, 2)
    gas = sol.gas
    P, φ = gas.pressure[:, k], gas.porosity[:, k]
    p = zeros(NC, n)
    for (g, j) in enumerate(gas_component_indices(sol.problem.material.components))
        p[j, :] .= @view gas.partial_pressure[g, :, k]
    end
    known = has_gas(sol.problem.material)
    for i = 1:n
        (known && isfinite(P[i])) && continue
        P[i] = NaN
        φ[i] = NaN
        p[:, i] .= NaN
    end
    return (; P, φ, p)
end

"""
	(sol::PyrolysisSolution)(t) -> NamedTuple

The fields at time `t`: `(; t, T, ξ, m, z, cell_centers)` as one saved time
of the solution holds them, reconstructed from the integrator's interpolant
between the saved states through the state mapping, with the mask and the
tables of the last deactivation event at or before `t`. The interpolant between two saved
states that an event separates is not the trajectory, so a `t` strictly
inside such an interval is refused. A line's only: on a mesh of more
dimensions the fields are those of [`snapshot`](@ref) at its kept times, at
points [`probe`](@ref) and along segments [`line_profile`](@ref).
"""
function (sol::PyrolysisSolution)(t::Real)
    _refuse_fields(sol, "sol(t)")
    raw = sol.raw_solution
    ts = raw.t
    first(ts) <= t <= last(ts) || throw(
        ArgumentError(
            "t = $t lies outside the solution's span [$(first(ts)), $(last(ts))]",
        ),
    )
    k = searchsortedlast(ts, t)
    if ts[k] != t
        a, b = ts[k], ts[k+1]
        for e in sol.events
            a < e.t <= b && throw(
                ArgumentError(
                    "t = $t lies between the saved states at $a and $b s, which the " *
                    "deactivation of cell $(e.cell) at t = $(e.t) s (invocation " *
                    "$(e.invocation)) separates: the interpolant there is not the trajectory",
                ),
            )
        end
    end
    u = ts[k] == t ? raw.u[k] : raw(t)
    # Replay on a copy: a query must not change the solution's mask or tables,
    # including when a property evaluation throws.
    def, cells = deepcopy((sol.definition, sol.deactivation))
    layout = def.layout
    topo = def.setup.topology
    cells === nothing || replay_events!(cells, layout, t)
    warm = [isfinite(x) ? x : T_REF for x in sol.T[:, k]]
    ws = ResidualWorkspace(def, warm)
    ds, _ = buffers(ws, def, Float64)
    derive!(ds, u, layout, def.setup)
    n = n_cells(layout)
    T, ξ, m = copy(ds.T), copy(ds.ξ), copy(ds.m)
    centers = [ds.geometry.cell_center[i][1] for i = 1:n]
    for i = 1:n
        ds.active[i] && continue
        T[i] = NaN
        centers[i] = NaN
        ξ[:, i] .= NaN
    end
    z = Float64[]
    if is_moving(layout)
        z = copy(ds.x)
        if topo isa MeshTopology{1}
            top = live_face(topo, ds.active, n_faces(topo))
            z[(top+1):end] .= NaN
        end
    end
    return (; t = Float64(t), T, ξ, m, z, cell_centers = centers)
end

"""
	interior_events(sol::PyrolysisSolution) -> Vector{DeactivationEvent}

The events of `sol` whose cell left from under live cells: a void the pass
closed because the gas the run held beyond its own pores was below
[`VOID_VOLUME`](@ref) of its initial volume ([`deactivate!`](@ref)). A cavity
is never among them: it ends the solve with outcome `:interior`.
"""
interior_events(sol::PyrolysisSolution) = filter(e -> e.interior, sol.events)

"""
	displaced_residue(sol::PyrolysisSolution) -> Vector{NamedTuple}

What each invocation of the deactivation moved into a receiver: per invocation
its number, its time `t` [s], the number of `cells` it took, the condensed
`mass` [kg] they held when they went, the sum over them of the event's
`fraction` times the cell's initial condensed mass, and that mass as a
`fraction` of the column's initial condensed mass. A last cell that went with no
receiver is not displaced but lost (its event's `lost_mass`) and is left out.
The band widens what one invocation moves from `ε_m` of a cell to `ε_band` of
every cell of a run, so this is the quantity to read when a merge was large.
"""
function displaced_residue(sol::PyrolysisSolution)
    out = NamedTuple{
        (:invocation, :t, :cells, :mass, :fraction),
        Tuple{Int,Float64,Int,Float64,Float64},
    }[]
    d = sol.deactivation
    d === nothing && return out
    # An event names its cell on the initial mesh, while `d.reference` is read
    # by slot: the references are those of the table as set up.
    reference = only(initial for (initial, live) in d.tables.cell if live === d.reference)
    total = sum(reference; init = 0.0)
    for k in unique(e.invocation for e in sol.events)
        events = [e for e in sol.events if e.invocation == k && e.receiver != 0]
        isempty(events) && continue
        mass = sum(e.fraction * reference[e.cell] for e in events)
        push!(
            out,
            (;
                invocation = k,
                t = first(events).t,
                cells = length(events),
                mass,
                fraction = total > 0 ? mass / total : 0.0,
            ),
        )
    end
    return out
end

function Base.show(io::IO, sol::PyrolysisSolution)
    print(
        io,
        "PyrolysisSolution(:$(sol.retcode), outcome :$(sol.outcome), $(length(sol.t)) saved times, ",
        "$(round(sol.solve_time, digits = 3)) s)",
    )
end

function Base.show(io::IO, ::MIME"text/plain", sol::PyrolysisSolution)
    println(io, "PyrolysisSolution")
    println(io, "  Return code: $(sol.retcode)")
    println(io, "  Outcome: $(sol.outcome)")
    println(io, "  Saved times: $(length(sol.t))")
    isempty(sol.t) || println(io, "  Time range: [$(sol.t[1]), $(sol.t[end])] s")
    isempty(sol.t) || println(
        io,
        "  Live cells: $(sol.extras.live_cells[end]) of $(n_cells(sol.definition.layout))",
    )
    println(io, "  Invocations: $(sol.statistics.invocations)")
    println(io, "  Interior events: $(length(interior_events(sol)))")
    println(io, "  Accepted steps: $(sol.statistics.accepted)")
    print(io, "  Solve time: $(round(sol.solve_time, digits = 3)) s")
end

"""Gas fractions in `sol.gas.species` order; basis is `:mole` or `:mass`, zero at vacuum."""
function get_gas_composition(sol::PyrolysisSolution; basis = :mole)
    basis===:mole && return sol.gas.mole_fraction
    basis===:mass && return sol.gas.mass_fraction
    throw(ArgumentError("composition basis must be :mole or :mass"))
end
"""
    get_boundary_exchange(sol, tag)

Exact assembled outward species mass flux and energy flux, inward reservoir
heat flux, carried enthalpy, surface partial pressure, Darcy velocity, and
maximum scaled surface residual/iteration count at each saved time. Fluxes
are area-weighted over live faces [kg/(m² s), W/m²]; see `GasDiagnostics`.
"""
get_boundary_exchange(sol::PyrolysisSolution, tag::Symbol) =
    (; species = sol.gas.species, sol.gas.boundary[tag]...)
