# ============================================================================
# Solution
# ============================================================================

"""
	SolverStatistics

Counters of a solve: accepted and rejected steps, right-hand-side evaluations
(the integrator's, its time derivative's and the domain test's that ran, so a
residual served from the domain test's memory is not one), Jacobian evaluations,
linear solves, nonlinear-solver failures, the steps the domain test rejected, the
residual evaluations of step proposals that raised a `TransportFailure` (each
rejected its step), the largest scaled constraint residual of the accepted
states (one or below passes; zero for a fixed-step solve), and the deactivation
callback's invocations that deactivated cells.
"""
Base.@kwdef struct SolverStatistics
    accepted::Int
    rejected::Int
    rhs_evaluations::Int
    jacobians::Int
    linear_solves::Int
    nonlinear_failures::Int
    domain_rejections::Int
    transport_rejections::Int = 0
    pressure_error_evaluations::Int = 0
    largest_constraint_residual::Float64
    invocations::Int
end

"""
	SolutionExtras

The secondary series of a [`PyrolysisSolution`](@ref), under the names of
`PyrolysisSolution.extras`, one value per saved time unless noted. The surface
and back faces are those of the tags `PyrolysisSolution.surface` and
`PyrolysisSolution.back` name; their quantities are `NaN` without such a tag
or once no live cell borders it; per-area quantities divide by the current
area of the faces they name unless noted.

- `gas_generation_rate`: the gas the reactions and phase changes of the live
  cells produce, net, per unit initial area of the surface faces [kg/(m²·s)]
- `evaporation_rate`, `condensation_rate`: the gross exchange of the phase
  changes of the live cells, the liquid that becomes vapour and the vapour
  that condenses, each non-negative, per unit initial area of the surface
  faces [kg/(m²·s)] ([`phase_change_exchange`](@ref)); their difference is
  the vapours' net production. Zero for a material without phase changes
- `back_temperature`: the temperature of the back faces [K]
- `total_mass`: the summed component masses, per unit initial area of the
  surface faces [kg/m²]
- `thickness_history`: on a line, the distance from its first node to the
  outermost live one [m]; `NaN` on a mesh of more than one dimension
- `min_cell_thickness`: the thickness of the thinnest live cell [m]
- `surface_mass_flux`: the outward mass flux of the surface faces [kg/(m²·s)]
- `surface_heat_flux_net`: the heat flux the surface condition applies at the
  face, positive into the domain (under a prescribed temperature, the
  conducted flux) [W/m²]; under `RADIATIVE_TRANSFER` no radiation is part of
  it (`radiation_absorbed`)
- `surface_heat_flux_absorbed`, `surface_heat_flux_reradiation`,
  `surface_heat_flux_convection`: its incident radiation absorbed at the face
  and its re-radiative and convective losses (positive leaving) [W/m²]
- `surface_heat_flux_conduction`: the flux conducted from the surface faces
  into their cells, `k (T_s − T_cell) / d` [W/m²]
- `surface_blowing_ratio`, `surface_pooling_factor`, `surface_face_fraction`,
  `surface_face_buoyancy`: the blowing diagnostics of the surface's surface
  balance (1, 1, 0 and 1 without outflow, without a blowing model, or on a
  face its condition fixes in closed form)
- `radiation_absorbed`, `radiation_emitted`, `radiation_back`: under
  `RADIATIVE_TRANSFER`, the radiation crossing the exposed face inward (the
  diffuse radiation arriving there at the face's transmissivity and every
  beam entering) and outward, and the net radiation leaving through the back
  face, zero at a mirror [W/m²] ([`radiation_crossing`](@ref)); the
  radiation the live cells absorb, per unit area, is `radiation_absorbed −
  radiation_emitted − radiation_back` at every saved state (zero under the
  other models)
- `surface_emissivity`, `surface_conductivity`: the emissivity of the cell
  under the first surface face (under `RADIATIVE_TRANSFER` the transmissivity
  of the exposed face both ways, which the rows floor at
  [`INTERFACE_FLOOR`](@ref)) and the conductivity normal to that face
  [W/(m·K)] with which the face conducts into it
  ([`boundary_conductivity`](@ref))
- `back_heat_flux`: the heat flux the back condition applies, positive
  into the domain [W/m²]
- `MLR_gauge`: the mass-loss rate per unit initial area of the surface faces
  [kg/(m²·s)]
- `cross_section_area_history`: the cross-section measure (the area of a
  planar column) [m²]
- `live_cells`: the number of live cells
- `deactivation_times`: the time of every deactivation, one entry per deactivated
  cell, in order [s]
- `live_mass`, `live_energy`: the live cells' mass [kg] and energy [J]
  ([`live_inventories`](@ref))
- `mass_outflow`, `energy_rate`: the live region's mass outflow [kg/s] and
  enthalpy rate [W] ([`ledger_rates`](@ref))
- `regularized_gradients`, `gradient_support`: the number of live cells whose
  conduction gradient is a regularized fit, and the smallest normalized
  determinant of the live cells' fits ([`gradient_support`](@ref); 0 and NaN
  on a line)
"""
const SolutionExtras = @NamedTuple{
    gas_generation_rate::Vector{Float64},
    evaporation_rate::Vector{Float64},
    condensation_rate::Vector{Float64},
    back_temperature::Vector{Float64},
    total_mass::Vector{Float64},
    thickness_history::Vector{Float64},
    min_cell_thickness::Vector{Float64},
    surface_mass_flux::Vector{Float64},
    surface_heat_flux_net::Vector{Float64},
    surface_heat_flux_absorbed::Vector{Float64},
    surface_heat_flux_reradiation::Vector{Float64},
    surface_heat_flux_convection::Vector{Float64},
    surface_heat_flux_conduction::Vector{Float64},
    surface_blowing_ratio::Vector{Float64},
    surface_pooling_factor::Vector{Float64},
    surface_face_fraction::Vector{Float64},
    surface_face_buoyancy::Vector{Float64},
    radiation_absorbed::Vector{Float64},
    radiation_emitted::Vector{Float64},
    radiation_back::Vector{Float64},
    surface_emissivity::Vector{Float64},
    surface_conductivity::Vector{Float64},
    back_heat_flux::Vector{Float64},
    MLR_gauge::Vector{Float64},
    cross_section_area_history::Vector{Float64},
    live_cells::Vector{Int},
    deactivation_times::Vector{Float64},
    live_mass::Vector{Float64},
    live_energy::Vector{Float64},
    mass_outflow::Vector{Float64},
    energy_rate::Vector{Float64},
    regularized_gradients::Vector{Int},
    gradient_support::Vector{Float64},
}

"""
	PyrolysisSolution{P}

The solution at the saved times:

- `problem`: the problem that was solved
- `t`: saved times [s]
- `T`: cell temperatures, `n_cells × n_times` [K], `NaN` in a deactivated cell
- `ξ`: concentrations, `NC × n_cells × n_times` [kg/m³], `NaN` in a
  deactivated cell
- `m`: component masses per cell, `NC × n_cells × n_times` [kg], zero in a
  deactivated cell
- `z`: node positions, `n_nodes × n_times` [m] on a moving line, `NaN` beyond
  the outermost live node; `0 × 0` on a fixed mesh and on a mesh of more
  dimensions
- `correction_velocity`: the node corrections `c = w − vₛ`, the mesh velocity
  relative to the solid's, `n_nodes × n_times` [m/s] on a moving line (zero
  without a correction), `NaN` beyond the outermost live node; `0 × 0` on a
  fixed mesh and on a mesh of more dimensions
- `cell_centers`: cell-center positions, `n_cells × n_times` [m], `NaN` in a
  deactivated cell
- `boundary_T`: per boundary tag, the area-weighted surface temperature of
  its faces at every saved time [K]; after cells beyond a tag's faces are
  deactivated, of the face bounding the live cells on that side
- `surface_T`: the surface temperature of the surface faces (`NaN` without a
  surface) [K]
- `mass_loss_rate`: the mass leaving through every boundary face, per unit
  current area of the surface faces [kg/(m²·s)]
- `boundary_mass_flux`: per boundary tag, the outward mass flux of every
  component summed, area-weighted over its faces [kg/(m²·s)]
- `boundary_blowing_ratio`: per boundary tag, the area-weighted ratio
  `h/h₀` its convective condition applied at the solved face temperature (1
  without outflow, without a blowing model, or on a face its condition fixes
  in closed form)
- `surface`, `back`: the boundary tags whose faces the surface and back series
  read ([`solve`](@ref)'s keywords of the same names), `nothing` for none
- `extras`: the [`SolutionExtras`](@ref) series
- `events`: the [`DeactivationEvent`](@ref)s of the solve, in order
- `outcome`: `:none` unless an event ended the solve, with `retcode`
  `:Terminated`: the deactivation (`:burned_out`, `:interior`), the thickness
  stop (`:min_thickness`) or the end of the transport domain
  (`:matrix_exhausted`, `:unsupported_endpoint_occupancy`); or the domain test
  was rejecting a gas-bearing cell when the integrator stopped (`:pore_closure`,
  `:negative_gas_pressure`, `:negative_surface_pressure`), or on a moving mesh
  of more than one dimension a cell that is not valid (`:invalid_cell`, the
  Jacobian of its map not positive at a corner). An event that
  leaves the state inadmissible or the node velocities inconsistent ends the
  solve with a warning and `retcode` `:Failure`, the outcome `:none`
- `retcode`: the integrator's return code
- `solve_time`: wall time of the solve [s]
- `statistics`: the [`SolverStatistics`](@ref)
- `raw_solution`: the integrator's solution
- `definition`: the `ResidualDefinition` of the solve, through which `sol(t)`
  reconstructs the fields
"""
struct PyrolysisSolution{P,D<:ResidualDefinition}
    problem::P
    t::Vector{Float64}
    T::Matrix{Float64}
    ξ::Array{Float64,3}
    m::Array{Float64,3}
    z::Matrix{Float64}
    correction_velocity::Matrix{Float64}
    cell_centers::Matrix{Float64}
    boundary_T::Dict{Symbol,Vector{Float64}}
    surface_T::Vector{Float64}
    mass_loss_rate::Vector{Float64}
    boundary_mass_flux::Dict{Symbol,Vector{Float64}}
    boundary_blowing_ratio::Dict{Symbol,Vector{Float64}}
    surface::Union{Nothing,Symbol}
    back::Union{Nothing,Symbol}
    extras::SolutionExtras
    gas::GasDiagnostics
    events::Vector{DeactivationEvent}
    outcome::Symbol
    retcode::Symbol
    solve_time::Float64
    statistics::SolverStatistics
    raw_solution::Any
    definition::D
    deactivation::Union{Nothing,CellDeactivation}
end

# The extras of `nt` saved times: every series zero except the blowing
# diagnostics, which start at their no-outflow values.
_extras(nt::Int) = SolutionExtras((
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    ones(nt),
    ones(nt),
    zeros(nt),
    ones(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(Int, nt),
    Float64[],
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(nt),
    zeros(Int, nt),
    zeros(nt),
))

# The live faces of boundary tag `tag`.
_live_faces(topo, active, tag) =
    filter!(!=(0), [live_face(topo, active, f) for f in boundary_faces(topo, tag)])

# Orientation from the stored face normal to the remaining live region.
@inline _outward_sign(topo, active, f) = active[topo.faces[f].cells[1]] ? 1.0 : -1.0
@inline _live_owner(topo, active, f) =
    active[topo.faces[f].cells[1]] ? topo.faces[f].cells[1] : topo.faces[f].cells[2]

# The outward mass flux of every component through face `f` [kg/(m²·s)].
_face_mass_fluxes(c::Contributions{NC}, f, topo, active) where {NC} =
    ntuple(j -> _outward_sign(topo, active, f)*c.F_mass[j, f], Val(NC))

# The area-weighted heat fluxes of the faces `faces` under their thermal
# condition, bound at each face: the applied (net), absorbed, re-radiated and
# convected fluxes of the condition at the solved face temperatures, and the
# conducted flux.
function _face_heat_fluxes(thermal, tag, faces, c, ds, topo, material, t)
    bc = boundary_condition(thermal, tag)
    net, absorbed, reradiation, convection, conduction = 0.0, 0.0, 0.0, 0.0, 0.0
    A_total = sum(ds.geometry.face_area[f] for f in faces)
    A = 0.0
    for f in faces
        i = _live_owner(topo, ds.active, f)
        T_s = c.T_face[f]
        J = _face_mass_fluxes(c, f, topo, ds.active)
        q = compute_boundary_heat_fluxes(
            bound_condition(thermal, bc, ds, f, t),
            T_s,
            Float64(t),
            ds.ε[i],
            thermal.radiation_model,
            BlowingFace(
                J,
                T_s,
                material;
                surface_mass_fractions = solved_surface_fractions(
                    thermal,
                    tag,
                    c,
                    f,
                    material,
                ),
            );
            a_eff = ds.a[i],
        )
        q_cond = conducted_flux(thermal, c, ds, topo, f)
        a = A_total > 0 ? ds.geometry.face_area[f] : 1.0
        net += (bc isa DirichletThermalBC ? q_cond : q.net) * a
        absorbed += q.absorbed * a
        reradiation += q.reradiation * a
        convection += q.convection * a
        conduction += q_cond * a
        A += a
    end
    return (;
        net = net / A,
        absorbed = absorbed / A,
        reradiation = reradiation / A,
        convection = convection / A,
        conduction = conduction / A,
    )
end

"""
	series_tags(topology; surface = nothing, back = nothing) -> (surface, back)

The boundary tags of a solution's surface and back series: each given tag,
which must be a boundary tag of the mesh, or by default `:top` and `:bottom`
where the mesh has them, `nothing` where it does not.
"""
function series_tags(
    topo::MeshTopology;
    surface::Union{Nothing,Symbol} = nothing,
    back::Union{Nothing,Symbol} = nothing,
)
    return _series_tag(topo, surface, :top, :surface),
    _series_tag(topo, back, :bottom, :back)
end

function _series_tag(topo, given, default, role)
    tags = boundary_tags(topo)
    given === nothing && return default in tags ? default : nothing
    given in tags || throw(
        ArgumentError(
            "$role = :$given is not a boundary tag of the mesh (its tags: " *
            join((":$t" for t in tags), ", ") *
            ")",
        ),
    )
    return given
end

"""
	PyrolysisSolution(problem, t, states, def, ws, retcode, solve_time, statistics, raw;
	             deactivation = nothing, outcome = :none, surface = nothing, back = nothing)

Reconstruct the fields from the saved state vectors `states`: one residual
evaluation per saved state, under the mask and reference masses its time had
(the events of the [`CellDeactivation`](@ref) `deactivation` before it), fills
the derived state and the kernel contributions (the face temperatures and
mass fluxes among them) in the plain buffers of `ws`. The mask and the
references are left as after the last event. The outcome is the
deactivation's once it ended the solve, else `outcome`. The surface and back
series read the faces of the tags [`series_tags`](@ref) gives for `surface`
and `back`.
"""
function PyrolysisSolution(
    problem,
    t::AbstractVector{Float64},
    states::AbstractVector,
    def::ResidualDefinition,
    ws::ResidualWorkspace,
    retcode::Symbol,
    solve_time::Float64,
    statistics::SolverStatistics,
    raw;
    deactivation::Union{Nothing,CellDeactivation} = nothing,
    outcome::Symbol = :none,
    surface::Union{Nothing,Symbol} = nothing,
    back::Union{Nothing,Symbol} = nothing,
)
    layout = def.layout
    topo = def.setup.topology
    surface, back = series_tags(topo; surface, back)
    material = def.setup.material
    NC = n_components(layout)::Int
    n = n_cells(layout)::Int
    nt = length(t)
    T = zeros(n, nt)
    ξ = zeros(NC, n, nt)
    m = zeros(NC, n, nt)
    line = topo isa MeshTopology{1}
    # A line's node positions and corrections per saved time; none on a mesh
    # of more dimensions.
    nodal = line && is_moving(layout)
    z = nodal ? zeros(n_nodes(layout), nt) : zeros(0, 0)
    correction = nodal ? zeros(n_nodes(layout), nt) : zeros(0, 0)
    centers = zeros(n, nt)
    tags = boundary_tags(topo)
    boundary_T = Dict(tag => zeros(nt) for tag in tags)
    boundary_mass_flux = Dict(tag => zeros(nt) for tag in tags)
    boundary_blowing_ratio = Dict(tag => zeros(nt) for tag in tags)
    mass_loss_rate = zeros(nt)
    x = _extras(nt)
    gas_output = GasDiagnostics(material, n, n_faces(topo), nt, tags)
    gas = map(is_gas, material.components)
    thermal = find_kernel(ThermalBoundaryKernel, def.kernels)
    conduction = find_kernel(ConductionKernel, def.kernels)
    transfer = find_kernel(RadiativeTransferKernel, def.kernels)
    phase = find_kernel(PhaseChangeKernel, def.kernels)
    eligible = phase === nothing ? nothing : phase.eligible
    ds, c = buffers(ws, def, Float64)
    du = zeros(state_length(layout))
    ref = def.setup.reference
    deactivation === nothing || replay_events!(deactivation, layout, -Inf)
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, ref.positions, ref.cross_section, topo)
    has_surface = surface !== nothing
    has_back = back !== nothing
    exposed = has_surface ? boundary_faces(topo, surface) : Int[]
    exposed_area = has_surface ? sum(g0.face_area[f] for f in exposed) : NaN
    ext = _extension(def)
    for (k, u) in enumerate(states)
        deactivation === nothing || replay_events!(deactivation, layout, t[k])
        residual!(du, u, def, t[k], ws)
        _gas_diagnostics!(gas_output, k, def, ds, c)
        x.energy_rate[k], x.mass_outflow[k] = ledger_rates(def, c, ds)
        x.live_energy[k], x.live_mass[k] = live_inventories(def, ext, ds, u)
        x.regularized_gradients[k], x.gradient_support[k] =
            conduction === nothing ? (0, NaN) : gradient_support(conduction, ds, topo)
        @views T[:, k] .= ds.T
        @views ξ[:, :, k] .= ds.ξ
        @views m[:, :, k] .= ds.m
        thinnest = Inf
        for i = 1:n
            centers[i, k] = ds.geometry.cell_center[i][1]
            if !ds.active[i]
                T[i, k] = NaN
                centers[i, k] = NaN
                @views ξ[:, i, k] .= NaN
            end
            ds.active[i] || continue
            nodes = topo.cells[i].nodes
            thinnest = min(thinnest, abs(ds.x[nodes[2]] - ds.x[nodes[1]]))
            for j = 1:NC
                gas[j] && (x.gas_generation_rate[k] += c.S_mass[j, i])
            end
            evaporation, condensation = phase_change_exchange(material, ds, i, eligible)
            x.evaporation_rate[k] += evaporation
            x.condensation_rate[k] += condensation
        end
        x.gas_generation_rate[k] /= exposed_area
        x.evaporation_rate[k] /= exposed_area
        x.condensation_rate[k] /= exposed_area
        x.min_cell_thickness[k] = isfinite(thinnest) ? thinnest : NaN
        x.live_cells[k] = count(ds.active)
        top_node = line ? live_face(topo, ds.active, n_faces(topo)) : n_nodes(layout)
        if nodal
            @views z[:, k] .= ds.x
            @views z[(top_node+1):end, k] .= NaN
            @views correction[:, k] .= ds.c
            @views correction[(top_node+1):end, k] .= NaN
        end
        x.thickness_history[k] = line ? ds.x[max(top_node, 1)] - ds.x[1] : NaN
        x.cross_section_area_history[k] = ds.A[]
        x.total_mass[k] = sum(ds.m) / exposed_area
        outflow = 0.0
        for tag in tags
            faces = _live_faces(topo, ds.active, tag)
            if isempty(faces)
                boundary_T[tag][k] = NaN
                boundary_mass_flux[tag][k] = NaN
                boundary_blowing_ratio[tag][k] = NaN
                continue
            end
            # Area weights, or plain means on faces of zero area (a radial
            # mesh starting at the centre).
            A = sum(ds.geometry.face_area[f] for f in faces)
            wt(f) = A > 0 ? ds.geometry.face_area[f] / A : 1 / length(faces)
            boundary_T[tag][k] = sum(c.T_face[f] * wt(f) for f in faces)
            out = sum(
                _outward_sign(topo, ds.active, f) *
                sum(view(c.F_mass, :, f)) *
                ds.geometry.face_area[f] for f in faces
            )
            outflow += out
            boundary_mass_flux[tag][k] = sum(
                _outward_sign(topo, ds.active, f) * sum(view(c.F_mass, :, f)) * wt(f)
                for f in faces
            )
            boundary_blowing_ratio[tag][k] =
                sum(thermal.states[f].blowing_ratio * wt(f) for f in faces)
        end
        top_faces = has_surface ? _live_faces(topo, ds.active, surface) : Int[]
        if isempty(top_faces)
            mass_loss_rate[k] = NaN
            x.MLR_gauge[k] = NaN
            for s in (
                x.surface_heat_flux_net,
                x.surface_heat_flux_absorbed,
                x.surface_heat_flux_reradiation,
                x.surface_heat_flux_convection,
                x.surface_heat_flux_conduction,
                x.surface_blowing_ratio,
                x.surface_pooling_factor,
                x.surface_face_fraction,
                x.surface_face_buoyancy,
                x.surface_emissivity,
                x.surface_conductivity,
            )
                s[k] = NaN
            end
        else
            A_top = sum(ds.geometry.face_area[f] for f in top_faces)
            mass_loss_rate[k] = outflow / A_top
            x.MLR_gauge[k] = outflow / exposed_area
            q = _face_heat_fluxes(thermal, surface, top_faces, c, ds, topo, material, t[k])
            x.surface_heat_flux_net[k] = q.net
            x.surface_heat_flux_absorbed[k] = q.absorbed
            x.surface_heat_flux_reradiation[k] = q.reradiation
            x.surface_heat_flux_convection[k] = q.convection
            x.surface_heat_flux_conduction[k] = q.conduction
            f = first(top_faces)
            i = _live_owner(topo, ds.active, f)
            state = thermal.states[f]
            x.surface_blowing_ratio[k] = boundary_blowing_ratio[surface][k]
            x.surface_pooling_factor[k] = state.pooling_factor
            x.surface_face_fraction[k] = state.face_fraction
            x.surface_face_buoyancy[k] = state.face_buoyancy
            x.surface_emissivity[k] = ds.ε[i]
            x.surface_conductivity[k] = boundary_conductivity(thermal, c, ds, topo, f)
        end
        bottom_faces = has_back ? _live_faces(topo, ds.active, back) : Int[]
        if isempty(bottom_faces)
            x.back_temperature[k] = NaN
            x.back_heat_flux[k] = NaN
        else
            x.back_temperature[k] = boundary_T[back][k]
            x.back_heat_flux[k] =
                _face_heat_fluxes(thermal, back, bottom_faces, c, ds, topo, material, t[k]).net
        end
        if transfer !== nothing
            crossing = radiation_crossing(transfer, ds, t[k])
            x.radiation_absorbed[k] = crossing.absorbed
            x.radiation_emitted[k] = crossing.emitted
            x.radiation_back[k] = crossing.back
        end
    end
    deactivation === nothing || replay_events!(deactivation, layout, Inf)
    deactivation === nothing ||
        append!(x.deactivation_times, e.t for e in deactivation.events)
    surface_T = has_surface ? copy(boundary_T[surface]) : fill(NaN, nt)
    if has_surface
        x.surface_mass_flux .= boundary_mass_flux[surface]
    else
        fill!(x.surface_mass_flux, NaN)
    end
    return PyrolysisSolution(
        problem,
        Vector{Float64}(t),
        T,
        ξ,
        m,
        z,
        correction,
        centers,
        boundary_T,
        surface_T,
        mass_loss_rate,
        boundary_mass_flux,
        boundary_blowing_ratio,
        surface,
        back,
        x,
        gas_output,
        deactivation === nothing ? DeactivationEvent[] : copy(deactivation.events),
        deactivation === nothing || deactivation.outcome[] === :none ? outcome :
        deactivation.outcome[],
        retcode,
        solve_time,
        statistics,
        raw,
        def,
        deactivation,
    )
end
