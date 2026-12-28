# ============================================================================
# Solution
# ============================================================================

"""
	SolverStatistics

Counters of a solve. Every step the integrator attempts is counted once, in one of
three: `accepted`; `nonlinear_failures`, the steps refused because their Newton
iteration failed, one whose linear solve failed included; and `rejected`, every other
step refused, by the error test, by the domain test, or under a method without a
Newton iteration because a linear solve failed. The others: right-hand-side
evaluations (the integrator's, its time derivative's and the domain test's that ran, so
a residual served from the domain test's memory is not one), Jacobian evaluations,
linear solves, the steps the domain test rejected, the evaluations of the residual
and of its Jacobian that raised a `TransportFailure` (each refused its step,
unless a Newton iteration started again past it, or ended the solve where it tested a
fixed step or the state a deactivation left), the largest scaled constraint residual
of the accepted states (one or below passes; zero for a fixed-step solve), the
evaluations of the pressure error in the integrator's error norm, the deactivation
callback's invocations that deactivated cells, and two counts of a split linear
solve ([`SplitUMFPACK`](@ref Pyrolysis.Integration.SplitUMFPACK)), zero under
any other: `linear_products`, the products with `W` its solves took, each
iteration's and the one more by which a solve whose iteration converged checks
its solution; and `whole_factorizations`, the matrices `W` it factored whole,
after an iteration that did not converge in its products, after one whose
solution the check refused, and where a block did not factor, a `W` whose union
is singular among them.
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
    linear_products::Int = 0
    whole_factorizations::Int = 0
end

"""
	SolutionExtras

The secondary series of a [`PyrolysisSolution`](@ref), under the names of
`PyrolysisSolution.extras`, one value per saved time unless noted. The surface
and back faces are those of the tags `PyrolysisSolution.surface` and
`PyrolysisSolution.back` name; their quantities are `NaN` without such a tag
or once no live cell borders it; per-area quantities divide by the current
area of the faces they name unless noted, and means over faces are
area-weighted, plain means where the faces' area is zero. On a mesh of two
dimensions areas, masses and totals are those of the mesh's cross-section
measure: the depth of a planar mesh, the wedge angle of a meridian section
(a cylindrical mesh, revolved about `r = 0`), where an area is that of the
surface of revolution within the wedge and a total that of the wedge, and a
per-area quantity is per m² of the faces it names, the wedge angle
cancelling.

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
  outermost live one [m]; on a moving mesh of more dimensions that declares its
  columns, the mean of the columns' thicknesses (`PyrolysisSolution.columns`), each
  weighted by the part of the base its line of nodes stands on, the base's area
  along the column split among its nodes as the faces' sweep vectors split it
  (plain shares where the base has no area, the axis of a meridian section).
  Under the column closure, which keeps every line of nodes along its column,
  that mean is the body's volume over its base on a slab and on a meridian
  section whose columns run along the axis; under the potential closure and under a
  prescribed mesh velocity, where a line may leave its column, it is the mean
  of the columns' lengths and not that volume; `NaN` on every other mesh
- `min_cell_thickness`: the smallest extent of a live cell
  ([`cell_extents`](@ref Pyrolysis.Meshes.cell_extents)), on a line the
  thickness of the thinnest live cell [m]
- `surface_mass_flux`: the outward mass flux of the surface faces [kg/(m²·s)]
- `surface_heat_flux_net`: the heat flux the surface condition applies at the
  face, positive into the domain (under a prescribed temperature, the
  conducted flux) [W/m²]; under `RADIATIVE_TRANSFER` no radiation is part of
  it (`radiation_absorbed`)
- `surface_heat_flux_absorbed`, `surface_heat_flux_reradiation`,
  `surface_heat_flux_convection`: its incident radiation absorbed at the face
  and its re-radiative and convective losses (positive leaving) [W/m²]
- `surface_heat_flux_conduction`: the flux conducted from the surface faces
  into their cells: `k (T_s − T_cell) / d`, and on a mesh of more than one
  dimension the cross part beside it ([`conducted_flux`](@ref)) [W/m²]
- `surface_blowing_ratio`, `surface_pooling_factor`, `surface_face_fraction`,
  `surface_face_buoyancy`: the blowing diagnostics of the surface's surface
  balance, area-weighted over the surface faces (1, 1, 0 and 1 without
  outflow, without a blowing model, or on a face its condition fixes in
  closed form)
- `radiation_absorbed`, `radiation_emitted`, `radiation_back`: under
  `RADIATIVE_TRANSFER`, the radiation crossing the exposed face inward (the
  diffuse radiation arriving there at the face's transmissivity and every
  beam entering) and outward, and the net radiation leaving through the back
  face, zero at a mirror [W/m²] ([`radiation_crossing`](@ref)); the
  radiation the live cells absorb, per unit area, is `radiation_absorbed −
  radiation_emitted − radiation_back` at every saved state (zero under the
  other models)
- `surface_emissivity`, `surface_conductivity`: area-weighted over the
  surface faces, the emissivity of the cell under each face (under
  `RADIATIVE_TRANSFER` the transmissivity of the exposed face both ways,
  which the rows floor at [`INTERFACE_FLOOR`](@ref)) and the conductivity
  normal to the face [W/(m·K)] with which it conducts into its cell
  ([`boundary_conductivity`](@ref))
- `back_heat_flux`: the heat flux the back condition applies, positive
  into the domain [W/m²]
- `MLR_gauge`: the outflow of `mass_loss_rate` per unit initial area of the
  surface faces [kg/(m²·s)]
- `cross_section_area_history`: the mesh's cross-section measure: a line's
  face area [m²], axial length [m] or solid angle [sr] (planar, cylindrical,
  spherical), a planar mesh's depth [m] (1 for hexahedra), a meridian
  section's wedge angle [rad]; under a lateral shrinkage law a line's area and
  a planar mesh's depth are the law's at each saved time, and the wedge angle
  stays, the radii carrying the law
- `live_cells`: the number of live cells
- `deactivation_times`: the time of every deactivation, one entry per deactivated
  cell, in order [s]
- `live_mass`, `live_energy`: the live cells' mass [kg] and energy [J]
  ([`live_inventories`](@ref))
- `mass_outflow`, `energy_rate`: the live region's mass outflow through every
  boundary face [kg/s] and enthalpy rate [W] ([`ledger_rates`](@ref))
- `regularized_gradients`, `gradient_support`: the number of live cells whose
  conduction gradient is a regularized fit, and the smallest normalized
  determinant of the live cells' fits ([`gradient_support`](@ref); 0 and NaN
  on a line and where the conduction is two-point)
- `row_tilt`: on a moving mesh of more than one dimension that declares its
  columns, the largest angle between a face across the columns (one between
  cells of one column, or ending one) and its direction at the start [rad],
  over every such face, a deactivated cell's among them; `NaN` on every other
  mesh
- `row_alternation`: on a moving mesh of two dimensions that declares its
  columns, with gas transport or without, how far its rows alternate from one
  column to the next, as a slope
  ([`row_alternation`](@ref Pyrolysis.Meshes.row_alternation)): the slope of rows
  that zigzag from each column to the next, and zero but for round-off on rows
  that tilt evenly, hump, bend once, or rise over two columns and fall over the
  next two. Under gas transport the solve ends where it passes
  [`ROW_ALTERNATION_LIMIT`](@ref Pyrolysis.Integration.ROW_ALTERNATION_LIMIT).
  `NaN` on every other mesh: a line, a fixed mesh, a mesh that declares no
  columns and a mesh of three dimensions
- `corner_fraction`: on a moving mesh of more than one dimension, the smallest
  corner fraction of a live cell
  ([`corner_fraction`](@ref Pyrolysis.Meshes.corner_fraction)), which ends the
  solve at [`CORNER_FRACTION_LIMIT`](@ref Pyrolysis.Integration.CORNER_FRACTION_LIMIT);
  a deactivated cell is not read; `NaN` on a line and on a fixed mesh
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
    row_tilt::Vector{Float64},
    row_alternation::Vector{Float64},
    corner_fraction::Vector{Float64},
}

# Per tag: the five heat fluxes of `boundary_heat_flux`, and the mean, least
# and greatest position of `boundary_position`, one entry per saved time.
const HeatFluxSeries = @NamedTuple{
    net::Vector{Float64},
    absorbed::Vector{Float64},
    reradiation::Vector{Float64},
    convection::Vector{Float64},
    conduction::Vector{Float64},
}
const PositionSeries =
    @NamedTuple{mean::Vector{Float64}, min::Vector{Float64}, max::Vector{Float64}}
# Per probe: the cell temperature and concentrations at every saved time.
const ProbeSamples = @NamedTuple{T::Vector{Float64}, ξ::Matrix{Float64}}
# Per probe: its point, its cell and local coordinates there, and its samples.
const ProbeSeries = @NamedTuple{
    point::Vector{Float64},
    cell::Int,
    coordinates::Vector{Float64},
    T::Vector{Float64},
    ξ::Matrix{Float64},
}
"""
	ColumnSeries

The lines of nodes along a moving mesh's columns, one row per line
([`PyrolysisSolution`](@ref)'s `columns`): `base`, the reference coordinates of
the line's first node, the one at rest where the closure holds one
(`n_lines × D`) [m], and `thickness`, the chord from that node to the line's
last along the column's direction at the start, at every saved time
(`n_lines × n_times`) [m].
"""
const ColumnSeries = @NamedTuple{base::Matrix{Float64}, thickness::Matrix{Float64}}

"""
	PyrolysisSolution{P}

The solution at the saved times:

- `problem`: the problem that was solved
- `t`: saved times [s]
- `T`: cell temperatures, `n_cells × n_times` [K] on a line, `NaN` in a
  deactivated cell; empty on a mesh of more dimensions, whose fields are its
  snapshots ([`snapshot`](@ref))
- `ξ`: concentrations, `NC × n_cells × n_times` [kg/m³] on a line, `NaN` in a
  deactivated cell; empty on a mesh of more dimensions
- `m`: component masses per cell, `NC × n_cells × n_times` [kg] on a line,
  zero in a deactivated cell; empty on a mesh of more dimensions
- `z`: node positions, `n_nodes × n_times` [m] on a moving line, `NaN` beyond
  the outermost live node; `0 × 0` on a fixed mesh and on a mesh of more
  dimensions
- `correction_velocity`: the node corrections `c = w − vₛ`, the mesh velocity
  relative to the solid's, `n_nodes × n_times` [m/s] on a moving line (zero
  without a correction), `NaN` beyond the outermost live node; `0 × 0` on a
  fixed mesh and on a mesh of more dimensions
- `cell_centers`: cell-center positions, `n_cells × n_times` [m] on a line,
  `NaN` in a deactivated cell; empty on a mesh of more dimensions
- `columns`: on a moving mesh of more than one dimension that declares its
  columns, its lines of nodes along them
  ([`node_lines`](@ref Pyrolysis.Meshes.node_lines)), one row per line: `base`,
  the reference coordinates of the line's first node, the one at rest where the
  closure holds one (`n_lines × D`) [m], and
  `thickness`, the chord from that node to the line's far one along the column's
  direction at the start, the length the thickness stop of `solve` reads
  (`n_lines × n_times`) [m]; both
  empty on every other mesh
- `boundary_T`: per boundary tag, the area-weighted surface temperature of
  its faces at every saved time [K]; after cells beyond a tag's faces are
  deactivated, of the face bounding the live cells on that side. At an
  adiabatic or symmetry face, the temperature through which the cell
  conducts nothing: the cell's own less the cross part of the conducted flux
  over the face's conductance, the cell's own where there is no cross part
  (on a line, and where the conduction is two-point). On the axis
  of a meridian section, whose faces have no area, the plain mean over its
  faces, which is the mean temperature of the cells on the axis, each at its
  centre
- `surface_T`: the surface temperature of the surface faces (`NaN` without a
  surface) [K]
- `mass_loss_rate`: the mass leaving through the boundary tags `outflow`
  names (`solve`; every boundary tag by default), per unit current
  area of the surface faces [kg/(m²·s)]
- `boundary_mass_flux`: per boundary tag, the outward mass flux of every
  component summed, area-weighted over its faces [kg/(m²·s)]
- `boundary_blowing_ratio`: per boundary tag, the area-weighted ratio
  `h/h₀` its convective condition applied at the solved face temperature (1
  without outflow, without a blowing model, or on a face its condition fixes
  in closed form)
- `boundary_area`: per boundary tag, the current area of its live faces [m²;
  for the mesh's cross-section measure on a mesh of two dimensions: on a
  meridian section the area of the tag's surface of revolution within the
  wedge, zero on the axis], zero once no live cell borders it; the per-tag
  means are means over this area, and their integrals are the products
- `boundary_heat_flux`: per boundary tag, the `net`, `absorbed`,
  `reradiation`, `convection` and `conduction` heat fluxes of its condition,
  area-weighted over its faces [W/m²], as the surface's `extras` define them
- `boundary_outflow`: per boundary tag, the mass leaving through its live
  faces [kg/s; for the mesh's cross-section measure on a mesh of two
  dimensions, the wedge's on a meridian section], the integral of
  `boundary_mass_flux`
- `boundary_position`: per boundary tag, the `mean` (area-weighted), `min` and
  `max` over its live faces of the face centre's coordinate `x_f·n̄` along
  `n̄`, the tag's area-weighted mean outward unit normal at the reference
  positions [m]; `NaN` for a tag whose faces close on themselves
  (`|Σ A_f n_f| < 10⁻¹² Σ A_f`); signed, so a line's back at the origin reads
  `-0.0`. On a meridian section the radius of a side, the height of an end,
  and `-0.0` on the axis
- `surface`, `back`: the boundary tags whose faces the surface and back series
  read (`solve`'s keywords of the same names), `nothing` for none
- `extras`: the [`SolutionExtras`](@ref) series
- `gas`: the [`GasDiagnostics`](@ref); on a mesh of more than one dimension
  its per-tag exchange series and its series of the extrema of the pore
  pressure, of the K-orthogonality defect and of the dropped conductance,
  its cell and face arrays empty
- `snapshots`: on a mesh of more than one dimension the
  [`SnapshotStore`](@ref) of the states kept at the `snapshots` schedule
  ([`snapshot`](@ref)); `nothing` on a line
- `probes`: per name of `solve`'s `probes`, the `point` [m], the
  `cell` of the reference mesh that holds it and its local `coordinates` in
  that cell's reference cell `[0, 1]^D`, and the cell's temperature `T` [K]
  and concentrations `ξ` (`NC × n_times`) [kg/m³] at every saved time; empty
  on a line
- `events`: the [`DeactivationEvent`](@ref)s of the solve, in order
- `outcome`: `:none` unless an event ended the solve, with `retcode`
  `:Terminated`: the deactivation (`:burned_out`, `:interior`), the thickness
  stop (`:min_thickness`), a live cell of a moving mesh of more than one
  dimension about to fold (`:invalid_cell`, the Jacobian of its map at a corner
  down to [`CORNER_FRACTION_LIMIT`](@ref Pyrolysis.Integration.CORNER_FRACTION_LIMIT)
  of its mean over the corners), the end of the transport domain
  (`:matrix_exhausted`, `:unsupported_endpoint_occupancy`) or, on a mesh of
  more than one dimension with gas transport, an accepted state the two-point
  flux is not held to (`:misaligned`): on a fixed mesh the K-orthogonality
  defect above 1°; on a moving one the share of a face's gas conductance
  along the grain that the flux leaves out above
  [`DROPPED_CONDUCTANCE_LIMIT`](@ref Pyrolysis.Integration.DROPPED_CONDUCTANCE_LIMIT),
  or the alternation of the mesh's rows from one column to the next above
  [`ROW_ALTERNATION_LIMIT`](@ref Pyrolysis.Integration.ROW_ALTERNATION_LIMIT);
  or the domain test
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
    columns::ColumnSeries
    boundary_T::Dict{Symbol,Vector{Float64}}
    surface_T::Vector{Float64}
    mass_loss_rate::Vector{Float64}
    boundary_mass_flux::Dict{Symbol,Vector{Float64}}
    boundary_blowing_ratio::Dict{Symbol,Vector{Float64}}
    boundary_area::Dict{Symbol,Vector{Float64}}
    boundary_heat_flux::Dict{Symbol,HeatFluxSeries}
    boundary_outflow::Dict{Symbol,Vector{Float64}}
    boundary_position::Dict{Symbol,PositionSeries}
    surface::Union{Nothing,Symbol}
    back::Union{Nothing,Symbol}
    extras::SolutionExtras
    gas::GasDiagnostics
    snapshots::Union{Nothing,SnapshotStore}
    probes::Dict{Symbol,ProbeSeries}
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
# diagnostics, which start at their no-outflow values, and the series of a moving
# mesh's cells and columns, `NaN` where no such mesh records them.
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
    fill(NaN, nt),
    fill(NaN, nt),
    fill(NaN, nt),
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

# The heat fluxes of face `f` of tag `tag` under its thermal condition `bc`,
# bound at the face: the applied flux (net; under a prescribed temperature the
# conducted flux), the absorbed, re-radiated and convected fluxes of the
# condition at the solved face temperature, and the conducted flux.
function _face_heat_flux(thermal, bc, tag, f, c, ds, topo, material, t)
    i = _live_owner(topo, ds.active, f)
    T_s = c.T_face[f]
    J = _face_mass_fluxes(c, f, topo, ds.active)
    bound = bound_condition(thermal, bc, ds, f, t)
    q = compute_boundary_heat_fluxes(
        bound,
        T_s,
        Float64(t),
        ds.ε[i],
        thermal.radiation_model,
        BlowingFace(
            J,
            T_s,
            material;
            surface_mass_fractions = solved_surface_fractions(thermal, tag, c, f, material),
        );
        a_eff = ds.a[i],
    )
    q_cond = conducted_flux(thermal, bound, c, ds, topo, f)
    return (;
        net = bc isa DirichletThermalBC ? q_cond : q.net,
        absorbed = q.absorbed,
        reradiation = q.reradiation,
        convection = q.convection,
        conduction = q_cond,
    )
end

# The area-weighted heat fluxes of the faces `faces` of tag `tag`
# (`_face_heat_flux` per face).
function _face_heat_fluxes(thermal, tag, faces, c, ds, topo, material, t)
    bc = boundary_condition(thermal, tag)
    net, absorbed, reradiation, convection, conduction = 0.0, 0.0, 0.0, 0.0, 0.0
    A_total = sum(ds.geometry.face_area[f] for f in faces)
    A = 0.0
    for f in faces
        q = _face_heat_flux(thermal, bc, tag, f, c, ds, topo, material, t)
        a = A_total > 0 ? ds.geometry.face_area[f] : 1.0
        net += q.net * a
        absorbed += q.absorbed * a
        reradiation += q.reradiation * a
        convection += q.convection * a
        conduction += q.conduction * a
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
where the mesh has them, `nothing` where it does not. The axis of a meridian
section is refused as the surface, whose per-area series divide by its area,
which is zero; as the back it reads the plain means of its faces.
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
    role === :surface &&
        any(f -> topo.faces[f].tag === given, axis_faces(topo)) &&
        throw(
            ArgumentError(
                "surface = :$given is the axis of the meridian section, whose faces " *
                "have no area: the surface's per-area series divide by it",
            ),
        )
    return given
end

# The boundary tags whose outflow is the numerator of `mass_loss_rate` and
# `extras.MLR_gauge`: `nothing` (every boundary tag, the default), or the tags
# `outflow` names (a `Symbol` or a collection of them), each of which must be
# a boundary tag of the mesh.
outflow_tags(topo::MeshTopology, ::Nothing) = nothing
outflow_tags(topo::MeshTopology, tag::Symbol) = outflow_tags(topo, (tag,))
function outflow_tags(topo::MeshTopology, given)
    tags = boundary_tags(topo)
    named = Symbol[t for t in given]
    for t in named
        t in tags || throw(
            ArgumentError(
                "outflow names :$t, which is not a boundary tag of the mesh (its " *
                "tags: " *
                join((":$x" for x in tags), ", ") *
                ")",
            ),
        )
    end
    return named
end

# The series of a solution, one entry per saved time.
struct _Series
    boundary_T::Dict{Symbol,Vector{Float64}}
    boundary_mass_flux::Dict{Symbol,Vector{Float64}}
    boundary_blowing_ratio::Dict{Symbol,Vector{Float64}}
    boundary_area::Dict{Symbol,Vector{Float64}}
    boundary_heat_flux::Dict{Symbol,HeatFluxSeries}
    boundary_outflow::Dict{Symbol,Vector{Float64}}
    boundary_position::Dict{Symbol,PositionSeries}
    mass_loss_rate::Vector{Float64}
    extras::SolutionExtras
    gas::GasDiagnostics
    probes::Dict{Symbol,ProbeSamples}
    columns::ColumnSeries
end

_heat_flux_series(nt) = HeatFluxSeries(ntuple(_ -> zeros(nt), 5))
_position_series(nt) = PositionSeries(ntuple(_ -> zeros(nt), 3))

# The residual definition `def` with a thermal boundary kernel of its own,
# whose boundary states no other evaluation writes or reads: the definition
# the outputs of a mesh of more than one dimension are evaluated in.
_own(k) = k
_own(k::ThermalBoundaryKernel) = with_fresh_states(k)
_observer_definition(def::ResidualDefinition) = ResidualDefinition(
    def.layout,
    def.setup,
    map(_own, def.kernels),
    def.closure,
    def.sources,
)

# What the reduction of a state reads besides the state: the kernels, the
# tags, the reference area of the surface, each tag's mean outward normal at
# the reference positions (`NaN` for a tag whose faces close on themselves),
# the probes' cells and, on a moving mesh of more than one dimension, its columns
# (`_MovingMesh`; `nothing` on a line and on a fixed mesh).
struct _SeriesContext{K,C,R,P,N,M}
    thermal::K
    conduction::C
    transfer::R
    eligible::P
    tags::Vector{Symbol}
    surface::Union{Nothing,Symbol}
    back::Union{Nothing,Symbol}
    outflow::Union{Nothing,Vector{Symbol}}
    exposed_area::Float64
    normals::Dict{Symbol,N}
    gas::Vector{Bool}
    extension::Any
    probes::Vector{ProbeLocation}
    motion::M
end

function _SeriesContext(
    def::ResidualDefinition,
    surface,
    back,
    outflow,
    probes::Vector{ProbeLocation} = ProbeLocation[],
)
    topo = def.setup.topology
    ref = def.setup.reference
    phase = find_kernel(PhaseChangeKernel, def.kernels)
    g0 = MeshGeometry{Float64}(topo)
    geometry!(g0, ref.positions, ref.cross_section, topo)
    tags = boundary_tags(topo)
    exposed_area =
        surface === nothing ? NaN :
        sum(g0.face_area[f] for f in boundary_faces(topo, surface))
    return _SeriesContext(
        find_kernel(ThermalBoundaryKernel, def.kernels),
        find_kernel(ConductionKernel, def.kernels),
        find_kernel(RadiativeTransferKernel, def.kernels),
        phase === nothing ? nothing : phase.eligible,
        collect(Symbol, tags),
        surface,
        back,
        outflow_tags(topo, outflow),
        exposed_area,
        Dict(tag => _mean_normal(g0, topo, tag) for tag in tags),
        collect(Bool, map(is_gas, def.setup.material.components)),
        _extension(def),
        probes,
        _mesh_motion(def, topo, g0),
    )
end

# The lines of nodes along the columns of a moving mesh as its series read them: each
# line's node at rest and its far node, the unit vector from the one to the other at
# the reference positions, the reference coordinates of the first, and its weight in
# the mean thickness (summing to one); the faces across the columns with their
# reference normals; and on a mesh of two dimensions those faces in their rows
# (`row_faces`), `nothing` on one of three.
struct _Columns{D,R<:Union{Nothing,RowFaces}}
    ends::Vector{NTuple{2,Int}}
    direction::Vector{SVector{D,Float64}}
    base::Matrix{Float64}
    weight::Vector{Float64}
    faces::Vector{Int}
    normal::Vector{SVector{D,Float64}}
    rows::R
end
_rows(topo::MeshTopology, g0) = nothing
_rows(topo::MeshTopology{2}, g0) = row_faces(topo, g0.node_position, g0.face_normal)

# A moving mesh of more than one dimension: its columns, `nothing` where it declares
# none.
struct _MovingMesh{C}
    columns::C
end

# What the series read of the mesh's motion: nothing on a line, whose own series are
# its nodes', and on a fixed mesh.
_mesh_motion(def, ::MeshTopology{1}, g0) = nothing
_mesh_motion(def, topo::MeshTopology, g0) =
    is_moving(def.layout) ?
    _MovingMesh(_columns(topo, def.setup.reference.positions, def.closure, g0)) : nothing

# The columns of `topo` from its declaration, the reference positions `x` (the `D`
# coordinates of every node in turn) and geometry `g0`, the lines of nodes held at the
# ends the closure holds ([`node_lines`](@ref Pyrolysis.Meshes.node_lines)); `nothing`
# where it declares none. A face is across the columns where no two of its nodes lie
# on one line. A line's weight is its part of the base, the faces across the columns
# whose every node is a line's first, by the components along the line of their sweep
# vectors at its node, so that on straight parallel columns the mean is the volume
# over the base; on a base of no area by equal parts of each face; on lines that share
# no base alike.
function _columns(topo::MeshTopology{D}, x, closure, g0) where {D}
    topo.columns === nothing && return nothing
    positions = [SVector{D}(ntuple(k -> x[D*(n-1)+k], Val(D))) for n = 1:n_nodes(topo)]
    (; lines) = node_lines(topo, positions; at_rest = nodes_at_rest(closure, topo))
    line_of = zeros(Int, n_nodes(topo))
    for (l, line) in enumerate(lines), nd in line
        line_of[nd] = l
    end
    first_node = falses(n_nodes(topo))
    for line in lines
        first_node[line[1]] = true
    end
    chords = [positions[line[end]] - positions[line[1]] for line in lines]
    direction = [chord / norm(chord) for chord in chords]
    faces =
        [f for f = 1:n_faces(topo) if allunique(line_of[nd] for nd in topo.faces[f].nodes)]
    base = [f for f in faces if all(nd -> first_node[nd], topo.faces[f].nodes)]
    weight = zeros(length(lines))
    for f in base, (q, nd) in enumerate(topo.faces[f].nodes)
        weight[line_of[nd]] += abs(dot(g0.face_sweep[q, f], direction[line_of[nd]]))
    end
    if !(sum(weight) > 0)
        for f in base, nd in topo.faces[f].nodes
            weight[line_of[nd]] += 1 / length(topo.faces[f].nodes)
        end
    end
    sum(weight) > 0 || fill!(weight, 1.0)
    return _Columns(
        [(line[1], line[end]) for line in lines],
        direction,
        [positions[line[1]][k] for line in lines, k = 1:D],
        weight ./ sum(weight),
        faces,
        [g0.face_normal[f] for f in faces],
        _rows(topo, g0),
    )
end

# The series of the columns of a moving mesh at `nt` saved times: the base of every
# line and its thicknesses, `NaN` until recorded; empty without columns.
_column_series(::Union{Nothing,_MovingMesh{Nothing}}, nt) =
    ColumnSeries((zeros(0, 0), zeros(0, nt)))
_column_series(m::_MovingMesh{<:_Columns}, nt) =
    ColumnSeries((copy(m.columns.base), fill(NaN, length(m.columns.ends), nt)))

# Entry `k` of the series of a moving mesh from its derived state `ds`: the smallest
# corner fraction of a live cell and, where it declares columns, every line's
# thickness, the largest tilt of a face across them and the rows' alternation. Nothing
# on a line and on a fixed mesh.
_motion_series!(s, k, ds, topo::MeshTopology, ::Nothing) = nothing
function _motion_series!(s, k, ds, topo::MeshTopology, m::_MovingMesh)
    least = Inf
    for i = 1:n_cells(topo)
        ds.active[i] || continue
        q = corner_fraction(cell_corners(ds.x, topo, i))
        q >= least || (least = q)
    end
    s.extras.corner_fraction[k] = isfinite(least) ? least : NaN
    _column_series!(s, k, ds, m.columns)
    return nothing
end
_column_series!(s, k, ds, ::Nothing) = nothing
function _column_series!(s, k, ds, c::_Columns{D}) where {D}
    x = ds.x
    for (l, (a, b)) in enumerate(c.ends)
        chord = SVector{D}(ntuple(j -> x[D*(b-1)+j] - x[D*(a-1)+j], Val(D)))
        s.columns.thickness[l, k] = dot(chord, c.direction[l])
    end
    tilt = 0.0
    for (f, n0) in zip(c.faces, c.normal)
        n = ds.geometry.face_normal[f]
        tilt = max(tilt, 2 * atan(norm(n - n0), norm(n + n0)))
    end
    s.extras.row_tilt[k] = tilt
    _alternation_series!(s, k, ds, c.rows)
    return nothing
end
# The rows' alternation at entry `k`: a mesh's of two dimensions that keeps its row
# faces; nothing on every other.
_alternation_series!(s, k, ds, rows) = nothing
function _alternation_series!(
    s,
    k,
    ds::DerivedState{<:Any,<:Any,<:MeshGeometry{2}},
    rows::RowFaces,
)
    s.extras.row_alternation[k] = row_alternation(rows, ds.geometry.face_normal).largest
    return nothing
end

# The mean thickness of the columns at entry `k`, by their weights; `NaN` without
# columns.
_mean_thickness(s, k, ::Union{Nothing,_MovingMesh{Nothing}}) = NaN
_mean_thickness(s, k, m::_MovingMesh{<:_Columns}) = sum(
    m.columns.weight[l] * s.columns.thickness[l, k] for l in eachindex(m.columns.weight)
)

# The area-weighted mean outward unit normal of the faces of `tag` (a plain
# mean where their area is zero), or `NaN` where the weighted normals cancel.
function _mean_normal(g, topo, tag)
    faces = boundary_faces(topo, tag)
    A = sum(g.face_area[f] for f in faces)
    w(f) = A > 0 ? g.face_area[f] : 1.0
    s = sum(w(f) * g.face_normal[f] for f in faces)
    W = sum(w(f) for f in faces)
    norm_s = sqrt(sum(abs2, s))
    norm_s < 1e-12 * W && return NaN * s
    return s / norm_s
end

# The series of `nt` saved times at their starting values: the extras' (`_extras`),
# the gas diagnostics' and the columns' thicknesses their own, every other zero.
function _Series(ctx::_SeriesContext, material, n, nf, nt)
    tags = ctx.tags
    return _Series(
        Dict(tag => zeros(nt) for tag in tags),
        Dict(tag => zeros(nt) for tag in tags),
        Dict(tag => zeros(nt) for tag in tags),
        Dict(tag => zeros(nt) for tag in tags),
        Dict(tag => _heat_flux_series(nt) for tag in tags),
        Dict(tag => zeros(nt) for tag in tags),
        Dict(tag => _position_series(nt) for tag in tags),
        zeros(nt),
        _extras(nt),
        GasDiagnostics(material, n, nf, nt, tags),
        Dict{Symbol,ProbeSamples}(
            p.name => ProbeSamples((zeros(nt), zeros(length(material.components), nt))) for
            p in ctx.probes
        ),
        _column_series(ctx.motion, nt),
    )
end

# The coordinate of `x` along the unit vector `n`, `Σ x_k n_k` summed from the
# first component, so that on a line it is the product itself, its sign kept.
_coordinate(x, n) = sum(x[k] * n[k] for k in eachindex(x))

# The mean of `v` over the faces `faces` of total area `A`, area-weighted, or
# plain where `A` is zero: a single face's value itself.
_face_mean(v, faces, area, A) =
    sum(v(f) * (A > 0 ? area[f] / A : 1 / length(faces)) for f in faces)

# Entry `j` of every series of `src` copied into entry `k` of `dst`.
_copy_entry!(dst::AbstractVector, k, src::AbstractVector, j) = (dst[k] = src[j]; nothing)
_copy_entry!(dst::AbstractMatrix, k, src::AbstractMatrix, j) =
    (dst[:, k] .= view(src, :, j); nothing)
_copy_entry!(dst::AbstractArray{<:Any,3}, k, src::AbstractArray{<:Any,3}, j) =
    (dst[:, :, k] .= view(src, :, :, j); nothing)
function _copy_entry!(dst::AbstractDict, k, src::AbstractDict, j)
    for (key, v) in dst
        _copy_entry!(v, k, src[key], j)
    end
    return nothing
end
function _copy_entry!(dst::NamedTuple, k, src::NamedTuple, j)
    for key in keys(dst)
        key === :deactivation_times && continue
        _copy_entry!(dst[key], k, src[key], j)
    end
    return nothing
end
_copy_entry!(dst::ColumnSeries, k, src::ColumnSeries, j) =
    _copy_entry!(dst.thickness, k, src.thickness, j)
function _copy_entry!(dst::Union{GasDiagnostics,_Series}, k, src, j)
    for f in fieldnames(typeof(dst))
        f === :species && continue
        _copy_entry!(getfield(dst, f), k, getfield(src, f), j)
    end
    return nothing
end

# The first `count` entries of `s` in series of `nt` entries, the rest at
# their starting values (a mesh of more than one dimension: no cell or face
# arrays).
function _resized(s::_Series, ctx::_SeriesContext, material, count, nt)
    r = _Series(ctx, material, 0, 0, nt)
    for k = 1:count
        _copy_entry!(r, k, s, k)
    end
    return r
end

# Entry `k` of every series unknown: `NaN`, and `-1` for the counts.
_unknown_entry!(x::AbstractVector{<:AbstractFloat}, k) = (x[k] = NaN; nothing)
_unknown_entry!(x::AbstractVector{<:Integer}, k) = (x[k] = -1; nothing)
_unknown_entry!(x::AbstractMatrix{<:AbstractFloat}, k) = (x[:, k] .= NaN; nothing)
_unknown_entry!(x::AbstractMatrix{<:Integer}, k) = (x[:, k] .= -1; nothing)
_unknown_entry!(x::AbstractArray{<:AbstractFloat,3}, k) = (x[:, :, k] .= NaN; nothing)
_unknown_entry!(x::AbstractDict, k) =
    (foreach(v -> _unknown_entry!(v, k), values(x)); nothing)
function _unknown_entry!(x::NamedTuple, k)
    for key in keys(x)
        key === :deactivation_times || _unknown_entry!(x[key], k)
    end
    return nothing
end
_unknown_entry!(x::ColumnSeries, k) = _unknown_entry!(x.thickness, k)
function _unknown_entry!(x::Union{GasDiagnostics,_Series}, k)
    for f in fieldnames(typeof(x))
        f === :species || _unknown_entry!(getfield(x, f), k)
    end
    return nothing
end

# Entry `k` of every series from the state `u` at time `t`, whose residual has
# just been evaluated in `ws` (its derived state and contributions in the
# plain buffers).
function _reduce!(s::_Series, k, u, t, def::ResidualDefinition, ws, ctx::_SeriesContext)
    layout = def.layout
    topo = def.setup.topology
    material = def.setup.material
    NC = n_components(layout)::Int
    n = n_cells(layout)::Int
    line = topo isa MeshTopology{1}
    thermal = ctx.thermal
    x = s.extras
    ds, c = buffers(ws, def, Float64)
    _gas_diagnostics!(s.gas, k, def, ds, c)
    x.energy_rate[k], x.mass_outflow[k] = ledger_rates(def, c, ds)
    x.live_energy[k], x.live_mass[k] = live_inventories(def, ctx.extension, ds, u)
    x.regularized_gradients[k], x.gradient_support[k] =
        ctx.conduction === nothing ? (0, NaN) : gradient_support(ctx.conduction, ds, topo)
    thinnest = Inf
    for i = 1:n
        ds.active[i] || continue
        thinnest = min(thinnest, minimum(cell_extents(cell_corners(ds.x, topo, i))))
        for j = 1:NC
            ctx.gas[j] && (x.gas_generation_rate[k] += c.S_mass[j, i])
        end
        evaporation, condensation = phase_change_exchange(material, ds, i, ctx.eligible)
        x.evaporation_rate[k] += evaporation
        x.condensation_rate[k] += condensation
    end
    exposed_area = ctx.exposed_area
    x.gas_generation_rate[k] /= exposed_area
    x.evaporation_rate[k] /= exposed_area
    x.condensation_rate[k] /= exposed_area
    x.min_cell_thickness[k] = isfinite(thinnest) ? thinnest : NaN
    x.live_cells[k] = count(ds.active)
    top_node = line ? live_face(topo, ds.active, n_faces(topo)) : n_nodes(layout)
    _motion_series!(s, k, ds, topo, ctx.motion)
    x.thickness_history[k] =
        line ? ds.x[max(top_node, 1)] - ds.x[1] : _mean_thickness(s, k, ctx.motion)
    x.cross_section_area_history[k] =
        has_chi(layout) ? measure_value(lateral_measure(topo, ds.A[])) : ds.A[]
    x.total_mass[k] = sum(ds.m) / exposed_area
    outflow = 0.0
    for tag in ctx.tags
        faces = _live_faces(topo, ds.active, tag)
        q = s.boundary_heat_flux[tag]
        p = s.boundary_position[tag]
        if isempty(faces)
            s.boundary_T[tag][k] = NaN
            s.boundary_mass_flux[tag][k] = NaN
            s.boundary_blowing_ratio[tag][k] = NaN
            s.boundary_area[tag][k] = 0.0
            s.boundary_outflow[tag][k] = NaN
            for series in q
                series[k] = NaN
            end
            for series in p
                series[k] = NaN
            end
            continue
        end
        # Area weights, or plain means on faces of zero area (a radial
        # mesh starting at the centre).
        A = sum(ds.geometry.face_area[f] for f in faces)
        wt(f) = A > 0 ? ds.geometry.face_area[f] / A : 1 / length(faces)
        s.boundary_T[tag][k] = sum(c.T_face[f] * wt(f) for f in faces)
        out = sum(
            _outward_sign(topo, ds.active, f) *
            sum(view(c.F_mass, :, f)) *
            ds.geometry.face_area[f] for f in faces
        )
        (ctx.outflow === nothing || tag in ctx.outflow) && (outflow += out)
        s.boundary_area[tag][k] = A
        s.boundary_outflow[tag][k] = out
        s.boundary_mass_flux[tag][k] = sum(
            _outward_sign(topo, ds.active, f) * sum(view(c.F_mass, :, f)) * wt(f) for
            f in faces
        )
        s.boundary_blowing_ratio[tag][k] =
            sum(thermal.states[f].blowing_ratio * wt(f) for f in faces)
        h = _face_heat_fluxes(thermal, tag, faces, c, ds, topo, material, t)
        q.net[k], q.absorbed[k], q.reradiation[k] = h.net, h.absorbed, h.reradiation
        q.convection[k], q.conduction[k] = h.convection, h.conduction
        n̄ = ctx.normals[tag]
        along(f) = _coordinate(ds.geometry.face_center[f], n̄)
        p.mean[k] = sum(along(f) * wt(f) for f in faces)
        p.min[k] = minimum(along, faces)
        p.max[k] = maximum(along, faces)
    end
    surface, back = ctx.surface, ctx.back
    top_faces = surface === nothing ? Int[] : _live_faces(topo, ds.active, surface)
    if isempty(top_faces)
        s.mass_loss_rate[k] = NaN
        x.MLR_gauge[k] = NaN
        for series in (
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
            series[k] = NaN
        end
    else
        A_top = sum(ds.geometry.face_area[f] for f in top_faces)
        s.mass_loss_rate[k] = outflow / A_top
        x.MLR_gauge[k] = outflow / exposed_area
        q = s.boundary_heat_flux[surface]
        x.surface_heat_flux_net[k] = q.net[k]
        x.surface_heat_flux_absorbed[k] = q.absorbed[k]
        x.surface_heat_flux_reradiation[k] = q.reradiation[k]
        x.surface_heat_flux_convection[k] = q.convection[k]
        x.surface_heat_flux_conduction[k] = q.conduction[k]
        x.surface_blowing_ratio[k] = s.boundary_blowing_ratio[surface][k]
        surface_mean(v) = _face_mean(v, top_faces, ds.geometry.face_area, A_top)
        x.surface_pooling_factor[k] = surface_mean(f -> thermal.states[f].pooling_factor)
        x.surface_face_fraction[k] = surface_mean(f -> thermal.states[f].face_fraction)
        x.surface_face_buoyancy[k] = surface_mean(f -> thermal.states[f].face_buoyancy)
        x.surface_emissivity[k] = surface_mean(f -> ds.ε[_live_owner(topo, ds.active, f)])
        x.surface_conductivity[k] =
            surface_mean(f -> boundary_conductivity(thermal, c, ds, topo, f))
    end
    bottom_faces = back === nothing ? Int[] : _live_faces(topo, ds.active, back)
    if isempty(bottom_faces)
        x.back_temperature[k] = NaN
        x.back_heat_flux[k] = NaN
    else
        x.back_temperature[k] = s.boundary_T[back][k]
        x.back_heat_flux[k] = s.boundary_heat_flux[back].net[k]
    end
    if ctx.transfer !== nothing
        crossing = radiation_crossing(ctx.transfer, ds, t)
        x.radiation_absorbed[k] = crossing.absorbed
        x.radiation_emitted[k] = crossing.emitted
        x.radiation_back[k] = crossing.back
    end
    for p in ctx.probes
        r = s.probes[p.name]
        i = p.cell
        r.T[k] = ds.active[i] ? ds.T[i] : NaN
        for j = 1:NC
            r.ξ[j, k] = ds.active[i] ? ds.ξ[j, i] : NaN
        end
    end
    return s
end

# Entry `k` of every series from the state `u` at time `t`, by one evaluation
# of the residual in `ws`; unknown, with a warning that names the time, where
# that residual raises a `TransportFailure`. A function of its own: with this
# `try` in its own body, the solution's constructor, which is compiled for
# each problem's types, takes about twice as long to compile.
function _series_entry!(
    s::_Series,
    k,
    u,
    t,
    du,
    def::ResidualDefinition,
    ws,
    ctx::_SeriesContext,
)
    try
        residual!(du, u, def, t, ws)
        _reduce!(s, k, u, t, def, ws, ctx)
    catch failure
        failure isa TransportFailure || rethrow()
        _unknown_entry!(s, k)
        @warn "integrate(): the outputs at t = $t are unknown: the residual there raised $(sprint(showerror, failure))"
    end
    return nothing
end

"""
	PyrolysisSolution(problem, t, states, def, ws, retcode, solve_time, statistics, raw;
	             deactivation = nothing, outcome = :none, surface = nothing, back = nothing,
	             outflow = nothing)

Reconstruct the fields from the saved state vectors `states`: one residual
evaluation per saved state, under the mask and reference masses its time had
(the events of the [`CellDeactivation`](@ref) `deactivation` before it), fills
the derived state and the kernel contributions (the face temperatures and
mass fluxes among them) in the plain buffers of `ws`. The mask and the
references are left as after the last event. The outcome is the
deactivation's once it ended the solve, else `outcome`. On a mesh of more
than one dimension the saved states are the solution's snapshots and the
fields of a line's shape are empty. The surface and back
series read the faces of the tags [`series_tags`](@ref) gives for `surface`
and `back`, and `mass_loss_rate` the outflow of the tags `outflow` names
(every boundary tag for `nothing`; `solve`).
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
    outflow = nothing,
)
    layout = def.layout
    topo = def.setup.topology
    surface, back = series_tags(topo; surface, back)
    # The context reads the reference positions as they were before any event.
    deactivation === nothing || replay_events!(deactivation, layout, -Inf)
    ctx = _SeriesContext(def, surface, back, outflow)
    NC = n_components(layout)::Int
    n = n_cells(layout)::Int
    nt = length(t)
    line = topo isa MeshTopology{1}
    # A line's fields per saved time; on a mesh of more dimensions the saved
    # states themselves, as snapshots.
    cells = line ? n : 0
    series = _Series(ctx, def.setup.material, cells, line ? n_faces(topo) : 0, nt)
    T = zeros(cells, line ? nt : 0)
    ξ = zeros(NC, cells, line ? nt : 0)
    m = zeros(NC, cells, line ? nt : 0)
    nodal = line && is_moving(layout)
    z = nodal ? zeros(n_nodes(layout), nt) : zeros(0, 0)
    correction = nodal ? zeros(n_nodes(layout), nt) : zeros(0, 0)
    centers = zeros(cells, line ? nt : 0)
    store = line ? nothing : SnapshotStore(def)
    ds, c = buffers(ws, def, Float64)
    du = zeros(state_length(layout))
    for (k, u) in enumerate(states)
        deactivation === nothing || replay_events!(deactivation, layout, t[k])
        # A residual that raises a transport failure has mapped the state first:
        # the cells' fields are known, the series' entry is not.
        _series_entry!(series, k, u, t[k], du, def, ws, ctx)
        store === nothing || (take_snapshot!(store, t[k], u); continue)
        @views T[:, k] .= ds.T
        @views ξ[:, :, k] .= ds.ξ
        @views m[:, :, k] .= ds.m
        for i = 1:n
            centers[i, k] = ds.geometry.cell_center[i][1]
            if !ds.active[i]
                T[i, k] = NaN
                centers[i, k] = NaN
                @views ξ[:, i, k] .= NaN
            end
        end
        if nodal
            top_node = live_face(topo, ds.active, n_faces(topo))
            @views z[:, k] .= ds.x
            @views z[(top_node+1):end, k] .= NaN
            @views correction[:, k] .= ds.c
            @views correction[(top_node+1):end, k] .= NaN
        end
    end
    deactivation === nothing || replay_events!(deactivation, layout, Inf)
    return _solution(
        problem,
        t,
        series,
        T,
        ξ,
        m,
        z,
        correction,
        centers,
        surface,
        back,
        deactivation,
        deactivation === nothing || deactivation.outcome[] === :none ? outcome :
        deactivation.outcome[],
        retcode,
        solve_time,
        statistics,
        raw,
        def;
        snapshots = store,
    )
end

# The solution of the series `s` and the line-shaped arrays.
function _solution(
    problem,
    t,
    s::_Series,
    T,
    ξ,
    m,
    z,
    correction,
    centers,
    surface,
    back,
    deactivation,
    outcome,
    retcode,
    solve_time,
    statistics,
    raw,
    def;
    snapshots::Union{Nothing,SnapshotStore} = nothing,
    probes::Vector{ProbeLocation} = ProbeLocation[],
)
    x = s.extras
    deactivation === nothing ||
        append!(x.deactivation_times, e.t for e in deactivation.events)
    nt = length(t)
    has_surface = surface !== nothing
    surface_T = has_surface ? copy(s.boundary_T[surface]) : fill(NaN, nt)
    if has_surface
        x.surface_mass_flux .= s.boundary_mass_flux[surface]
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
        s.columns,
        s.boundary_T,
        surface_T,
        s.mass_loss_rate,
        s.boundary_mass_flux,
        s.boundary_blowing_ratio,
        s.boundary_area,
        s.boundary_heat_flux,
        s.boundary_outflow,
        s.boundary_position,
        surface,
        back,
        x,
        s.gas,
        snapshots,
        Dict{Symbol,ProbeSeries}(
            p.name => ProbeSeries((
                p.point,
                p.cell,
                p.coordinates,
                s.probes[p.name].T,
                s.probes[p.name].ξ,
            )) for p in probes
        ),
        deactivation === nothing ? DeactivationEvent[] : copy(deactivation.events),
        outcome,
        retcode,
        solve_time,
        statistics,
        raw,
        def,
        deactivation,
    )
end
