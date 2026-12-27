# ============================================================================
# Per-cell reference data and tolerance vectors
# ============================================================================

# Smooth floor on the volume used for m/V, as a fraction of the initial
# volume. A cell deactivates long before its volume approaches it.
const VOLUME_FLOOR_FRACTION = 1e-8

# Mass scale of a cell that starts with no condensed mass: its total initial
# mass, or, for an empty cell, 1 kg/m³ over its volume.
@inline function _mass_tolerance_scale(m_solid, m_total, V)
    m_solid > 0 && return m_solid
    m_total > 0 && return m_total
    return 1.0 * V
end

"""
	CellReference(mesh, m0, material; reltol, threshold, pressure_tolerance = 1.0)

The per-cell reference data of a mesh whose cells hold the initial component
masses `m0` (`NC × n`): initial volumes, the initial condensed mass, the
positive-part scale `δᵢ = reltol · threshold · mˢᵢ(0)` (the cell's mass
absolute tolerance), the volume floor, the heat-capacity floor
`RHO_CP_FLOOR · Vᵢ(0)` and the initial sizes. `pressure_tolerance` [Pa] is kept
as given.
"""
function CellReference(
    mesh::Mesh,
    m0::AbstractMatrix{Float64},
    material::Material{NC};
    reltol::Float64,
    threshold::Float64,
    pressure_tolerance::Float64 = 1.0,
) where {NC}
    topo = mesh.topology
    n = n_cells(topo)
    size(m0) == (NC, n) || throw(DimensionMismatch("m0 must be $NC × $n"))
    x = reduce(vcat, mesh.positions)
    g = MeshGeometry{Float64}(topo)
    geometry!(g, x, topo.cross_section, topo)
    V0 = copy(g.cell_volume)
    all(>(0), V0) || throw(ArgumentError("every initial cell volume must be positive"))
    condensed = ntuple(j -> !is_gas(material.components[j]), Val(NC))
    m_solid = [sum(m0[j, i] for j = 1:NC if condensed[j]; init = 0.0) for i = 1:n]
    m_total = [sum(m0[:, i]) for i = 1:n]
    scale = [_mass_tolerance_scale(m_solid[i], m_total[i], V0[i]) for i = 1:n]
    δ = reltol * threshold .* scale
    return CellReference(
        V0,
        scale,
        δ,
        VOLUME_FLOOR_FRACTION .* V0,
        RHO_CP_FLOOR .* V0,
        x,
        _sizes(topo, x),
        topo.cross_section,
        pressure_tolerance,
    )
end

# The initial size of every cell: its smallest extent, on a line the distance
# between its nodes.
_sizes(topo::MeshTopology, x) =
    [minimum(cell_extents(cell_corners(x, topo, i))) for i = 1:n_cells(topo)]

# The initial length over which the lateral rate of a variable cross section becomes
# a velocity, from the flat node positions `x`: a line's thickness; a planar section's
# whole extent along its lateral axis, the one its columns do not run along, which
# bounds every node's distance from the plane the section shrinks towards, a plane the
# tolerances do not know; a meridian section's largest radius, since it shrinks
# towards its axis. A section under a variable cross section declares its columns
# along a coordinate axis.
_lateral_length(x, ::MeshTopology{1}) = x[end] - x[1]
function _lateral_length(x, topo::MeshTopology{2})
    lo, hi = extrema(view(x, (3-topo.columns::Int):2:length(x)))
    return hi - lo
end
_lateral_length(x, ::MeridianTopology) = maximum(view(x, 1:2:length(x)))

"""
	abstol_vector(layout, setup, m0, T0; reltol, abstol, threshold,
	              radiation_scale = 1.0, time_scale = 1.0) -> Vector{Float64}

Absolute tolerance per row. Condensed mass rows use `reltol · threshold · mˢᵢ(0)`, with
`mˢᵢ(0)` the cell's total initial condensed mass (never a per-species
inventory, which is zero for a product). Gas mass rows divide the pressure
budget equally among gas species: `pressure_tolerance · Mⱼ φᵢ Vᵢ/(Ng R Tᵢ)`
at initialization. The integrator also checks proposed-state pressure errors
as temperature and pore volume evolve. Temperature rows use `abstol` [K];
enthalpy rows `threshold · mˢᵢ(0) · c_p,ref · abstol`, so a cell at the
deactivation threshold resolves its temperature to `abstol` as the
temperature form does; radiation rows `reltol · radiation_scale`, the
scale of the radiative fluxes [W/m²].

On a moving line: the position of node `n` `reltol · threshold · h_n`, with
`h_n` the length of the shorter of the cells around it, so a position error
moves a cell's concentrations by the relative amount its mass tolerance
allows; the node velocities that over `time_scale` [s], the first step. On a
moving mesh of more dimensions `h_{n,k}` is the smallest initial extent along
axis `k` of the cells around node `n`
([`cell_extents`](@ref Pyrolysis.Meshes.cell_extents)). Where a closure's
multipliers move it: coordinate `k` of the node's position `reltol · h_{n,k}`,
so a position error moves a cell's concentrations by the relative amount a
component's `reltol · m` allows, as the masses held in quantity are held; the
multipliers, a velocity times a length, `reltol · hᵢ² / time_scale`, `hᵢ` the
cell's smallest initial extent. Where the node velocities are unknowns (a
prescribed mesh velocity): the position `reltol · threshold · h_{n,k}` and the
velocity that over `time_scale`, as on a line. On either: the history pair the mass
tolerance of its cell; the deformation gradient `reltol`; the cross-section
area `reltol · A₀`; and its lateral rate the smallest `reltol · threshold ·
h_{n,k} / time_scale` of the mesh, whichever unknowns move it, over the initial
length the rate stretches: a line's thickness, a planar section's lateral extent,
a meridian section's largest radius.
"""
function abstol_vector(
    layout::StateLayout{NC},
    setup::StateSetup,
    m0::AbstractMatrix{Float64},
    T0::AbstractVector{Float64};
    reltol::Float64,
    abstol::Float64,
    threshold::Float64,
    radiation_scale::Float64 = 1.0,
    time_scale::Float64 = 1.0,
) where {NC}
    tol = fill(abstol, state_length(layout))
    for f = 1:n_nodes(layout), k = 1:radiation_rows(layout)
        tol[radiation_index(layout, f, k)] = reltol * radiation_scale
    end
    ref = setup.reference
    if is_moving(layout)
        x = ref.positions
        D = dimension(layout)
        topo = setup.topology
        h = fill(Inf, D, n_nodes(layout))
        for i = 1:n_cells(layout)
            e = cell_extents(cell_corners(x, topo, i))
            for nd in topo.cells[i].nodes, k = 1:D
                h[k, nd] = min(h[k, nd], e[k])
            end
        end
        w_min = Inf
        τ = reltol * _mesh_threshold(layout, threshold)
        for nd = 1:n_nodes(layout), k = 1:D
            tol[position_index(layout, nd, k)] = τ * h[k, nd]
            w_tol = reltol * threshold * h[k, nd] / time_scale
            closure_unknowns(layout) === :velocities &&
                (tol[velocity_index(layout, nd, k)] = w_tol)
            w_min = min(w_min, w_tol)
        end
        if closure_unknowns(layout) === :multipliers
            for i = 1:n_cells(layout)
                tol[multiplier_index(layout, i)] = τ * ref.thickness[i]^2 / time_scale
            end
        end
        if has_chi(layout)
            tol[area_index(layout)] = reltol * ref.cross_section
            tol[lateral_rate_index(layout)] = w_min / _lateral_length(x, topo)
        end
    end
    for i = 1:n_cells(layout)
        for j = 1:NC
            comp = setup.material.components[j]
            if is_gas(comp)
                ξ = ntuple(k->m0[k, i]/ref.volume[i], Val(NC))
                φ = pore_state(ξ, T0[i], setup.material).φ
                ng = count(is_gas, setup.material.components)
                tol[mass_index(layout, i, j)] =
                    ref.pressure_tolerance/ng*φ*ref.volume[i]*molar_mass(comp)/(R_GAS*T0[i])
            else
                tol[mass_index(layout, i, j)] = ref.solid_mass[i] * reltol * threshold
            end
        end
        if has_history(layout)
            for k = 1:2
                tol[history_index(layout, i, k)] = ref.solid_mass[i] * reltol * threshold
            end
        end
        if has_deformation(layout)
            D = dimension(layout)
            for b = 1:D, a = 1:D
                tol[deformation_index(layout, i, a, b)] = reltol
            end
        end
        tol[energy_index(layout, i)] = _energy_tolerance(
            energy_state(layout),
            setup.laws,
            ref,
            m0,
            T0,
            i,
            abstol,
            threshold,
        )
    end
    return tol
end

# The factor of `reltol` in the tolerances of a moving mesh's positions and
# multipliers: the mass tolerance's `threshold` where the node velocities are
# unknowns (a line, a prescribed mesh velocity); none where a closure's
# multipliers move the mesh, since there the positions and the multipliers, `D`
# coordinates per node and one multiplier per cell, would otherwise set the
# step, held tighter by that factor than the masses present in quantity whose
# concentrations they carry.
@inline _mesh_threshold(layout::StateLayout, threshold) =
    closure_unknowns(layout) === :multipliers ? 1.0 : threshold

@inline _energy_tolerance(::TemperatureState, laws, ref, m0, T0, i, abstol, threshold) =
    abstol

function _energy_tolerance(::EnthalpyState, laws, ref, m0, T0, i, abstol, threshold)
    c = component_heat_capacities(laws, T0[i])
    mtot = sum(view(m0, :, i))
    cp_ref =
        mtot > 0 ? sum(m0[j, i] * c[j] for j in eachindex(c)) / mtot : sum(c) / length(c)
    return threshold * ref.solid_mass[i] * cp_ref * abstol
end
