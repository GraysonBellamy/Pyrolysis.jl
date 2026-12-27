# ============================================================================
# Per-cell reference data
# ============================================================================

"""
	CellReference

Constants fixed at setup, per cell unless stated:

- `volume`: initial volume `Vᵢ(0)` [m³]
- `solid_mass`: the scale `mˢᵢ(0)` [kg] of the cell's mass tolerances: its
  initial condensed (solid and liquid) mass, or for a cell that starts with
  none its total initial mass, or 1 kg/m³ times its volume
- `mass_scale`: the positive-part scale `δᵢ` [kg] of the caloric extension and
  of the property evaluation
- `volume_floor`: smooth floor [m³] on the volume used for `m/V`
- `capacity_floor`: smooth floor [J/K] on the cell's heat-capacity sum
- `positions`: reference node positions [m], the geometry of a fixed mesh,
  the `D` coordinates of every node in turn
- `thickness`: initial size `hᵢ(0)` [m]: on a line the distance between the
  cell's two nodes, in more dimensions the smallest of the cell's extents
  (`cell_extents`, the mean chords of its quadrilateral or hexahedron; of
  its meridian section on a cylindrical mesh)
- `cross_section`: the cross-section measure `A₀` of the mesh
- `pressure_tolerance`: the pressure budget [Pa] shared by the gas species, from
  which the gas mass tolerances and the guard on the gas masses are sized
"""
struct CellReference
    volume::Vector{Float64}
    solid_mass::Vector{Float64}
    mass_scale::Vector{Float64}
    volume_floor::Vector{Float64}
    capacity_floor::Vector{Float64}
    positions::Vector{Float64}
    thickness::Vector{Float64}
    cross_section::Float64
    pressure_tolerance::Float64
end

import ..Materials: GasTransport, NoGasTransport
using ..Physics: POROSITY_FLOOR, pore_state
using ..Properties: transport_coefficients

# Smooth floor on the cell conductivity [W/(m·K)], far below any material's,
# read by the gas transport's face conductivity and by the gas-bearing
# boundary, whose face temperature divides by it: a trial state with no mass
# left has no conductivity. Conduction and the thermal boundary read the
# unfloored conductivity on every mesh.
const CONDUCTIVITY_FLOOR = 1e-6

# ============================================================================
# State setup
# ============================================================================

"""
	ComponentMask(held, material)

The components each cell holds, `held[j, i]` for component `j` in cell `i`,
and whether each cell holds the material's gases (`gas[i]`; a cell holds every
gas or none). A component a cell does not hold has no mass there: the state
mapping reads its mass as zero and its row is an identity row.
"""
struct ComponentMask
    held::Matrix{Bool}
    gas::Vector{Bool}
end
function ComponentMask(held::AbstractMatrix{Bool}, material::Material)
    gases = findall(is_gas, material.components)
    gas = [any(j -> held[j, i], gases) for i in axes(held, 2)]
    return ComponentMask(Matrix{Bool}(held), gas)
end

"""
	holds(mask, j, i) -> Bool

Whether cell `i` holds component `j` under the [`ComponentMask`](@ref) `mask`
(every cell holds every component under `nothing`).
"""
@inline holds(::Nothing, j, i) = true
@inline holds(mask::ComponentMask, j, i) = @inbounds mask.held[j, i]

"""
	holds_gas(mask, i) -> Bool

Whether cell `i` holds the material's gases under the [`ComponentMask`](@ref)
`mask` (every cell does under `nothing`).
"""
@inline holds_gas(::Nothing, i) = true
@inline holds_gas(mask::ComponentMask, i) = @inbounds mask.gas[i]

"""
	StateSetup

Everything the state mapping reads besides the state vector: the mesh
topology, the material, its caloric laws, the per-cell reference data, for
the inventory form the caloric extension (`nothing` for the temperature
form), the [`GasTransport`](@ref) model, the [`ComponentMask`](@ref) of the
cells' held components (`nothing` when every cell holds every component), and
the material's frames convected with a moving mesh, which [`derive!`](@ref)
turns into the frames at the faces of every state (`nothing` on a line, on a
fixed mesh and without an orientation).
"""
struct StateSetup{
    TopT<:MeshTopology,
    Mat<:Material,
    LawT<:CaloricLaws,
    CalT,
    G<:GasTransport,
    K<:Union{Nothing,ComponentMask},
    Fr,
}
    topology::TopT
    material::Mat
    laws::LawT
    reference::CellReference
    caloric::CalT
    gas::G
    mask::K
    frames::Fr
end

"""
	StateSetup(topology, material, reference, caloric)

The setup with the material's caloric laws built, every cell holding every
component.
"""
StateSetup(topo::MeshTopology, material::Material, reference::CellReference, caloric) =
    StateSetup(
        topo,
        material,
        CaloricLaws(material),
        reference,
        caloric,
        has_gas(material) ? material.gas_transport : NoGasTransport(),
        nothing,
        nothing,
    )

# ============================================================================
# Derived state
# ============================================================================

"""
	DerivedState{NC,T}

The quantities every kernel reads, mapped from the state vector by
[`derive!`](@ref) with the state's element type `T` (a dual number under
automatic differentiation):

- `m`, `ξ`, `ξ⁺`: component masses (as stored), concentrations `m/V`, and the
  positive-part concentrations the property laws evaluate at (`NC × n`)
- `T`, `T_trial`: cell temperatures and their smooth clamp into the property
  bracket
- `V`, `V_eval`: signed geometric cell volumes and their smooth floor
- `cp_sum`: the smoothly floored heat-capacity sum `Σⱼ mⱼ cⱼ(T_trial)` [J/K]
- `h`: component sensible enthalpies at the cell temperature (`NC × n`)
- `x`, `w`, `A`: node positions, node velocities (moving mesh) and the
  cross-section area: the mesh's cross-section measure, or under a variable
  cross section the state's unknown, which gives the metrics their measure
  ([`lateral_measure`](@ref Pyrolysis.Meshes.lateral_measure)); positions and
  velocities hold the `D` components of every node in turn
- `multiplier`: the closure's multipliers per cell (moving mesh,
  multipliers), from which the closure fills the node velocities
- `c`: the node corrections `c = w − vₛ`, the mesh velocity relative to the
  solid's (zero without a correction), filled by `Closures.correction!`
- `θ_A`: the lateral strain rate of the cross section [1/s] (variable cross
  section; zero otherwise)
- `G`, `M`: the conversion-history pair per cell [kg] (history pair)
- `F`: the deformation gradient per cell, column by column (`D² × n`,
  deformation gradient)
- `geometry`: the mesh metrics at `x`
- `frame`: the material's frames at the faces of a mesh that convects them
  with the solid, the `3D` entries of face `f`'s `D × 3` in-plane rows in
  column `f` (no entries otherwise)
- `k`: cell thermal conductivities, smoothly floored at `CONDUCTIVITY_FLOOR`
  (the gas transport and the gas-bearing boundary)
- `k_physical`: the same conductivities unfloored (conduction and the thermal
  boundary); under the material's frames on a mesh of more than one dimension
  both hold the conductivity along the first material axis, which the
  conduction and thermal boundary kernels do not read there
- `ε`, `a`: cell surface emissivities and absorptivities (the mixing-weighted
  sums, which stay in `[0, 1]`)
- `q`, `α`: the radiation rows of every face as stored, row `k` of face `f`
  at `q[k, f]` [W/m²], and the cell absorption coefficients at the
  positive-part concentrations [1/m] (in-depth radiation)
- `φ`, `P`, `mob`: the smoothly floored porosity, the ideal-gas pressure [Pa]
  and the Darcy mobility `κ/μ` with a smoothly floored viscosity [m²/(Pa·s)]
  (both gas transport models)
- `active`: the live cells, those whose rows the layout's mask keeps; the
  kernels skip every face and patch beyond them
- `T_warm`: the latest temperatures of the plain (non-dual) mapping, the
  starting point of the inventory inversion
"""
struct DerivedState{NC,T,G<:MeshGeometry}
    m::Matrix{T}
    ξ::Matrix{T}
    ξ⁺::Matrix{T}
    T::Vector{T}
    T_trial::Vector{T}
    V::Vector{T}
    V_eval::Vector{T}
    cp_sum::Vector{T}
    h::Matrix{T}
    x::Vector{T}
    w::Vector{T}
    multiplier::Vector{T}
    c::Vector{T}
    A::Base.RefValue{T}
    θ_A::Base.RefValue{T}
    G::Vector{T}
    M::Vector{T}
    F::Matrix{T}
    geometry::G
    frame::Matrix{T}
    k::Vector{T}
    k_physical::Vector{T}
    ε::Vector{T}
    a::Vector{T}
    q::Matrix{T}
    α::Vector{T}
    φ::Vector{T}
    P::Vector{T}
    mob::Vector{T}
    p::Matrix{T}
    K::Matrix{T}
    molecular_resistance::Vector{T}
    active::BitVector
    T_warm::Vector{Float64}
end

"""
	DerivedState{T}(layout, setup, T_warm) -> DerivedState

Buffers with element type `T` for `layout`, the geometry of a fixed mesh
already filled. `T_warm` is held, not copied: the derived states of one workspace
share theirs.
"""
function DerivedState{T}(
    layout::StateLayout{NC},
    setup::StateSetup,
    T_warm::Vector{Float64},
) where {T,NC}
    topo = setup.topology
    n = n_cells(layout)
    nn = dimension(layout) * n_nodes(layout)
    ref = setup.reference
    geometry = MeshGeometry{T}(topo)
    x = T.(ref.positions)
    A = Ref{T}(T(ref.cross_section))
    geometry!(geometry, x, A[], topo)
    rows = _convected_rows(setup.frames)
    return DerivedState{NC,T,typeof(geometry)}(
        zeros(T, NC, n),
        zeros(T, NC, n),
        zeros(T, NC, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, NC, n),
        x,
        zeros(T, nn),
        zeros(T, n),
        zeros(T, nn),
        A,
        Ref{T}(zero(T)),
        zeros(T, n),
        zeros(T, n),
        zeros(T, dimension(layout)^2, n),
        geometry,
        zeros(T, rows, rows == 0 ? 0 : n_faces(topo)),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, radiation_rows(layout), n_faces(topo)),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, n),
        zeros(T, NC, n),
        zeros(T, NC, n),
        zeros(T, n),
        trues(n),
        T_warm,
    )
end

# The cross-section measure of the metrics at the derived state: under a variable
# cross section the measure its area gives the mesh ([`lateral_measure`](@ref)), the
# area itself on a line; otherwise the area, the mesh's own measure.
@inline _measure(::StateLayout, topo, ds) = ds.A[]
@inline _measure(::StateLayout{NC,E,Mov,Rad,true}, topo, ds) where {NC,E,Mov,Rad} =
    lateral_measure(topo, ds.A[])

"""
	derive!(ds, u, layout, setup) -> ds

Map the state vector `u` to the derived state.

Order: the live cells from the layout's mask; the geometry from the node
positions (a fixed mesh keeps its precomputed geometry), with the node
velocities or the closure's multipliers, and under a variable cross section
the area and its lateral rate, then the material's frames at the faces where
the setup convects them; the carried fields; the radiation rows; the
masses (exactly zero where the setup's [`ComponentMask`](@ref) says the cell
does not hold the component) and their concentrations, the cell temperatures (the stored
temperature, or the inversion of the enthalpy inventory), their trial clamp,
the heat-capacity sum, the sensible enthalpies, the cell properties with the
absorption coefficients under in-depth radiation, and the pore-gas properties
the gas transport model needs.
"""
function derive!(
    ds::DerivedState{NC,T},
    u::AbstractVector,
    layout::StateLayout{NC},
    setup::StateSetup,
) where {NC,T}
    topo = setup.topology
    ref = setup.reference
    material = setup.material
    n = n_cells(layout)

    @inbounds for i = 1:n
        ds.active[i] = layout.mask[energy_index(layout, i)]
    end
    if is_moving(layout)
        _motion!(ds, u, layout)
        if has_chi(layout)
            ds.A[] = u[area_index(layout)]
            ds.θ_A[] = u[lateral_rate_index(layout)]
        end
        geometry!(ds.geometry, ds.x, _measure(layout, topo, ds), topo)
        _convect!(ds, setup.frames, topo)
    end
    if has_history(layout)
        @inbounds for i = 1:n
            ds.G[i] = u[history_index(layout, i, 1)]
            ds.M[i] = u[history_index(layout, i, 2)]
        end
    end
    if has_deformation(layout)
        D = dimension(layout)
        @inbounds for i = 1:n, b = 1:D, a = 1:D
            ds.F[D*(b-1)+a, i] = u[deformation_index(layout, i, a, b)]
        end
    end
    @inbounds for f in axes(ds.q, 2), k in axes(ds.q, 1)
        ds.q[k, f] = u[radiation_index(layout, f, k)]
    end

    @inbounds for i = 1:n
        V = ds.geometry.cell_volume[i]
        Vf = smooth_floor(V, ref.volume_floor[i])
        ds.V[i] = V
        ds.V_eval[i] = Vf
        δ = ref.mass_scale[i]
        for j = 1:NC
            m = _held_mass(setup.mask, u, mass_index(layout, i, j), j, i)
            ds.m[j, i] = m
            ds.ξ[j, i] = m / Vf
            ds.ξ⁺[j, i] = positive_part(m, δ) / Vf
        end
    end

    _temperatures!(ds, u, layout, setup, energy_state(layout))

    @inbounds for i = 1:n
        Tt = trial_temperature(ds.T[i])
        ds.T_trial[i] = Tt
        m = ntuple(j -> ds.m[j, i], Val(NC))
        C = heat_capacity_sum(zero(T), setup.laws, m, Tt)
        ds.cp_sum[i] = smooth_floor(C, ref.capacity_floor[i])
        h = component_enthalpies(setup.laws, ds.T[i])
        for j = 1:NC
            ds.h[j, i] = h[j]
        end
        raw = _guarded_pore!(ds, i, Tt, material, ref, setup.gas)
        ξ⁺ = ntuple(j -> ds.ξ⁺[j, i], Val(NC))
        v = mixing_volume_fractions(ξ⁺, Tt, material)
        k = conductivity_of_fractions(v, Tt, material)
        ds.k_physical[i] = k
        ds.k[i] = smooth_floor(k, CONDUCTIVITY_FLOOR)
        ds.ε[i], ds.a[i] = surface_properties_of_fractions(v, Tt, material)
        _gas_properties!(ds, i, ξ⁺, Tt, material, setup.gas, raw)
        has_radiation(layout) && (ds.α[i] = effective_absorption(ξ⁺, material))
    end
    return ds
end

# The material's frames at the faces of the derived state's geometry, where
# the setup convects them with the mesh (the kernels' methods); nothing
# otherwise.
@inline _convect!(ds, ::Nothing, topo) = nothing

# The rows of the derived state's buffer of frames per face: none where
# nothing convects.
_convected_rows(::Nothing) = 0

# The mass of component `j` in cell `i`, row `k` of `u`: exactly zero where the
# cell does not hold the component, so that no row depends on its column.
@inline _held_mass(::Nothing, u, k, j, i) = @inbounds u[k]
@inline _held_mass(mask::ComponentMask, u, k, j, i) =
    holds(mask, j, i) ? (@inbounds u[k]) : zero(eltype(u))

# The node positions and the closure's unknowns of a moving mesh.
@inline function _motion!(ds, u, layout::StateLayout)
    D = dimension(layout)
    @inbounds for nd = 1:n_nodes(layout), k = 1:D
        ds.x[D*(nd-1)+k] = u[position_index(layout, nd, k)]
    end
    if closure_unknowns(layout) === :velocities
        @inbounds for nd = 1:n_nodes(layout), k = 1:D
            ds.w[D*(nd-1)+k] = u[velocity_index(layout, nd, k)]
        end
    else
        @inbounds for i = 1:n_cells(layout)
            ds.multiplier[i] = u[multiplier_index(layout, i)]
        end
    end
    return nothing
end

# The raw porosity of cell `i`, with its gas masses guarded on the budget of the
# pressure tolerance. The skeleton holds no gas, so the guard leaves it unchanged.
@inline _guarded_pore!(
    ds::DerivedState{NC},
    i,
    Tt,
    material,
    ref,
    ::NoGasTransport,
) where {NC} = nothing

@inline function _guarded_pore!(
    ds::DerivedState{NC},
    i,
    Tt,
    material,
    ref,
    ::GasTransport,
) where {NC}
    raw = 1-skeletal_volume_fraction(ntuple(j->ds.ξ⁺[j, i], Val(NC)), Tt, material)
    φ = smooth_floor(raw, POROSITY_FLOOR)
    ng = count(is_gas, material.components)
    # Resolve the transition on the same scale as the gas error budget.
    # A much narrower transition lets accepted local errors repeatedly
    # cross its flat negative branch during trace-gas production.
    # max₀≤s≤1 s(1-3s²+2s³) < 0.26, so the total pressure bias
    # remains below 0.26 pressure_tolerance, independently of T and φV.
    pressure_mass_scale=ref.pressure_tolerance/ng*φ*ds.V_eval[i]/(R_GAS*Tt)
    _guard_gas_mass!(ds, material.components, i, 1, pressure_mass_scale)
    return raw
end

# Pore-gas properties of cell `i` at the positive-part concentrations and the
# trial temperature.
@inline _gas_properties!(
    ds::DerivedState{NC},
    i,
    ξ⁺,
    Tt,
    material,
    ::NoGasTransport,
    raw,
) where {NC} = nothing

@inline function _gas_properties!(
    ds::DerivedState{NC},
    i,
    ξ⁺,
    Tt,
    material,
    ::GasTransport,
    raw,
) where {NC}
    ps = pore_state(ξ⁺, Tt, material, raw)
    co = transport_coefficients(ξ⁺, Tt, material, ps.φ)
    ds.φ[i] = ps.φ
    ds.P[i] = ps.P
    ds.mob[i] = co.κ/smooth_floor(material.gas_viscosity(Tt), MU_FLOOR)
    ds.molecular_resistance[i] = co.t
    for j = 1:NC
        ds.p[j, i] = ps.p[j]
        ds.K[j, i] = co.K[j]
    end
    return nothing
end

@inline function _temperatures!(
    ds::DerivedState,
    u::AbstractVector,
    layout::StateLayout,
    setup::StateSetup,
    ::TemperatureState,
)
    @inbounds for i = 1:n_cells(layout)
        ds.T[i] = u[energy_index(layout, i)]
    end
    return nothing
end

function _temperatures!(
    ds::DerivedState{NC,T},
    u::AbstractVector,
    layout::StateLayout,
    setup::StateSetup,
    ::EnthalpyState,
) where {NC,T}
    ext = setup.caloric
    laws = setup.laws
    @inbounds for i = 1:n_cells(layout)
        m = ntuple(j -> ds.m[j, i], Val(NC))
        Ti, _ = invert_caloric(ext, laws, u[energy_index(layout, i)], m, i, ds.T_warm[i])
        ds.T[i] = Ti
        T === Float64 && isfinite(Ti) && (ds.T_warm[i] = Ti)
    end
    return nothing
end

"""
	energy_state_value(energy, setup, T, m, i)

The energy state of cell `i` with temperature `T` and masses `m`: `T` itself in
the temperature form; in the inventory form the extended relation of the
cell's [`CaloricExtension`](@ref), so the inversion returns `T` exactly.
"""
@inline energy_state_value(::TemperatureState, setup, T, m, i) = T
@inline energy_state_value(::EnthalpyState, setup, T, m, i) =
    extended_energy(setup.caloric, setup.laws, T, m, i)

@inline _guard_gas_mass!(ds, ::Tuple{}, i, j, scale) = nothing
@inline function _guard_gas_mass!(ds, cs::Tuple, i, j, scale)
    comp=first(cs)
    if is_gas(comp)
        ds.ξ⁺[j, i]=positive_part(ds.m[j, i], molar_mass(comp)*scale)/ds.V_eval[i]
    end
    _guard_gas_mass!(ds, Base.tail(cs), i, j+1, scale)
    return nothing
end
