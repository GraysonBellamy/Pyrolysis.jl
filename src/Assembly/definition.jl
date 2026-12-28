# ============================================================================
# Problem definition and workspace
# ============================================================================

"""
	NoSources

No external sources: the residual is the physics alone.
"""
struct NoSources end

"""
	VolumetricSources{FM,FE}

External sources for verification by manufactured solutions, pure functions
of position and time so the Jacobian stays exact:

- `mass(z, t) -> NTuple{NC}`: volumetric mass source of every component
  [kg/(m³·s)], added to the mass rows as `S V`;
- `energy(z, t)`: the temperature-rate source [K/s], added to the energy row as
  `S_T` in the temperature form and as `(Σⱼ mⱼ c_p,ⱼ) S_T` in the inventory form.

Either may be `nothing`. Positions are the cell centers: the coordinate `z`
on a line, an `SVector{D}` in more dimensions.
"""
struct VolumetricSources{FM,FE}
    mass::FM
    energy::FE
end

"""
	ResidualDefinition

The immutable definition the residual is a pure function of, together with
the state vector, the time and the workspace: the state layout, the state
setup (topology, material, reference data, caloric extension), the kernels
in assembler order, the mesh closure (`nothing` on a fixed mesh), and the
external sources.
"""
struct ResidualDefinition{L<:StateLayout,S<:StateSetup,K<:Tuple,Cl,Src}
    layout::L
    setup::S
    kernels::K
    closure::Cl
    sources::Src
end

"""
	ResidualWorkspace

The mutable buffers of one residual evaluation: the derived state and the
kernel contributions with `Float64` elements, and their twins for every
dual-number element type automatic differentiation evaluates the residual at,
built on first use.
"""
struct ResidualWorkspace{DS<:DerivedState,C<:Contributions}
    derived::DS
    contributions::C
    dual::IdDict{DataType,Any}
    T_warm::Vector{Float64}
end

@inline _n_reactions(def::ResidualDefinition) = n_reactions(def.setup.material)

"""
	ResidualWorkspace(def, T0) -> ResidualWorkspace

Buffers for `def`, the inventory inversion warm-started at the cell
temperatures `T0`.
"""
function ResidualWorkspace(def::ResidualDefinition, T0::AbstractVector{<:Real})
    layout = def.layout
    T_warm = Float64.(T0)
    ds = DerivedState{Float64}(layout, def.setup, T_warm)
    c = Contributions{Float64}(
        n_components(layout),
        _n_reactions(def),
        n_cells(layout),
        n_faces(def.setup.topology),
        n_nodes(layout),
        dimension(layout);
        radiation_rows = radiation_rows(layout),
        axis_rows = axis_rows(def.kernels),
        transport_rows = transport_rows(def.kernels),
    )
    return ResidualWorkspace(ds, c, IdDict{DataType,Any}(), T_warm)
end

# The concrete type of the buffers with element type `T`: the table is untyped
# and the contributions take their component count at run time, so both
# branches of `buffers` assert it.
_buffer_type(
    ::ResidualDefinition{<:StateLayout{NC},<:StateSetup{<:MeshTopology{D}}},
    ::Type{T},
) where {NC,D,T} = Tuple{DerivedState{NC,T,MeshGeometry{D,T}},Contributions{NC,T}}

"""
	buffers(ws, def, T) -> (derived, contributions)

The derived state and contributions with element type `T`.
"""
@inline buffers(ws::ResidualWorkspace, def::ResidualDefinition, ::Type{Float64}) =
    (ws.derived, ws.contributions)
function buffers(ws::ResidualWorkspace, def::ResidualDefinition, ::Type{T}) where {T}
    b = get(ws.dual, T, nothing)
    b === nothing || return b::_buffer_type(def, T)
    layout = def.layout
    ds = DerivedState{T}(layout, def.setup, ws.T_warm)
    c = Contributions{T}(
        n_components(layout),
        _n_reactions(def),
        n_cells(layout),
        n_faces(def.setup.topology),
        n_nodes(layout),
        dimension(layout);
        radiation_rows = radiation_rows(layout),
        axis_rows = axis_rows(def.kernels),
        transport_rows = transport_rows(def.kernels),
    )
    ws.dual[T] = (ds, c)
    return (ds, c)::_buffer_type(def, T)
end
