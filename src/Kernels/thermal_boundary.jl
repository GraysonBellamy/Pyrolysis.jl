# ============================================================================
# Thermal boundary conditions
# ============================================================================

"""
	BoundaryPatch{BC}

The boundary faces carrying one tag and the condition applied on them.
"""
struct BoundaryPatch{BC}
    tag::Symbol
    faces::Vector{Int}
    bc::BC
end

"""
	ThermalBoundaryKernel{P<:Tuple,R,L,A,X,B,F,C} <: Kernel

The energy flux through every boundary face, one [`BoundaryPatch`](@ref) per
boundary tag, written along the outward face normal, and the face temperature.
A patch applies on the face that bounds the live cells on its side
(`Meshes.live_face`): after cells beyond it are deactivated, the face of the
outermost live cell. On a mesh of more than one dimension, where cells leave
by element death, a face between a live cell and a dead one is a boundary face
of the live cell, its normal turned out of it, and carries the condition of
the exposed tag (`exposed`, the condition itself, or `nothing` on a line).

For gas-free boundaries, a prescribed temperature or heat flux, or an
adiabatic face, gives the flux in closed form. Other conditions solve
`q_bc(T_s) = k (T_s − T_cell) / d` with a qualified local root and implicit
derivatives. Properties are evaluated at the trial temperature; a failed or
singular root raises `TransportFailure`. The cell's emissivity and
absorptivity supply its radiative members. `states` holds per-face diagnostics.

Gas-bearing boundaries bind the complete mass and thermal closure. Outflow
carries surface enthalpy and inflow carries the specified reservoir enthalpy.
An LTE thermal film converts its heat to the reservoir control surface using
`q_r=q_s+H_r-H_s`; adiabatic and prescribed-heat conditions use `H_r` directly.
The assembled outward energy `H_r-q_r` includes incoming energy exactly once.

The conductivity is the cell's tensor `K`: `k I`, `k` the cell's unfloored
conductivity, where `frames` is `nothing`; under the material's frames at the
faces ([`FaceFrames`](@ref), or [`ConvectedFrames`](@ref) on a moving mesh,
shared with the [`ConductionKernel`](@ref)) the
in-plane block `Σ_a k_a p_a p_aᵀ` of the frame at the face, `k_a` the cell's
conductivities along the material axes. The flux conducted from the face into
its cell is
`(n·K·n)(T_s − T_cell)/d + t·∇T_cell`, `t = K n − (n·K·n)(x_f − x_cell)/d`
tangential to the face and `∇T_cell` the conduction kernel's least-squares
gradient, so a linear field's flux is exact; the surface balance solves for
`T_s` with the cross part folded into the cell temperature. Where `n·K·n`
vanishes the face is insulated: it conducts nothing, and its temperature is
the cell's (a prescribed temperature stays prescribed). On a line there is no
cross part and `n·K·n` is the cell's unfloored conductivity; in the two-point
form of a K-orthogonal mesh (`frames` a [`TwoPoint`](@ref)) there is none
either, and no face reads the cell's gradient. Under frames a
face held at a prescribed temperature reads, in place of `t·∇T_cell`, the
derivative of the prescribed temperature along the face ([`HeldValue`](@ref)),
and its cell's gradient is fitted to second order ([`FaceFrames`](@ref)); a
face that element death exposes keeps the cell's gradient.

A condition with [`AtFace`](@ref) parameters is bound at each face it applies
on, at the face's centre and the time: on a fixed mesh (`fixed`, `Val(true)`)
the plain centre, on a moving one the centre the state gives.

A face whose cell holds no gas ([`ComponentMask`](@ref)) exchanges none,
whatever its mass condition: it takes the thermal condition alone, as an
impermeable face does. `closed` marks those faces, or is `nothing`.
"""
struct ThermalBoundaryKernel{P<:Tuple,R,L,A,X,B,F,C} <: Kernel
    patches::P
    d_floor::Vector{Float64}
    states::Vector{BoundaryState}
    radiation_model::R
    laws::L
    frames::A
    exposed::X
    exchange::B
    pressure_tolerance::Float64
    fixed::F
    closed::C
end

"""
	ThermalBoundaryKernel(topology, geometry, bc_set; radiation_model = SURFACE_ABSORPTION,
	                      laws = nothing, frames = nothing, exposed = :top,
	                      material = nothing, pressure_tolerance = 1.0, closed = nothing,
	                      gas_frames = nothing)

One patch per boundary tag of the mesh, holding the thermal condition the
boundary-condition set assigns to that tag (adiabatic for a tag it does not
name; a tag it names that the mesh lacks is refused); `laws` are the caloric
laws when gas crosses the boundary faces; `frames` the material's frames at
the faces, those of the [`ConductionKernel`](@ref) ([`FaceFrames`](@ref), or
[`ConvectedFrames`](@ref) on a moving mesh; `nothing` where each cell has one
conductivity; a table or `nothing` in a [`TwoPoint`](@ref) where the conduction
is two-point), each face's flux then formed
in the frame of the face from the conductivities along the material axes the
conduction kernel stores; `exposed` the tag whose condition the faces element death exposes take there,
`material` the material whose gases the boundary faces exchange under their mass
conditions (`nothing`, or one without gases, for the thermal conditions alone),
`pressure_tolerance` [Pa] the width of the guard on the surface pressure's trial
states, `closed` the faces that exchange no gas (by face; `nothing` for none), and
`gas_frames` the frames each tag's gas binding reads its transport
coefficients along the face normal with ([`FaceFrames`](@ref), or
[`ConvectedFrames`](@ref) on a moving mesh; `nothing` where the gas transport
laws and the conductivity are one per cell).
"""
function ThermalBoundaryKernel(
    topo::MeshTopology{D},
    g::MeshGeometry,
    bc_set::BoundaryConditionSet;
    radiation_model::RadiationModel = SURFACE_ABSORPTION,
    laws::Union{Nothing,CaloricLaws} = nothing,
    frames = nothing,
    exposed::Symbol = :top,
    material = nothing,
    pressure_tolerance::Real = 1.0,
    closed::Union{Nothing,Vector{Bool}} = nothing,
    gas_frames = nothing,
) where {D}
    tags = boundary_tags(topo)
    check_condition_tags(bc_set, tags)
    patches = Tuple(
        BoundaryPatch(tag, boundary_faces(topo, tag), thermal_condition(bc_set, tag))
        for tag in tags
    )
    d = zeros(n_faces(topo))
    for f = 1:n_faces(topo)
        o = topo.faces[f].cells[1]
        d[f] = DISTANCE_FLOOR_FRACTION * center_to_face_distance(g, topo, f, o)
    end
    states = [BoundaryState() for _ = 1:n_faces(topo)]
    condition =
        D == 1 || !(exposed in tags) ? nothing :
        only(p.bc for p in patches if p.tag === exposed)
    return ThermalBoundaryKernel(
        patches,
        d,
        states,
        radiation_model,
        laws,
        frames,
        condition,
        material===nothing || !has_gas(material) ? nothing :
        Tuple(
            GasBoundaryBinding(mass_condition(bc_set, tag), material, gas_frames) for
            tag in tags
        ),
        Float64(pressure_tolerance),
        Val(is_fixed(topo)),
        closed,
    )
end

"""
	with_fresh_states(kernel::ThermalBoundaryKernel) -> ThermalBoundaryKernel

The same kernel with a `states` vector of its own, fresh `BoundaryState`s: an
evaluation through it writes nothing another evaluation through `kernel`
reads.
"""
with_fresh_states(k::ThermalBoundaryKernel) = ThermalBoundaryKernel(
    k.patches,
    k.d_floor,
    [BoundaryState() for _ in k.states],
    k.radiation_model,
    k.laws,
    k.frames,
    k.exposed,
    k.exchange,
    k.pressure_tolerance,
    k.fixed,
    k.closed,
)

function contribute!(
    c::Contributions,
    kernel::ThermalBoundaryKernel,
    ds::DerivedState,
    topo::MeshTopology,
    material,
    t,
)
    _boundary_patches!(c, kernel.patches, kernel.exchange, kernel, ds, topo, material, t)
    _exposed!(c, kernel.exposed, kernel, ds, topo, material, t)
    return c
end

# The position an `AtFace` parameter of face `f` reads: the face centre, a
# number on a line, its plain value where the mesh is fixed.
@inline _face_position(::Val{false}, x::SVector{1}) = x[1]
@inline _face_position(::Val{false}, x::SVector) = x
@inline _face_position(::Val{true}, x::SVector{1}) = primal(x[1])
@inline _face_position(::Val{true}, x::SVector) = map(primal, x)

"""
	bound_condition(kernel, x, ds, f, t)

The condition, reservoir or binding `x` with its [`AtFace`](@ref) parameters
bound at face `f` and time `t` (`x` itself when it has none).
"""
@inline bound_condition(kernel::ThermalBoundaryKernel, x, ds, f, t) =
    face_dependent(x) ?
    bind_face(x, _face_position(kernel.fixed, ds.geometry.face_center[f]), t) : x

# The faces between a live cell and a dead one, under the exposed condition.
@inline _exposed!(c, ::Nothing, kernel, ds, topo, material, t) = nothing
function _exposed!(c, bc, kernel, ds, topo, material, t)
    @inbounds for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        (nb == 0 || ds.active[o] == ds.active[nb]) && continue
        bf = bound_condition(kernel, bc, ds, f, t)
        q, T_s = boundary_energy_flux(bf, f, kernel, c, ds, topo, material, t)
        σ = ds.active[o] ? 1 : -1
        c.F_energy[f] += σ * q
        c.T_face[f] = T_s
    end
    return nothing
end

# Peel the patch tuple so each patch's condition is a concrete type.
@inline _patches!(c, ::Tuple{}, kernel, ds, topo, material, t) = nothing
@inline function _patches!(c, patches::Tuple, kernel, ds, topo, material, t)
    p = first(patches)
    @inbounds for f0 in p.faces
        f = live_face(topo, ds.active, f0)
        f == 0 && continue
        bc = bound_condition(kernel, p.bc, ds, f, t)
        q, T_s = boundary_energy_flux(bc, f, kernel, c, ds, topo, material, t)
        c.F_energy[f] += q
        c.boundary_heat[f] = -q
        c.T_face[f] = T_s
    end
    return _patches!(c, Base.tail(patches), kernel, ds, topo, material, t)
end

# The boundary cell of face `f`, its live side, and its smoothly floored
# center-to-face distance.
@inline function _boundary_cell(kernel, ds, topo, f)
    o, nb = topo.faces[f].cells
    i = nb == 0 || ds.active[o] ? o : nb
    d = smooth_floor(center_to_face_distance(ds.geometry, topo, f, i), kernel.d_floor[f])
    return i, d
end

# The sign of face `f`'s normal out of its cell `i`.
@inline _outward(topo, f, i) = topo.faces[f].cells[1] == i ? 1 : -1

# The normal conductivity `n·K·n` of boundary face `f`'s cell `i` and the cross
# part `t·∇T_i` of the flux conducted from the face into the cell, none on a
# line.
@inline function _boundary_conduction(A, c, ds, topo::MeshTopology{D}, f, i, d) where {D}
    g = ds.geometry
    n = _outward(topo, f, i) * g.face_normal[f]
    Kn = cell_tensor(A, ds, i) * n
    k_n = dot(n, Kn)
    D == 1 && return k_n, zero(eltype(ds.T))
    t = Kn - k_n * (g.face_center[f] - g.cell_center[i]) / d
    return k_n, dot(t, cell_gradient(c, Val(D), i))
end

# A face whose cell conducts nothing normal to it, decided on the plain value:
# no flux, and the cell's temperature.
@inline _insulated(ds, i) = (zero(eltype(ds.T)), ds.T[i])

"""
	boundary_conductivity(kernel::ThermalBoundaryKernel, c, ds, topology, f) -> Real

The conductivity normal to boundary face `f` [W/(m·K)] that the flux conducted
into its cell uses: the cell's unfloored conductivity on a line, `n·K·n` of its
tensor at the face otherwise; zero where the cell holds no conducting mass, the
face then insulated.
"""
function boundary_conductivity(kernel::ThermalBoundaryKernel, c::Contributions, ds, topo, f)
    i, d = _boundary_cell(kernel, ds, topo, f)
    return first(_boundary_conduction(kernel.frames, c, ds, topo, f, i, d))
end

"""
	boundary_condition(kernel::ThermalBoundaryKernel, tag) -> AbstractThermalBC

The thermal condition the kernel applies on the faces of boundary tag `tag`.
"""
function boundary_condition(kernel::ThermalBoundaryKernel, tag::Symbol)
    for p in kernel.patches
        p.tag === tag && return p.bc
    end
    throw(ArgumentError("the thermal boundary kernel has no patch for the tag :$tag"))
end

"""
	conducted_flux(kernel::ThermalBoundaryKernel, c, ds, topology, f) -> Real

The heat flux [W/m²] conducted from boundary face `f` into its cell,
`k (T_s − T_cell)/d` with `k` the conductivity normal to the face, and on a mesh
of more than one dimension the cross part `t·∇T_cell` beside it
([`ThermalBoundaryKernel`](@ref)), at the face temperature of the contributions
`c`.
"""
function conducted_flux(kernel::ThermalBoundaryKernel, c::Contributions, ds, topo, f)
    i, d = _boundary_cell(kernel, ds, topo, f)
    k, χ = _boundary_conduction(kernel.frames, c, ds, topo, f, i, d)
    return k * (c.T_face[f] - ds.T[i]) / d + χ
end

"""
	conducted_flux(kernel::ThermalBoundaryKernel, bc, c, ds, topology, f) -> Real

The same under the condition `bc` bound at face `f` ([`bound_condition`](@ref)):
the flux the residual conducts there.
"""
conducted_flux(kernel::ThermalBoundaryKernel, bc, c::Contributions, ds, topo, f) =
    conducted_flux(kernel, c, ds, topo, f)

"""
	boundary_energy_flux(bc, f, kernel, c, ds, topology, material, t) -> (q, T_s)

Outward energy flux per unit area [W/m²] through boundary face `f` under the
thermal condition `bc`, and the face temperature [K].
"""
@inline function boundary_energy_flux(
    ::AdiabaticBC,
    f,
    kernel,
    c::Contributions,
    ds,
    topo,
    material,
    t,
)
    # No flux, at the face temperature through which the cell conducts
    # nothing, the one a zero `HeatFluxBC` takes: `T_i − χ d/k`, the cell's
    # own where the cross part `χ` is zero (on a line).
    i, d = _boundary_cell(kernel, ds, topo, f)
    k, χ = _boundary_conduction(kernel.frames, c, ds, topo, f, i, d)
    primal(k) <= 0 && return _insulated(ds, i)
    return zero(eltype(ds.T)), ds.T[i] - χ * d / k
end

@inline function boundary_energy_flux(
    bc::HeatFluxBC,
    f,
    kernel,
    c::Contributions,
    ds,
    topo,
    material,
    t,
)
    i, d = _boundary_cell(kernel, ds, topo, f)
    k, χ = _boundary_conduction(kernel.frames, c, ds, topo, f, i, d)
    primal(k) <= 0 && return _insulated(ds, i)
    q_in = evaluate_param(bc.flux, t) + zero(eltype(ds.T))
    return -q_in, ds.T[i] + (q_in - χ) * d / k
end

@inline function boundary_energy_flux(
    bc::DirichletThermalBC,
    f,
    kernel,
    c::Contributions,
    ds,
    topo,
    material,
    t,
)
    i, d = _boundary_cell(kernel, ds, topo, f)
    k, χ = _boundary_conduction(kernel.frames, c, ds, topo, f, i, d)
    T_bc = evaluate_param(bc.T, t) + zero(eltype(ds.T))
    return k * (ds.T[i] - T_bc) / d - χ, T_bc
end

@inline function boundary_energy_flux(
    bc::AbstractThermalBC,
    f,
    kernel,
    c::Contributions{NC},
    ds,
    topo,
    material,
    t,
) where {NC}
    i, d = _boundary_cell(kernel, ds, topo, f)
    k, χ = _boundary_conduction(kernel.frames, c, ds, topo, f, i, d)
    primal(k) <= 0 && return _insulated(ds, i)
    σ = _outward(topo, f, i)
    J_out = ntuple(j -> σ * c.F_mass[j, f], Val(NC))
    r = solve_boundary_temperature!(
        kernel.states[f],
        ds.T_trial[i] - χ * d / k,
        k,
        d,
        bc,
        material,
        J_out,
        t,
        ds.ε[i];
        a_eff = ds.a[i],
        radiation_model = kernel.radiation_model,
        trial = trial_temperature,
    )
    return -r.q_conducted, r.T_s
end

# Whether boundary face `f` exchanges no gas.
@inline _closed(::Nothing, f) = false
@inline _closed(closed::Vector{Bool}, f) = @inbounds closed[f]

@inline _boundary_patches!(c, patches, ::Nothing, kernel, ds, topo, material, t) =
    _patches!(c, patches, kernel, ds, topo, material, t)
@inline _boundary_patches!(c, ::Tuple{}, ::Tuple{}, kernel, ds, topo, material, t) = nothing
@inline function _boundary_patches!(
    c,
    patches::Tuple,
    exchange::Tuple,
    kernel,
    ds,
    topo,
    material,
    t,
)
    p=first(patches)
    for f0 in p.faces
        f=live_face(topo, ds.active, f0)
        f==0 && continue
        thermal=bound_condition(kernel, p.bc, ds, f, t)
        if _closed(kernel.closed, f)
            _closed_patch!(c, thermal, f, kernel, ds, topo, material, t)
        else
            _exchange_patch!(
                c,
                thermal,
                bound_condition(kernel, first(exchange), ds, f, t),
                f,
                kernel,
                ds,
                topo,
                material,
                t,
            )
        end
    end
    return _boundary_patches!(
        c,
        Base.tail(patches),
        Base.tail(exchange),
        kernel,
        ds,
        topo,
        material,
        t,
    )
end
