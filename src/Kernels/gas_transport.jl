"""
    GasTransportKernel

One conservative species-flux vector per interior face, relative to the
skeleton. Total flux is matched through the two half cells. The flux carries
the gas enthalpies at the distance-weighted face temperature
`T_f = (d_n T_o + d_o T_n)/(d_o + d_n)`, plus the conduction
`D (T_o − T_n)/(d_o + d_n)` that keeps each cell's coupling to the other,
through the face's conduction and gas transport together, nonnegative:
`D = max(0, a_o − k_f, a_n − k_f)`, with `k_f` the face conductivity of
conduction and `a_i` the heat-capacity flux leaving cell `i` through the face
times its center-to-face distance, from the enthalpy secants between `T_f` and
the cell temperatures. Where conduction alone keeps both couplings
nonnegative `D` is zero and the flux is second-order accurate (with constant
heat capacities: up to a cell Péclet number of 2 on equal half cells); where
the gas flux dominates, the face becomes upwind and first order. Conduction and gas transport together then
create no temperature extremum, wherever every changing inventory lies above
the caloric relation's mass scale (see [`face_peclet`](@ref)). Boundary
exchange is assembled by the coupled thermal/mass boundary kernel.

`k_f` is the conduction kernel's own: across an interface of finite contact
conductance the series conductivity of [`face_conductivity`](@ref) (`contact`,
the faces' contact resistances, or `nothing`). `sealed` marks the faces that
carry no gas, those of sealed interfaces and those beside a cell that holds no
gas ([`ComponentMask`](@ref)), or is `nothing`.

Each side of a face enters the interface law with its transport coefficients
and its floored conductivity along the face normal. Where `frames` is
`nothing` a cell has one set, the derived state's, at each of its faces. Where
`frames` holds the material's frames at the faces ([`FaceFrames`](@ref); on a
moving mesh [`ConvectedFrames`](@ref), the frames at the state's faces) a
coefficient `c` of cell `i` at face `f` is `n·C n = Σ_a c_a (p_a·n)²`, `c_a`
the cell's coefficient along material axis `a` (its wall coefficients,
molecular resistance, Darcy mobility and conductivity, each from the material
along that axis; the conductivity floored after the sum) and `p_a` the
in-plane part of the axis at the face; both cells of a face form theirs in
that face's frame. The flux between two cell centres is the flux along the
face normal wherever `C n` lies along the line of centres on both sides
([`gas_orthogonality`](@ref)).
"""
struct GasTransportKernel{M,NC,NG,I,L,S,C,O,A} <: Kernel
    model::M
    gas::NTuple{NC,Bool}
    indices::I
    d_floor::Vector{Float64}
    laws::L
    masses::S
    contact::C
    sealed::O
    frames::A
end
function GasTransportKernel(
    model::GasTransport,
    topo::MeshTopology,
    g::MeshGeometry,
    bc_set::BoundaryConditionSet,
    material::Material{NC},
    laws::CaloricLaws;
    contact::Union{Nothing,Vector{Float64}} = nothing,
    sealed::Union{Nothing,Vector{Bool}} = nothing,
    frames = nothing,
) where {NC}
    indices=gas_component_indices(material.components)
    d=[
        DISTANCE_FLOOR_FRACTION*center_to_face_distance(g, topo, f, topo.faces[f].cells[1])
        for f = 1:n_faces(topo)
    ]
    masses=SVector{length(indices)}(map(j->molar_mass(material.components[j]), indices))
    return GasTransportKernel{
        typeof(model),
        NC,
        length(indices),
        typeof(indices),
        typeof(laws),
        typeof(masses),
        typeof(contact),
        typeof(sealed),
        typeof(frames),
    }(
        model,
        map(is_gas, material.components),
        indices,
        d,
        laws,
        masses,
        contact,
        sealed,
        frames,
    )
end

@inline function _cell_pore(ds, i, indices::NTuple{NG}) where {NG}
    p=SVector{NG}(ntuple(k->ds.p[indices[k], i], Val(NG)))
    K=SVector{NG}(ntuple(k->ds.K[indices[k], i], Val(NG)))
    return p, (K = K, t = ds.molecular_resistance[i], mob = ds.mob[i])
end

# The guarded partial pressures of cell `i` and its transport coefficients as
# face `f` reads them, and its floored conductivity there: the cell's own
# where the kernel holds no frames. `c` is the contributions buffer, or
# `nothing` outside a residual evaluation.
@inline _face_pore(::Nothing, c, kernel, ds, f, i) = _cell_pore(ds, i, kernel.indices)
@inline _face_conductivity(::Nothing, c, kernel, ds, f, i) = ds.k[i]

# The coefficients along the material axes into the buffer: none without frames.
@inline _axis_transport!(c, ::Nothing, kernel, ds, topo) = nothing

# The partial pressures an interior face reads. The lumped law is linear in
# them, so it takes the signed inventories: exact at every nonnegative mass,
# with slope at vacuum, where the guarded pressures have none and Newton's
# method fails; a negative inventory draws gas back across the face. The
# dusty-gas interface solve is posed on nonnegative pressures, so it keeps the
# guarded ones, as do the boundary solves.
@inline function _face_pressures(
    ::LumpedTransfer,
    kernel::GasTransportKernel{M,NC,NG},
    ds,
    i,
    guarded,
) where {M,NC,NG}
    return SVector{NG}(
        ntuple(
            k->ds.ξ[kernel.indices[k], i]/ds.φ[i]*R_GAS*ds.T_trial[i]/kernel.masses[k],
            Val(NG),
        ),
    )
end
@inline _face_pressures(::GasTransport, kernel, ds, i, guarded) = guarded

# The flux through a face. The lumped law gives every gas species one wall
# coefficient and no molecular resistance, so its flux is always the analytic one.
@inline _gas_face_flux(::LumpedTransfer, pl, pr, Tl, Tr, dl, dr, cl, cr) =
    lumped_interface_flux(pl, pr, Tl, Tr, dl, dr, cl, cr)
@inline _gas_face_flux(::GasTransport, pl, pr, Tl, Tr, dl, dr, cl, cr) =
    interface_flux(pl, pr, Tl, Tr, dl, dr, cl, cr)

# The kernel's species mass fluxes through the interior face `f` between the
# live cells `o` and `nb` [kg/(m² s)], with the two floored center-to-face
# distances.
@inline function _face_mass_flux(kernel::GasTransportKernel, c, ds, topo, f, o, nb)
    d_o=smooth_floor(center_to_face_distance(ds.geometry, topo, f, o), kernel.d_floor[f])
    d_n=smooth_floor(center_to_face_distance(ds.geometry, topo, f, nb), kernel.d_floor[f])
    guarded_l, cl=_face_pore(kernel.frames, c, kernel, ds, f, o)
    guarded_r, cr=_face_pore(kernel.frames, c, kernel, ds, f, nb)
    pl=_face_pressures(kernel.model, kernel, ds, o, guarded_l)
    pr=_face_pressures(kernel.model, kernel, ds, nb, guarded_r)
    flux=_gas_face_flux(
        kernel.model,
        pl,
        pr,
        ds.T_trial[o],
        ds.T_trial[nb],
        d_o,
        d_n,
        cl,
        cr,
    )
    return flux.n .* kernel.masses, d_o, d_n
end

# Below this fraction of the larger cell temperature the enthalpy secant takes
# its limit, the heat capacity at the mean temperature. An enthalpy carries a
# rounding error of about ε c T, so above it the difference quotient keeps
# about four digits. Below it the limit misses the secant by at most c′ ΔT,
# with c′ the heat-capacity slope, and the face coupling by about
# |F| c′ ΔT²: under the flux's own rounding ε |F| c T for slopes up to about
# 1e5 J/(kg K²), four orders above any physical law.
const SECANT_RESOLUTION = 1e-11

# The conductivity `D` the face adds to its flux, and the face conductivity
# `k_f` of conduction. Per unit area the face moves heat into the owner's
# temperature row at (k_f + D − a_o)(T_n − T_o)/(d_o + d_n) and into the
# neighbour's at (k_f + D − a_n)(T_o − T_n)/(d_o + d_n), where
# a_i = (d_o + d_n) Σⱼ Fⱼ (hⱼ(T_f) − hⱼ(T_i))/(T_n − T_o) is the heat-capacity
# flux leaving cell i times its center-to-face distance; `D` is the least
# conductivity that keeps both coefficients nonnegative. `h` holds the gas
# enthalpies at the face temperature `T_f`, `z` the zero of the flux's type.
@inline function _added_conductivity(
    kernel::GasTransportKernel{M,NC,NG},
    c,
    ds,
    F,
    h,
    T_f,
    f,
    o,
    nb,
    d_o,
    d_n,
    z,
) where {M,NC,NG}
    T_o, T_n=ds.T[o], ds.T[nb]
    Δ=T_n-T_o
    d=d_o+d_n
    k_f=face_conductivity(
        kernel.contact,
        f,
        _face_conductivity(kernel.frames, c, kernel, ds, f, o),
        _face_conductivity(kernel.frames, c, kernel, ds, f, nb),
        d_o,
        d_n,
    )
    a_o, a_n=z, z
    if abs(primal(Δ))>SECANT_RESOLUTION*max(abs(primal(T_o)), abs(primal(T_n)))
        for k = 1:NG
            j=kernel.indices[k]
            a_o+=F[k]*(h[j]-ds.h[j, o])
            a_n+=F[k]*(h[j]-ds.h[j, nb])
        end
        a_o*=d/Δ
        a_n*=d/Δ
    else
        c_o=map(c->c+z, component_enthalpy_slopes(kernel.laws, (T_o+T_f)/2))
        c_n=map(c->c+z, component_enthalpy_slopes(kernel.laws, (T_n+T_f)/2))
        for k = 1:NG
            j=kernel.indices[k]
            a_o+=F[k]*c_o[j]
            a_n-=F[k]*c_n[j]
        end
        a_o*=d_o
        a_n*=d_n
    end
    excess=(primal(a_o)>=primal(a_n) ? a_o : a_n)-k_f
    return (primal(excess)>0 ? excess : zero(excess)), k_f
end

# Whether face `f` is sealed against gas.
@inline _sealed(::Nothing, f) = false
@inline _sealed(sealed::Vector{Bool}, f) = @inbounds sealed[f]

function contribute!(
    c::Contributions{NC},
    kernel::GasTransportKernel{M,NC,NG},
    ds::DerivedState{NC},
    topo::MeshTopology,
    material,
    t,
) where {M,NC,NG}
    _axis_transport!(c, kernel.frames, kernel, ds, topo)
    @inbounds for f = 1:n_faces(topo)
        o, nb=topo.faces[f].cells
        (nb==0 || !(ds.active[o] && ds.active[nb])) && continue
        _sealed(kernel.sealed, f) && continue
        F, d_o, d_n=_face_mass_flux(kernel, c, ds, topo, f, o, nb)
        Ts=(d_n*ds.T[o]+d_o*ds.T[nb])/(d_o+d_n)
        h=component_enthalpies(kernel.laws, Ts, kernel.gas)
        q=zero(eltype(c.F_energy))
        for k = 1:NG
            j=kernel.indices[k]
            c.F_mass[j, f]+=F[k]
            q+=F[k]*h[j]
        end
        D, _=_added_conductivity(kernel, c, ds, F, h, Ts, f, o, nb, d_o, d_n, zero(q))
        primal(D)>0 && (q+=D*(ds.T[o]-ds.T[nb])/(d_o+d_n))
        c.F_energy[f]+=q
    end
    return c
end

"""
    face_peclet(kernel::GasTransportKernel, ds, topo, f) -> (; peclet, diffusion)

The cell Péclet number of the interior face `f` and the conductivity the face
adds to its gas flux, relative to the face conductivity. With the species mass
fluxes `Fⱼ`, the enthalpy slopes `cⱼ` at the face temperature, the
center-to-face distances `d_o`, `d_n` and the harmonic face conductivity `k_f`
of conduction,

    peclet    = (d_o + d_n) |Σⱼ Fⱼ cⱼ| / k_f
    diffusion = D / k_f

with `D` the conductivity of [`GasTransportKernel`](@ref). `diffusion` is zero
where conduction alone keeps the face's couplings nonnegative and the face is
second-order accurate; with constant heat capacities on equal half cells it is
`max(0, peclet/2 − 1)`. A positive value marks a face that is upwind and first
order. NaN on a boundary face or beside a dead cell; zero on a face closed to
gas (a sealed interface, or beside a cell that holds no gas), which carries
none.
"""
function face_peclet(
    kernel::GasTransportKernel{M,NC,NG},
    ds,
    topo::MeshTopology,
    f,
) where {M,NC,NG}
    o, nb=topo.faces[f].cells
    (nb==0 || !(ds.active[o] && ds.active[nb])) && return (peclet = NaN, diffusion = NaN)
    _sealed(kernel.sealed, f) &&
        return (peclet = zero(eltype(ds.T)), diffusion = zero(eltype(ds.T)))
    F, d_o, d_n=_face_mass_flux(kernel, nothing, ds, topo, f, o, nb)
    T_f=(d_n*ds.T[o]+d_o*ds.T[nb])/(d_o+d_n)
    h=component_enthalpies(kernel.laws, T_f, kernel.gas)
    D, k_f =
        _added_conductivity(kernel, nothing, ds, F, h, T_f, f, o, nb, d_o, d_n, zero(T_f))
    s=component_enthalpy_slopes(kernel.laws, T_f)
    C=zero(T_f)
    for k = 1:NG
        C+=F[k]*s[kernel.indices[k]]
    end
    return (peclet = (d_o+d_n)*abs(C)/k_f, diffusion = D/k_f)
end

# The angle [rad] between the vector `v` and the direction `d`.
@inline function _angle(v, d)
    e = d / sqrt(dot(d, d))
    along = dot(v, e)
    off = v - along * e
    return atan(sqrt(dot(off, off)), along)
end

# The direction of `C n` at face `f` for side `i` and each tensor `C` the
# transport law reads, `n` the face normal: without frames every tensor is a
# multiple of the identity and `C n` lies along the normal (under frames:
# `gas_orientation.jl`).
@inline _conormals(::Nothing, kernel, ds, f, i, n) = (n,)

"""
	gas_orthogonality(kernel::GasTransportKernel, ds, topology; exchanging = nothing)
	    -> (; largest, mean, face, faces)

The K-orthogonality defect of the faces that carry gas at the derived state
`ds`: per face the angle [rad] between `C n` and the line the two-point flux
is taken along, the largest over the face's sides and over the tensors `C`
the transport law reads. Those are the Darcy mobility's and the first gas's
wall coefficient's: under the lumped law every gas has the same transfer
coefficient, and under the dusty-gas law every gas's wall coefficient is one
geometry factor times a constant and the molecular resistance is isotropic
(the tortuosity is a scalar), so the two hold every direction the law has.
Under the material's frames ([`FaceFrames`](@ref), or [`ConvectedFrames`](@ref)
on a moving mesh) each tensor is
`Σ_a c_a p_a p_aᵀ` in the frame of the face, `c_a` the cell's coefficient
along material axis `a` at the state ([`axis_coefficients`](@ref)), and a side
whose tensor carries nothing along the normal (`|C n|` at most
`ALIGNED_TOLERANCE`, 1e-10, of its largest coefficient along the axes) has no
defect for it. Without frames every tensor is a multiple of the identity and
the defect is the angle between the face normal and that line, a property of
the mesh. The line joins the two cell centres of an interior face between live cells that is
not sealed, and the cell centre and the face centre of each boundary face
flagged in `exchanging` ([`exchanging_faces`](@ref)). `largest` is the largest
angle, `face` the face it sits on, `mean` the mean over the `faces` faces
counted (zero without any).
"""
function gas_orthogonality(
    kernel::GasTransportKernel,
    ds,
    topo::MeshTopology;
    exchanging::Union{Nothing,AbstractVector{Bool}} = nothing,
)
    g = ds.geometry
    largest, total, worst, count = 0.0, 0.0, 0, 0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        n = map(primal, g.face_normal[f])
        sides = if nb == 0
            (exchanging !== nothing && exchanging[f] && ds.active[o]) || continue
            ((o, map(primal, g.face_center[f] - g.cell_center[o])),)
        else
            (ds.active[o] && ds.active[nb]) || continue
            _sealed(kernel.sealed, f) && continue
            d = map(primal, g.cell_center[nb] - g.cell_center[o])
            ((o, d), (nb, d))
        end
        φ = 0.0
        for (i, d) in sides, v in _conormals(kernel.frames, kernel, ds, f, i, n)
            u = map(primal, v)
            dot(u, u) > 0 || continue
            φ = max(φ, _angle(u, d))
        end
        count += 1
        total += φ
        φ > largest && ((largest, worst) = (φ, f))
    end
    return (; largest, mean = count == 0 ? 0.0 : total / count, face = worst, faces = count)
end

# Per tensor `C` the transport law reads at face `f` for side `i`, `n` the face
# normal: `C n` and the conductance of `C` along the grain.
# Without frames every tensor is a multiple of the identity (under frames:
# `gas_orientation.jl`).
@inline _conductances(::Nothing, kernel, ds, f, i, n) = ((n, 1.0),)

# The part of the conductance `C n` along the normal `n` that the two-point
# flux along the line `d` leaves out, over the conductance `c` of `C` along the
# grain: `C n = a d̂ + s` with `a = (n·C n)/(n·d̂)`, `s` normal to `n`. A grain
# that carries nothing has no conductance to weigh `s` by: the share is then
# infinite wherever `s` is above the round-off of `C n`.
@inline function _dropped_share(v, c, n, d)
    s = v - (dot(n, v) / dot(n, d)) * d
    l = sqrt(dot(s, s))
    c > 0 && return l / c
    return l > ALIGNED_TOLERANCE * sqrt(dot(v, v)) ? Inf : 0.0
end

"""
	dropped_conductance(kernel::GasTransportKernel, ds, topology; exchanging = nothing)
	    -> (; largest, tilt, face, faces)

What the two-point flux leaves out of the gas conductances at the faces that
carry gas at the derived state `ds`. At a face of unit normal `n` whose flux
is taken along the line `ĉ`, a tensor `C` the transport law reads carries
`C n = a ĉ + s` along the normal, `s` normal to `n`: the two-point flux is
`a`'s, and leaves out `s`, the part a pressure gradient along the face drives.
Per face the share is `|s|` over the conductance of `C` along the grain, the
first of the material's axes that has a part in the mesh's directions, the
largest over the face's sides and over the tensors of
[`gas_orthogonality`](@ref), which reads the same faces and lines; it is
infinite where the grain carries nothing and `s` is above round-off. Without
frames every tensor is a multiple of the identity and the share is the
tangent of the angle between the face normal and the line, a property of the
mesh. Under the material's frames, a fixed mesh's [`FaceFrames`](@ref) or a
moving mesh's [`ConvectedFrames`](@ref), with the coefficients `c₁` along the
grain and `c₂` across it, it is `(c₁ − c₂) sin ψ cos ψ/c₁` on a rectangular
mesh whose lines the grain leaves by `ψ`, and `c₂ tan θ/c₁` on the faces of
rows tilted by `θ` whose grain lies along the rows or along the columns, as
frames convected with the mesh keep it. `largest` is the largest share, `face`
the face it sits on, `tilt` the angle [rad] between that face's normal and its
line, and `faces` the number of faces counted.
"""
function dropped_conductance(
    kernel::GasTransportKernel,
    ds,
    topo::MeshTopology;
    exchanging::Union{Nothing,AbstractVector{Bool}} = nothing,
)
    g = ds.geometry
    largest, tilt, worst, count = 0.0, 0.0, 0, 0
    for f = 1:n_faces(topo)
        o, nb = topo.faces[f].cells
        n = map(primal, g.face_normal[f])
        sides = if nb == 0
            (exchanging !== nothing && exchanging[f] && ds.active[o]) || continue
            ((o, map(primal, g.face_center[f] - g.cell_center[o])),)
        else
            (ds.active[o] && ds.active[nb]) || continue
            _sealed(kernel.sealed, f) && continue
            d = map(primal, g.cell_center[nb] - g.cell_center[o])
            ((o, d), (nb, d))
        end
        η = 0.0
        for (i, d) in sides, (v, c) in _conductances(kernel.frames, kernel, ds, f, i, n)
            η = max(η, _dropped_share(map(primal, v), primal(c), n, d))
        end
        count += 1
        η > largest && ((largest, worst, tilt) = (η, f, _angle(n, last(first(sides)))))
    end
    return (; largest, tilt, face = worst, faces = count)
end
