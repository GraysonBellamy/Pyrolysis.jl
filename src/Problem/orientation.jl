"""
The orientation of a material: the frame of its three material axes at each
reference position, its two constructors and its evaluation with the check of
its form.
"""

# ============================================================================
# The frame's tolerance
# ============================================================================

"""
	FRAME_TOLERANCE

How far a frame of material axes may be from orthonormal: every entry of
`QᵀQ − I` is at most this. A frame within it is used as given.
"""
const FRAME_TOLERANCE = 1e-8

# ============================================================================
# The two constructors
# ============================================================================

"""
	GrainAlong

The uniform orientation [`grain_along`](@ref) returns: called at a reference
position, the frame whose columns are the coordinate directions `grain`,
`radial` and the remaining one.
"""
struct GrainAlong
    grain::Int
    radial::Int
end

_unit(k::Integer) = SVector{3,Float64}(k == 1, k == 2, k == 3)

(o::GrainAlong)(x) = hcat(_unit(o.grain), _unit(o.radial), _unit(6 - o.grain - o.radial))

Base.show(io::IO, o::GrainAlong) =
    print(io, "grain_along($(o.grain); radial = $(o.radial))")

"""
	grain_along(d; radial) -> GrainAlong

A uniform orientation: the first material axis along coordinate direction `d`,
the second along `radial`, the third along the remaining one. The directions
are numbered 1 to 3: the mesh's own first, and on a mesh of two dimensions the
one it does not resolve as the third (the depth of a planar section, the
azimuth of a meridian section, the axis of a polar cross-section).

# Example
```julia
# Wood with its grain along the first direction of a planar section, its
# radial axis along the second and its tangential axis across the section.
problem = PyrolysisProblem(; mesh, material, bc_set, tspan,
                           orientation = grain_along(1; radial = 2))
```
"""
function grain_along(d::Integer; radial::Integer)
    (d in 1:3 && radial in 1:3 && d != radial) || throw(
        ArgumentError(
            "grain_along($d; radial = $radial): the grain and the radial axis lie " *
            "along two different directions among 1, 2 and 3",
        ),
    )
    return GrainAlong(Int(d), Int(radial))
end

"""
	RingsAbout

The orientation of growth rings about a pith that [`rings_about`](@ref)
returns: called at a reference position, the frame whose columns are the
grain, the direction away from the pith's line and the tangent to the rings.
"""
struct RingsAbout{P}
    pith::SVector{P,Float64}
    grain::Int
end

Base.show(io::IO, o::RingsAbout) =
    print(io, "rings_about($(Tuple(o.pith)); grain = $(o.grain))")

"""
	rings_about(pith; grain = 3) -> RingsAbout

Growth rings about a pith: the first material axis along coordinate direction
`grain`, the second pointing away from the line through `pith` along the
grain, the third tangent to the rings, completing the frame. `pith` is a point
of that line in the mesh's coordinates (two or three of them; on a mesh of two
dimensions a third is the coordinate along the direction the mesh does not
resolve). Directions are numbered as in [`grain_along`](@ref).

On the pith's line itself the frame is defined where the grain lies in the
plane of a mesh of two dimensions: the radial axis is then the section's other
direction, which it is on both sides of the line up to its sign, so
`rings_about((0, 0); grain = 2)` serves a meridian section from its axis.
Where the pith's line meets the mesh's plane in a point, or runs through a
mesh of three dimensions, a face centred on it is refused.

# Example
```julia
# The cross-section of a log about its pith at the origin, the grain along
# the log's axis (the direction the section does not resolve).
problem = PyrolysisProblem(; mesh = annulus_mesh(radii, 32), material, bc_set,
                           tspan, orientation = rings_about((0.0, 0.0)))
```
"""
function rings_about(pith; grain::Integer = 3)
    grain in 1:3 || throw(
        ArgumentError("rings_about: the grain lies along direction 1, 2 or 3, not $grain"),
    )
    P = length(pith)
    P in (2, 3) || throw(
        ArgumentError(
            "rings_about: the pith $(Tuple(pith)) has $P coordinates; it is a point of " *
            "a mesh of two or three dimensions",
        ),
    )
    all(p -> p isa Real && isfinite(p), pith) ||
        throw(ArgumentError("rings_about: the pith $(Tuple(pith)) is not a finite point"))
    return RingsAbout(SVector{P,Float64}(Tuple(pith)), Int(grain))
end

function (o::RingsAbout{P})(x) where {P}
    D = length(x)
    all(isfinite, x) || throw(
        ArgumentError(
            "the ring orientation is evaluated at $x, which is not a finite position",
        ),
    )
    D <= P || throw(
        ArgumentError(
            "the pith $(Tuple(o.pith)) has $P coordinates, the position $x has $D",
        ),
    )
    g = _unit(o.grain)
    p = SVector{3,Float64}(ntuple(k -> k <= P ? o.pith[k] : 0.0, 3))
    r = SVector{3,Float64}(ntuple(k -> k <= D ? Float64(x[k]) : 0.0, 3)) - p
    r -= dot(r, g) * g
    len = norm(r)
    isfinite(len) || throw(
        ArgumentError(
            "the distance from the pith's line at $x is not a finite number: the ring " *
            "orientation is undefined there",
        ),
    )
    if len > 0
        r /= len
    elseif D == 2 && o.grain != 3
        # On the pith's line, in a section that holds the grain: the radial axis
        # is the section's other direction on either side, up to its sign.
        r = _unit(3 - o.grain)
    else
        throw(
            ArgumentError(
                "the ring orientation is undefined on the pith's line, at $x: no " *
                "direction points away from it",
            ),
        )
    end
    return hcat(g, r, cross(g, r))
end

# ============================================================================
# The frame at a position
# ============================================================================

"""
	material_frame(orientation, x) -> SMatrix{3,3,Float64}

The material axes of `orientation` at the reference position `x`, as the
columns of a 3 × 3 matrix in the mesh's directions followed by the one it does
not resolve: `orientation` itself where it is a matrix (a uniform frame),
otherwise `orientation(x)`. Refused, naming `x`, where `x` is not finite or the
frame is not a 3 × 3 matrix of finite real numbers whose columns are
orthonormal to within [`FRAME_TOLERANCE`](@ref) in every entry of `QᵀQ − I`.
The frame is used as given, not orthonormalised.
"""
function material_frame(orientation, x::AbstractVector{<:Real})
    all(isfinite, x) || throw(
        ArgumentError("the orientation is evaluated at $x, which is not a finite position"),
    )
    return _checked_frame(_frame_at(orientation, x), x)
end

_frame_at(Q::AbstractArray, x) = Q
_frame_at(orientation, x) = orientation(x)

function _checked_frame(Q, x)
    (Q isa AbstractMatrix && size(Q) == (3, 3)) ||
        throw(ArgumentError("the orientation at $x is not a 3 × 3 matrix of material axes"))
    all(q -> q isa Real && isfinite(q), Q) || throw(
        ArgumentError(
            "the orientation at $x holds a value that is not a finite real number",
        ),
    )
    F = SMatrix{3,3,Float64,9}(Q)
    defect = maximum(abs, F' * F - I)
    defect <= FRAME_TOLERANCE || throw(
        ArgumentError(
            "the material axes at $x are not orthonormal: an entry of QᵀQ − I reaches " *
            "$defect, above $FRAME_TOLERANCE",
        ),
    )
    return F
end
