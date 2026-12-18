# =============================================================================
# Exact solutions: steady Darcy flow of one gas under a uniform source
# =============================================================================
#
# One ideal gas of molar mass M and constant viscosity μ is produced uniformly,
# at S [kg/(m³·s)], in the pores of a solid at the uniform temperature T whose
# permeability along its axis a is κ_a. Darcy's law carries the mass flux
# −(κ_a/μ) (p M/(R T)) ∂p/∂x_a = −K_a ∂u/∂x_a, with
#
#     u = p²,   K_a = κ_a M/(2 μ R T),
#
# so the steady mass balance −∇·(K ∇u) = S is linear in u. Three bodies:
#
# - the rectangle [0, W] × [0, H], its bottom z = 0 sealed, its top and both
#   sides at u₀ (`DarcyRectangle`);
# - the cylinder of radius R, 0 ≤ z ≤ H, its side at u₀: both ends sealed
#   (`darcy_radial_u`), or its bottom sealed and its top at u₀
#   (`DarcyCylinder`);
# - the rectangle under a full tensor K, a quadratic u held on its four sides
#   (`DarcyQuadratic`).
#
# The two series are written as the solution of the line across the body
# (sides at u₀, no flow along z) less a remainder that restores u₀ on the top:
# mode n of the remainder is cosh(γ_n z)/cosh(γ_n H) times a mode across, and
# falls as exp(−γ_n (H − z)), so the number of terms a point needs follows from
# its distance to the top. Each side's outflow has its leading term in closed
# form, and the modes' deficits from it fall as exp(−2 γ_n H).

using SpecialFunctions: besselj0, besselj1, zeta

# cosh(γ z)/cosh(γ H), without overflow.
_cosh_ratio(γ, z, H) = exp(γ * (z - H)) * (1 + exp(-2γ * z)) / (1 + exp(-2γ * H))

# The terms of the remainder at height z: up to the first whose bound
# 2 A exp(−γ (H − z)) is below 1e-17 of `scale`; `mode(k)` gives (A, γ).
function _remainder_terms(mode, z, H, scale)
    k = 1
    while true
        A, γ = mode(k)
        2 * abs(A) * exp(-γ * (H - z)) < 1e-17 * scale && return k
        k += 1
    end
end

"""
    DarcyRectangle(; S, K_x, K_z, W, H, u_0)

Steady Darcy flow on `[0, W] × [0, H]` [m] under the uniform source `S`
[kg/(m³·s)], with the coefficients `K_x`, `K_z` of `u = p²` [kg/(m·s·Pa²)]:
`−K_x u_xx − K_z u_zz = S`, `u = u_0` [Pa²] on the top `z = H` and on both
sides, `u_z = 0` on the bottom. With `α_n = nπ/W` and `γ_n = α_n √(K_x/K_z)`,

    u = u₀ + S x (W − x)/(2 K_x) − Σ_{n odd} A_n sin(α_n x) cosh(γ_n z)/cosh(γ_n H),
    A_n = 4 S/(n π K_x α_n²),

the remainder's modes expanding the line's parabola.
"""
Base.@kwdef struct DarcyRectangle
    S::Float64
    K_x::Float64
    K_z::Float64
    W::Float64
    H::Float64
    u_0::Float64
end

# Mode k of the remainder, n = 2k − 1.
function _rectangle_mode(s::DarcyRectangle, k)
    n = 2k - 1
    α = n * π / s.W
    return (; A = 4 * s.S / (n * π * s.K_x * α^2), γ = α * sqrt(s.K_x / s.K_z), α)
end

"""
    darcy_rectangle_terms(s::DarcyRectangle, z)

The number of terms of the remainder at height `z`: the first whose bound is
below 1e-17 of `S W²/K_x` ends it. It grows as `1/(H − z)` toward the top,
where the terms fall as `n⁻³` alone.
"""
darcy_rectangle_terms(s::DarcyRectangle, z) =
    _remainder_terms(k -> _rectangle_mode(s, k), z, s.H, s.S * s.W^2 / s.K_x)

"""
    darcy_rectangle_u(s::DarcyRectangle, x, z; terms = darcy_rectangle_terms(s, z))

`u = p²` [Pa²] at `(x, z)`, the remainder summed over `terms` terms.
"""
function darcy_rectangle_u(s::DarcyRectangle, x, z; terms = darcy_rectangle_terms(s, z))
    remainder = 0.0
    for k = 1:terms
        (; A, γ, α) = _rectangle_mode(s, k)
        remainder += A * sin(α * x) * _cosh_ratio(γ, z, s.H)
    end
    return s.u_0 + s.S * x * (s.W - x) / (2 * s.K_x) - remainder
end

"""
    darcy_rectangle_outflow(s::DarcyRectangle) -> (; top, left, right, total)

The mass leaving through the top and through each side, per metre of depth
[kg/(s·m)], and their sum by the source, `total = S W H`:

    side = S W H/2 − Σ_{n odd} K_x A_n (α_n/γ_n) tanh(γ_n H),
    top = Σ_{n odd} K_z A_n γ_n (2/α_n) tanh(γ_n H).

Both series fall as `n⁻³`; with `tanh` at 1 they are multiples of
`Σ_{n odd} n⁻³ = 7ζ(3)/8`, and the modes' deficits `1 − tanh(γ_n H)` are
summed until they vanish.
"""
function darcy_rectangle_outflow(s::DarcyRectangle)
    odd_cubes = 7 * zeta(3) / 8
    root = sqrt(s.K_z / s.K_x)
    total = s.S * s.W * s.H
    through_top = 8 * s.S * s.W^2 * root / π^3 * odd_cubes
    off_side = 4 * s.S * s.W^2 * root / π^3 * odd_cubes
    k = 1
    while true
        (; A, γ, α) = _rectangle_mode(s, k)
        deficit = 2 / (1 + exp(2γ * s.H))   # 1 − tanh(γH)
        through_top -= s.K_z * A * γ * 2 / α * deficit
        off_side -= s.K_x * A * α / γ * deficit
        deficit < 1e-18 && break
        k += 1
    end
    side = total / 2 - off_side
    return (; top = through_top, left = side, right = side, total)
end

"""
    darcy_radial_u(r; S, K_r, R, u_0)

`u = p²` [Pa²] at radius `r` in a cylinder of radius `R` [m] with sealed ends
and its side at `u_0`, under the uniform source `S` [kg/(m³·s)]:
`u = u₀ + S (R² − r²)/(4 K_r)`. The flow is radial, so the coefficient along
the axis does not enter, and the side carries all of `S π R² H`.
"""
darcy_radial_u(r; S, K_r, R, u_0) = u_0 + S * (R^2 - r^2) / (4 * K_r)

"""
    DarcyCylinder(; S, K_r, K_z, R, H, u_0, n_zeros = 3000)

Steady Darcy flow in the cylinder `r ≤ R`, `0 ≤ z ≤ H` [m] under the uniform
source `S` [kg/(m³·s)], with the coefficients `K_r`, `K_z` of `u = p²`
[kg/(m·s·Pa²)]: `−K_r (u_rr + u_r/r) − K_z u_zz = S`, `u = u_0` [Pa²] on the
side and on the top, `u_z = 0` on the bottom. With `β_m` the zeros of `J₀`
([`bessel_j0_zeros`](@ref)) and `γ_m = (β_m/R) √(K_r/K_z)`,

    u = u₀ + S (R² − r²)/(4 K_r) − Σ_m A_m J₀(β_m r/R) cosh(γ_m z)/cosh(γ_m H),
    A_m = 2 S R²/(K_r β_m³ J₁(β_m)).

`n_zeros` zeros are held; a point so near the top that it needs more throws.
"""
struct DarcyCylinder
    S::Float64
    K_r::Float64
    K_z::Float64
    R::Float64
    H::Float64
    u_0::Float64
    β::Vector{Float64}
    J1::Vector{Float64}     # J₁(β_m)
end

function DarcyCylinder(; S, K_r, K_z, R, H, u_0, n_zeros = 3000)
    β = bessel_j0_zeros(n_zeros)
    return DarcyCylinder(S, K_r, K_z, R, H, u_0, β, besselj1.(β))
end

function _cylinder_mode(s::DarcyCylinder, m)
    m <= length(s.β) ||
        throw(ArgumentError("the series needs more than the $(length(s.β)) zeros it holds"))
    β, J1 = s.β[m], s.J1[m]
    A = 2 * s.S * s.R^2 / (s.K_r * β^3 * J1)
    return (; A, γ = β / s.R * sqrt(s.K_r / s.K_z), β, J1)
end

"""
    darcy_cylinder_terms(s::DarcyCylinder, z)

The number of terms of the remainder at height `z`, as
[`darcy_rectangle_terms`](@ref), on the scale `S R²/K_r`.
"""
darcy_cylinder_terms(s::DarcyCylinder, z) =
    _remainder_terms(m -> _cylinder_mode(s, m), z, s.H, s.S * s.R^2 / s.K_r)

"""
    darcy_cylinder_u(s::DarcyCylinder, r, z; terms = darcy_cylinder_terms(s, z))

`u = p²` [Pa²] at `(r, z)`, the remainder summed over `terms` terms.
"""
function darcy_cylinder_u(s::DarcyCylinder, r, z; terms = darcy_cylinder_terms(s, z))
    remainder = 0.0
    for m = 1:terms
        (; A, γ, β) = _cylinder_mode(s, m)
        remainder += A * besselj0(β * r / s.R) * _cosh_ratio(γ, z, s.H)
    end
    (; S, K_r, R, u_0) = s
    return darcy_radial_u(r; S, K_r, R, u_0) - remainder
end

"""
    darcy_cylinder_outflow(s::DarcyCylinder) -> (; top, side, total)

The mass leaving through the top and through the side over the full turn
[kg/s], and their sum by the source, `total = S π R² H`:

    side = S π R² H − 2π Σ_m K_r A_m β_m J₁(β_m) tanh(γ_m H)/γ_m,
    top = 2π R² Σ_m K_z A_m γ_m (J₁(β_m)/β_m) tanh(γ_m H).

Both series fall as `β_m⁻³`. Beyond the zeros held, `tanh` is 1 and
`β_m = (m − 1/4)π` to a relative `1/(8β_m²)` (McMahon), so the rest of each is
`4π S R³ √(K_z/K_r) ζ(3, N + 3/4)/π³`, `ζ(s, q)` the Hurwitz zeta function.
"""
function darcy_cylinder_outflow(s::DarcyCylinder)
    N = length(s.β)
    total = s.S * π * s.R^2 * s.H
    beyond = 4π * s.S * s.R^3 * sqrt(s.K_z / s.K_r) * zeta(3, N + 0.75) / π^3
    through_top = off_side = beyond
    for m = N:-1:1
        (; A, γ, β, J1) = _cylinder_mode(s, m)
        open = tanh(γ * s.H)
        through_top += 2π * s.R^2 * s.K_z * A * γ * J1 / β * open
        off_side += 2π * s.K_r * A * β * J1 * open / γ
    end
    return (; top = through_top, side = total - off_side, total)
end

"""
    DarcyQuadratic(; c_0, a, b, c, K_xx, K_zz, K_xz, W, H)

The field `u = c_0 − a X² − b Z² − c X Z` [Pa²], `X` and `Z` measured from the
centre of `[0, W] × [0, H]` [m], under the full tensor of `u`'s coefficients
`K_xx`, `K_zz`, `K_xz` [kg/(m·s·Pa²)]. It satisfies `−∇·(K ∇u) = S` for the
uniform source [`darcy_quadratic_source`](@ref), with `u` held on the four
sides at its own values.
"""
Base.@kwdef struct DarcyQuadratic
    c_0::Float64
    a::Float64
    b::Float64
    c::Float64
    K_xx::Float64
    K_zz::Float64
    K_xz::Float64
    W::Float64
    H::Float64
end

"`u = p²` [Pa²] of the quadratic field at `(x, z)`, from the lower left corner."
function darcy_quadratic_u(q::DarcyQuadratic, x, z)
    X, Z = x - q.W / 2, z - q.H / 2
    return q.c_0 - q.a * X^2 - q.b * Z^2 - q.c * X * Z
end

"The uniform source `S = 2 (K_xx a + K_zz b + K_xz c)` [kg/(m³·s)] of the field."
darcy_quadratic_source(q::DarcyQuadratic) = 2 * (q.K_xx * q.a + q.K_zz * q.b + q.K_xz * q.c)

"""
    darcy_quadratic_outflow(q::DarcyQuadratic) -> (; bottom, top, left, right, total)

The mass leaving through each side, `∮ −(K ∇u)·n` per metre of depth
[kg/(s·m)], and `total = S W H`. The linear parts of the flux along a side
integrate to zero about its midpoint, which leaves
`W H (K_xx a + K_xz c/2)` through the left and the right and
`W H (K_zz b + K_xz c/2)` through the bottom and the top.
"""
function darcy_quadratic_outflow(q::DarcyQuadratic)
    side = q.W * q.H * (q.K_xx * q.a + q.K_xz * q.c / 2)
    ends = q.W * q.H * (q.K_zz * q.b + q.K_xz * q.c / 2)
    return (;
        bottom = ends,
        top = ends,
        left = side,
        right = side,
        total = darcy_quadratic_source(q) * q.W * q.H,
    )
end
