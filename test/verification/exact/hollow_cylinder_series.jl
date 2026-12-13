# =============================================================================
# Exact solutions: the steady hollow cylinder of different radial and axial
# conductivities
# =============================================================================
#
# The body a ≤ r ≤ b, 0 ≤ z ≤ H of a solid whose conductivity is k_r along r
# and k_z along z conducts steadily,
#
#     k_r (T_rr + T_r/r) + k_z T_zz = 0,
#
# under four conditions: the inner wall r = a held at
# T∞ + ΔT (c₁ cos λ₁z + c₂ cos λ₂z); the outer wall r = b convective to T∞,
# −k_r ∂T/∂r = h_r (T − T∞); the end z = 0 a symmetry plane, ∂T/∂z = 0; the
# end z = H convective to T∞, −k_z ∂T/∂z = h_z (T − T∞). With ζ_j the roots of
# ζ tan ζ = h_z H/k_z (exact/slab_series.jl), λ_j = ζ_j/H and
# μ_j = λ_j √(k_z/k_r), the solution is the sum of two terms
#
#     T = T∞ + ΔT Σ_j c_j R_j(r) cos(λ_j z),
#     R_j = α_j I₀(μ_j r) + β_j K₀(μ_j r),   R_j(a) = 1,   −k_r R_j′(b) = h_r R_j(b),
#
# each term separating the equation (R″ + R′/r = μ² R) and meeting the
# symmetry and the convective end through its eigenvalue. The inner wall's
# profile is a finite sum of the axial modes, so the solution is analytic and
# every corner is compatible. The coefficients solve the two conditions on
# R_j: with
#
#     A = k_r μ I₁(μb) + h_r I₀(μb),   B = h_r K₀(μb) − k_r μ K₁(μb),
#     Δ = A K₀(μa) − B I₀(μa),
#
# α = −B/Δ and β = A/Δ, Δ > 0 because I₀ rises and K₀ falls. The Bessel
# functions are SpecialFunctions' (I₀′ = I₁, K₀′ = −K₁).

using SpecialFunctions: besseli, besselk

"""
    HollowCylinderSeries

The parameters of the steady hollow cylinder and the two terms of its
solution: geometry `a`, `b`, `H` [m], conductivities `k_r`, `k_z` [W/(m·K)],
film coefficients `h_r`, `h_z` [W/(m²·K)], surroundings `T_inf` and amplitude
`ΔT` [K], the terms' weights `c`, eigenvalues `λ` [1/m], radial rates `μ`
[1/m] and coefficients `α`, `β`. Built by [`hollow_cylinder_series`](@ref).
"""
struct HollowCylinderSeries
    a::Float64
    b::Float64
    H::Float64
    k_r::Float64
    k_z::Float64
    h_r::Float64
    h_z::Float64
    T_inf::Float64
    ΔT::Float64
    c::NTuple{2,Float64}
    λ::NTuple{2,Float64}
    μ::NTuple{2,Float64}
    α::NTuple{2,Float64}
    β::NTuple{2,Float64}
end

"""
    hollow_cylinder_series(; a, b, H, k_r, k_z, h_r, h_z, T_inf, ΔT, c)

The steady hollow cylinder's solution for the given geometry, conductivities,
film coefficients and inner-wall profile `T_inf + ΔT Σ c_j cos(λ_j z)` over
the two weights `c`. The eigenvalues `λ_j = ζ_j/H` are the first two roots of
`ζ tan ζ = h_z H/k_z` ([`biot_eigenvalues`](@ref)); each term's radial
function is `R_j = α_j I₀(μ_j r) + β_j K₀(μ_j r)` with `R_j(a) = 1` and
`−k_r R_j′(b) = h_r R_j(b)`.
"""
function hollow_cylinder_series(;
    a::Real,
    b::Real,
    H::Real,
    k_r::Real,
    k_z::Real,
    h_r::Real,
    h_z::Real,
    T_inf::Real,
    ΔT::Real,
    c::NTuple{2,Real},
)
    0 < a < b || throw(ArgumentError("the radii must satisfy 0 < a < b"))
    H > 0 || throw(ArgumentError("the height must be positive"))
    min(k_r, k_z, h_r, h_z) > 0 ||
        throw(ArgumentError("the conductivities and film coefficients must be positive"))
    ζ = biot_eigenvalues(Float64(h_z * H / k_z), 2)
    λ = (ζ[1] / H, ζ[2] / H)
    μ = λ .* sqrt(k_z / k_r)
    coefficients = map(μ) do m
        I0a, K0a = besseli(0, m * a), besselk(0, m * a)
        I0b, I1b = besseli(0, m * b), besseli(1, m * b)
        K0b, K1b = besselk(0, m * b), besselk(1, m * b)
        A = k_r * m * I1b + h_r * I0b
        B = h_r * K0b - k_r * m * K1b
        Δ = A * K0a - B * I0a
        (-B / Δ, A / Δ)
    end
    return HollowCylinderSeries(
        Float64(a),
        Float64(b),
        Float64(H),
        Float64(k_r),
        Float64(k_z),
        Float64(h_r),
        Float64(h_z),
        Float64(T_inf),
        Float64(ΔT),
        Float64.(c),
        λ,
        μ,
        (coefficients[1][1], coefficients[2][1]),
        (coefficients[1][2], coefficients[2][2]),
    )
end

# The radial function of term j and its derivative.
_hc_R(p::HollowCylinderSeries, j, r) =
    p.α[j] * besseli(0, p.μ[j] * r) + p.β[j] * besselk(0, p.μ[j] * r)
_hc_dR(p::HollowCylinderSeries, j, r) =
    p.μ[j] * (p.α[j] * besseli(1, p.μ[j] * r) - p.β[j] * besselk(1, p.μ[j] * r))

# The antiderivative r (α I₁(μr) − β K₁(μr))/μ of r R_j(r): (x I₁(x))′ = x I₀(x)
# and (x K₁(x))′ = −x K₀(x).
_hc_rR_primitive(p::HollowCylinderSeries, j, r) =
    r * (p.α[j] * besseli(1, p.μ[j] * r) - p.β[j] * besselk(1, p.μ[j] * r)) / p.μ[j]

"""
    hollow_cylinder_theta(p, r, z)

The excess temperature `T − T_inf = ΔT Σ c_j R_j(r) cos(λ_j z)` [K] of the
steady hollow cylinder `p` ([`hollow_cylinder_series`](@ref)).
"""
hollow_cylinder_theta(p::HollowCylinderSeries, r::Real, z::Real) =
    p.ΔT * sum(p.c[j] * _hc_R(p, j, r) * cos(p.λ[j] * z) for j = 1:2)

"""
    hollow_cylinder_T(p, r, z)

The temperature [K] of the steady hollow cylinder `p` at radius `r` and height
`z`: `T_inf + ΔT Σ c_j R_j(r) cos(λ_j z)`.
"""
hollow_cylinder_T(p::HollowCylinderSeries, r::Real, z::Real) =
    p.T_inf + hollow_cylinder_theta(p, r, z)

"""
    hollow_cylinder_inner_T(p, z)

The inner wall's held temperature [K], `T_inf + ΔT Σ c_j cos(λ_j z)`: the
solution at `r = a`, each `R_j(a)` being 1. It takes any real `z`, dual
numbers included.
"""
hollow_cylinder_inner_T(p::HollowCylinderSeries, z::Real) =
    p.T_inf + p.ΔT * sum(p.c[j] * cos(p.λ[j] * z) for j = 1:2)

"""
    hollow_cylinder_dTdr(p, r, z)

The radial derivative `∂T/∂r = ΔT Σ c_j R_j′(r) cos(λ_j z)` [K/m],
`R_j′ = μ_j (α_j I₁(μ_j r) − β_j K₁(μ_j r))`.
"""
hollow_cylinder_dTdr(p::HollowCylinderSeries, r::Real, z::Real) =
    p.ΔT * sum(p.c[j] * _hc_dR(p, j, r) * cos(p.λ[j] * z) for j = 1:2)

"""
    hollow_cylinder_dTdz(p, r, z)

The axial derivative `∂T/∂z = −ΔT Σ c_j λ_j R_j(r) sin(λ_j z)` [K/m]; zero at
the symmetry plane `z = 0`.
"""
hollow_cylinder_dTdz(p::HollowCylinderSeries, r::Real, z::Real) =
    -p.ΔT * sum(p.c[j] * p.λ[j] * _hc_R(p, j, r) * sin(p.λ[j] * z) for j = 1:2)

"""
    hollow_cylinder_outer_flow(p, Θ)

The heat leaving through the outer wall `r = b` over the wedge angle `Θ`
[rad] [W]: the integral of `−k_r ∂T/∂r = h_r (T − T_inf)` over the wall's
area `Θ b dz`,

    Q_outer = Θ b h_r ΔT Σ c_j R_j(b) sin(λ_j H)/λ_j.
"""
hollow_cylinder_outer_flow(p::HollowCylinderSeries, Θ::Real) =
    Θ *
    p.b *
    p.h_r *
    p.ΔT *
    sum(p.c[j] * _hc_R(p, j, p.b) * sin(p.λ[j] * p.H) / p.λ[j] for j = 1:2)

"""
    hollow_cylinder_end_flow(p, Θ)

The heat leaving through the end `z = H` over the wedge angle `Θ` [rad] [W]:
the integral of `−k_z ∂T/∂z = h_z (T − T_inf)` over the end's area `Θ r dr`,

    Q_end = Θ h_z ΔT Σ c_j cos(λ_j H) [r (α_j I₁(μ_j r) − β_j K₁(μ_j r))/μ_j] from a to b.
"""
hollow_cylinder_end_flow(p::HollowCylinderSeries, Θ::Real) =
    Θ *
    p.h_z *
    p.ΔT *
    sum(
        p.c[j] *
        cos(p.λ[j] * p.H) *
        (_hc_rR_primitive(p, j, p.b) - _hc_rR_primitive(p, j, p.a)) for j = 1:2
    )

"""
    hollow_cylinder_inner_flow(p, Θ)

The heat entering the body through the inner wall `r = a` over the wedge
angle `Θ` [rad] [W]: the integral of the flux `−k_r ∂T/∂r` along `+r` over the
wall's area `Θ a dz`,

    Q_inner = −Θ a k_r ΔT Σ c_j R_j′(a) sin(λ_j H)/λ_j,

equal to `Q_outer + Q_end` (the symmetry plane carries none).
"""
hollow_cylinder_inner_flow(p::HollowCylinderSeries, Θ::Real) =
    -Θ *
    p.a *
    p.k_r *
    p.ΔT *
    sum(p.c[j] * _hc_dR(p, j, p.a) * sin(p.λ[j] * p.H) / p.λ[j] for j = 1:2)
