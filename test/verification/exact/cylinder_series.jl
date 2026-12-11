# =============================================================================
# Exact solutions: the infinite solid cylinder's eigenfunction series
# =============================================================================
#
# Coordinate r̃ = r/R ∈ [0, 1] from the axis (r̃ = 0) to the surface (r̃ = 1),
# Fourier number Fo = α t/R². The eigenvalues are bracketed between the zeros
# of J₀ and J₁, themselves bracketed and bisected, so no root is a
# hard-coded float.

using SpecialFunctions: besselj0, besselj1

"""
    bessel_j0_zeros(n_zeros)

The first `n_zeros` positive zeros `j₀,ₘ` of the Bessel function `J₀`. By
McMahon's expansion `j₀,ₘ = (m − 1/4)π + 1/(8(m − 1/4)π) + …` (DLMF
10.21.19), zero `m` lies in `((m − 1/2)π, mπ)`, where it is bracketed and
bisected.
"""
bessel_j0_zeros(n_zeros::Int) =
    [bisect_root(besselj0, (m - 0.5) * π, m * π) for m = 1:n_zeros]

"""
    bessel_j1_zeros(n_zeros)

The first `n_zeros` positive zeros `j₁,ₘ` of the Bessel function `J₁`. By
McMahon's expansion `j₁,ₘ = (m + 1/4)π − 3/(8(m + 1/4)π) + …` (DLMF
10.21.19), zero `m` lies in `(mπ, (m + 1/2)π)`, where it is bracketed and
bisected.
"""
bessel_j1_zeros(n_zeros::Int) =
    [bisect_root(besselj1, m * π, (m + 0.5) * π) for m = 1:n_zeros]

"""
    cylinder_biot_eigenvalues(Bi, n_roots)

First `n_roots` positive roots of the solid cylinder's eigencondition
`λ J₁(λ) = Bi J₀(λ)`, `Bi = hR/k` (Carslaw & Jaeger ch. VII, the cylinder with
radiation at its surface). On the interval between `j₁,ₘ₋₁` (with `j₁,₀ = 0`)
and `j₀,ₘ`, the ratio `λ J₁(λ)/J₀(λ)` rises from 0 to +∞, so root `m` lies
there; it is bisected on the pole-free form `g(λ) = λ J₁(λ) − Bi J₀(λ)`. As
`Bi → ∞` the roots tend to the zeros of `J₀`, those of a surface held at the
surroundings' temperature.
"""
function cylinder_biot_eigenvalues(Bi::Float64, n_roots::Int)
    Bi > 0 || throw(ArgumentError("Bi must be positive"))
    g(λ) = λ * besselj1(λ) - Bi * besselj0(λ)
    j0 = bessel_j0_zeros(n_roots)
    j1 = vcat(0.0, bessel_j1_zeros(n_roots - 1))
    return [bisect_root(g, j1[m], j0[m]) for m = 1:n_roots]
end

# The coefficient of mode λ in the expansion of a uniform start:
# Dₘ = 2 J₁(λₘ)/(λₘ (J₀²(λₘ) + J₁²(λₘ))).
_cylinder_coefficient(λ) = 2 * besselj1(λ) / (λ * (besselj0(λ)^2 + besselj1(λ)^2))

# Sum `term(λ, Dₘ exp(−λ² Fo))` over the modes until a mode's bound
# `|Dₘ| exp(−λ² Fo) max(1, λ)` falls below machine tolerance; the bound, not
# the term, ends the sum, so a mode whose Bessel factor is near a zero does not.
function _cylinder_sum(term, Fo, λs)
    acc = 0.0
    for λ in λs
        a = _cylinder_coefficient(λ) * exp(-λ^2 * Fo)
        acc += term(λ, a)
        abs(a) * max(1.0, λ) < 1e-17 * max(1.0, abs(acc)) && break
    end
    return acc
end

"""
    cylinder_convective_theta(r̃, Fo, λs)

Dimensionless temperature `Θ = (T − T∞)/(Tᵢ − T∞)` of an infinite solid
cylinder initially at uniform `Tᵢ`, convecting to `T∞` at `r̃ = 1` with
`Bi = hR/k` (encoded in the eigenvalues `λs` from
[`cylinder_biot_eigenvalues`](@ref)), Carslaw & Jaeger ch. VII:

    Θ = Σₘ Dₘ exp(−λₘ² Fo) J₀(λₘ r̃),   Dₘ = 2 J₁(λₘ) / (λₘ (J₀²(λₘ) + J₁²(λₘ)))

Summed until the modes fall below machine tolerance; the truncation error
of `n` roots is `O(exp(−λₙ² Fo))` with `λₙ ≈ (n − 1/4)π`: 80 roots are
machine-accurate for `Fo ≳ 6.5e-4`.
"""
function cylinder_convective_theta(r̃::Real, Fo::Real, λs::Vector{Float64})
    Fo <= 0 && return 1.0
    return _cylinder_sum((λ, a) -> a * besselj0(λ * r̃), Fo, λs)
end

"""
    cylinder_convective_dtheta(r̃, Fo, λs)

The radial derivative `∂Θ/∂r̃` of [`cylinder_convective_theta`](@ref):

    ∂Θ/∂r̃ = −Σₘ Dₘ λₘ exp(−λₘ² Fo) J₁(λₘ r̃)

At `r̃ = 1` it is the heat flowing in through the surface: per unit length of
the cylinder, `2π k (Tᵢ − T∞) ∂Θ/∂r̃(1)`, equal to `−2π k (Tᵢ − T∞) Bi Θ(1)`
by the surface condition.
"""
function cylinder_convective_dtheta(r̃::Real, Fo::Real, λs::Vector{Float64})
    Fo <= 0 && throw(ArgumentError("the surface gradient is defined for Fo > 0"))
    return _cylinder_sum((λ, a) -> -a * λ * besselj1(λ * r̃), Fo, λs)
end

"""
    cylinder_convective_theta_mean(Fo, λs)

The mean over the cross section, `2∫₀¹ Θ r̃ dr̃`, of
[`cylinder_convective_theta`](@ref):

    ⟨Θ⟩ = Σₘ Dₘ exp(−λₘ² Fo) 2 J₁(λₘ)/λₘ

the mean of `J₀(λ r̃)` over the unit disc being `2 J₁(λ)/λ`.
"""
function cylinder_convective_theta_mean(Fo::Real, λs::Vector{Float64})
    Fo <= 0 && return 1.0
    return _cylinder_sum((λ, a) -> a * 2 * besselj1(λ) / λ, Fo, λs)
end
