"""
Temperature-dependent property functions.

All property types implement the callable interface: `(p::PropertyType)(T) -> value`
"""

# ============================================================================
# Property Function Types
# ============================================================================

"""
	ConstantProperty{T<:Real}

A property that does not depend on temperature.

# Example
```julia
k = ConstantProperty(0.21)  # W/(m·K)
k(300.0)  # Returns 0.21
k(500.0)  # Returns 0.21
```
"""
struct ConstantProperty{T<:Real} <: AbstractPropertyFunction
    value::T
end

"""
	LinearProperty{T<:Real}

A property that varies linearly with temperature: `p(T) = a + b*T`

# Fields
- `a::T`: Intercept (value at T=0)
- `b::T`: Slope (change per Kelvin)

# Example
```julia
cp = LinearProperty(1420.0, 2.5)  # J/(kg·K)
cp(300.0)  # Returns 1420 + 2.5*300 = 2170
```
"""
struct LinearProperty{T<:Real} <: AbstractPropertyFunction
    a::T  # intercept
    b::T  # slope
end

"""
	PolynomialProperty{N,T<:Real}

A property defined by a polynomial: `p(T) = c₀ + c₁T + c₂T² + ...`

# Fields
- `coeffs::NTuple{N,T}`: Polynomial coefficients (c₀, c₁, ..., cₙ₋₁)

# Example
```julia
cp = PolynomialProperty((1000.0, 2.0, 0.001))  # c₀ + c₁T + c₂T²
cp(300.0)  # Returns 1000 + 2*300 + 0.001*300² = 1690
```
"""
struct PolynomialProperty{N,T<:Real} <: AbstractPropertyFunction
    coeffs::NTuple{N,T}
end

"""
	ArrheniusProperty{T<:Real}

A property following Arrhenius form: `p(T) = A * exp(-E / (R*T))`

Primarily used for reaction rate constants.

# Fields
- `A::T`: Pre-exponential factor
- `E::T`: Activation energy [J/mol]

# Example
```julia
k = ArrheniusProperty(8.5e12, 188e3)
k(600.0)  # Returns 8.5e12 * exp(-188000 / (8.314 * 600))
```
"""
struct ArrheniusProperty{T<:Real} <: AbstractPropertyFunction
    A::T       # pre-exponential factor
    E::T       # activation energy [J/mol]
end

# Promote mixed numeric types to a common float type (so e.g.
# `ArrheniusProperty(8.5e12, 188_000)` with an integer E works).
ArrheniusProperty(A::Real, E::Real) = ArrheniusProperty(promote(float(A), float(E))...)

"""
	TableProperty{N,T<:Real}

A property defined by tabulated data with linear interpolation.

# Fields
- `temperatures::NTuple{N,T}`: Temperature values (must be sorted ascending)
- `values::NTuple{N,T}`: Property values at each temperature

# Example
```julia
k = TableProperty((300.0, 400.0, 500.0), (0.20, 0.22, 0.25))
k(350.0)  # Returns 0.21 (linear interpolation)
```
"""
struct TableProperty{N,T<:Real} <: AbstractPropertyFunction
    temperatures::NTuple{N,T}
    values::NTuple{N,T}

    function TableProperty(temps::NTuple{N,T}, vals::NTuple{N,T}) where {N,T<:Real}
        # Verify temperatures are sorted
        for i = 1:(N-1)
            temps[i] >= temps[i+1] && error("Temperatures must be strictly increasing")
        end
        new{N,T}(temps, vals)
    end
end

"""
	CallableProperty{F}

A property defined by an arbitrary callable (function or functor).

# Fields
- `func::F`: Any callable f(T) -> value

# Example
```julia
# Ideal gas density
ρ_gas = CallableProperty(T -> P_REF * M / (R_GAS * T))
ρ_gas(300.0)  # Returns density at 300 K
```
"""
struct CallableProperty{F} <: AbstractPropertyFunction
    func::F
end

"""
	SutherlandProperty(μ_ref, T_ref, S)
	SutherlandProperty()   # canonical air constants

Sutherland's law for the temperature dependence of a gas transport property:

	μ(T) = μ_ref × (T/T_ref)^(3/2) × (T_ref + S)/(T + S)

The zero-argument form is the canonical Sutherland **air** triple
(μ_ref = 1.716e-5 Pa·s at T_ref = 273.15 K, S = 110.4 K; e.g. White, *Viscous
Fluid Flow*), giving μ(300 K) = 1.846e-5 Pa·s. This is the default carried by
[`Material`](@ref)'s `gas_viscosity` field.

# Fields
- `μ_ref`: Reference viscosity at `T_ref` [Pa·s]
- `T_ref`: Correlation reference temperature [K] — **not** the global enthalpy
  datum `T_REF = 298.15 K`; do not conflate the two
- `S`: Sutherland constant [K]

# Temperature bracket
Like every property law, it evaluates at `property_temperature(T)`, the
temperature clamped to `[T_PROPERTY_MIN, T_PROPERTY_MAX]`, so a diverging
Newton trial state cannot reach `T^1.5` at a negative temperature. The
viscosity floor `MU_FLOOR` is applied separately, where the state mapping
forms the Darcy mobility.

# Example
```julia
SutherlandProperty()(300.0)                  # ≈ 1.846e-5 Pa·s (air)
SutherlandProperty(2.0e-5, 350.0, 120.0)     # a different gas
```
"""
struct SutherlandProperty{T<:Real} <: AbstractPropertyFunction
    μ_ref::T
    T_ref::T
    S::T
end

SutherlandProperty() = SutherlandProperty(1.716e-5, 273.15, 110.4)
SutherlandProperty(μ_ref::Real, T_ref::Real, S::Real) =
    SutherlandProperty(promote(float(μ_ref), float(T_ref), float(S))...)

"""
	StateDependentProperty{F}

A property that depends on both temperature and cell state (concentrations).

This is used for properties like moisture-dependent heat of sorption where
the property value depends on the current composition of the material,
not just temperature.

# Fields
- `func::F`: Any callable f(T, ξ) -> value where ξ is the concentration tuple

# Example
```julia
# Heat of sorption that increases as moisture content decreases
# HoS(MC) = 2275 + 860 * exp(-0.120 * MC) [kJ/kg]
MOISTURE_IDX = 7
heat_sorption = StateDependentProperty((T, ξ) -> begin
	ξ_total = sum(ξ[i] for i in 1:7)  # total solid + liquid mass
	MC = 100.0 * ξ[MOISTURE_IDX] / max(ξ_total, 1.0)  # moisture content %
	return (2275.0 + 860.0 * exp(-0.120 * MC)) * 1e3  # Convert to J/kg
end)
```

# Notes
- When used as a heat of reaction, the concentration ξ is automatically
  passed by the kinetics evaluation functions.
- Calling with just T (without ξ) will raise an error since state is required.
"""
struct StateDependentProperty{F} <: AbstractPropertyFunction
    func::F
end

# ============================================================================
# Callable Interface
# ============================================================================

"""
	property_temperature(T) -> T clamped to [T_PROPERTY_MIN, T_PROPERTY_MAX]

The temperature a property law is evaluated at. Inside the bracket this is
the identity (bit-for-bit, derivative 1); outside it the law sees the
nearest bracket end, so a nonphysical Newton trial temperature cannot reach
a fractional power or a fitted polynomial's far extrapolation. The bracket is
the interval on which the component constructors validate the law.
"""
@inline property_temperature(T) = clamp(T, T_PROPERTY_MIN, T_PROPERTY_MAX)

# Temperature-only evaluation
@inline (p::ConstantProperty)(T) = p.value
@inline (p::LinearProperty)(T) = (Tp = property_temperature(T); p.a + p.b * Tp)
@inline (p::PolynomialProperty)(T) = evalpoly(property_temperature(T), p.coeffs)
@inline (p::ArrheniusProperty)(T) = p.A * exp(-p.E / (R_GAS * property_temperature(T)))
@inline (p::CallableProperty)(T) = p.func(property_temperature(T))
@inline function (p::SutherlandProperty)(T)
    Tp = property_temperature(T)
    return p.μ_ref * (Tp / p.T_ref)^1.5 * (p.T_ref + p.S) / (Tp + p.S)
end
@inline (p::TableProperty{N,T})(Tq::Real) where {N,T} =
    linear_interpolate(p.temperatures, p.values, property_temperature(Tq))

# Temperature and state evaluation (state ignored for non-state-dependent properties)
@inline (p::AbstractPropertyFunction)(T, ξ) = p(T)

# StateDependentProperty requires both T and ξ
@inline (p::StateDependentProperty)(T, ξ) = p.func(property_temperature(T), ξ)

@inline function (p::StateDependentProperty)(T)
    error(
        "StateDependentProperty requires concentration state: use p(T, ξ) instead of p(T)",
    )
end

"""
	identically_zero(p::AbstractPropertyFunction) -> Bool

Whether the law is zero at every temperature, read from its structure rather
than from samples: a zero constant, zero coefficients, a zero pre-exponential
factor or reference value, or a table of zeros (linear between its points and
constant beyond them). A law given by a function is never taken to vanish.
"""
identically_zero(p::ConstantProperty) = iszero(p.value)
identically_zero(p::LinearProperty) = iszero(p.a) && iszero(p.b)
identically_zero(p::PolynomialProperty) = all(iszero, p.coeffs)
identically_zero(p::ArrheniusProperty) = iszero(p.A)
identically_zero(p::TableProperty) = all(iszero, p.values)
identically_zero(p::SutherlandProperty) = iszero(p.μ_ref)
identically_zero(::AbstractPropertyFunction) = false

# ============================================================================
# Helper Functions
# ============================================================================

"""
	linear_interpolate(xs, ys, x)

Perform linear interpolation in a sorted table, holding the end values outside it.
"""
@inline function linear_interpolate(xs::NTuple{N,T}, ys::NTuple{N,T}, x::Real) where {N,T}
    if x <= xs[1]
        return ys[1]
    elseif x >= xs[N]
        return ys[N]
    end

    # Binary search for the interval
    # For small N, linear search is faster
    if N <= 8
        @inbounds for i = 1:(N-1)
            if x < xs[i+1]
                t = (x - xs[i]) / (xs[i+1] - xs[i])
                return ys[i] + t * (ys[i+1] - ys[i])
            end
        end
    else
        # Binary search for larger tables
        lo, hi = 1, N
        while lo < hi - 1
            mid = (lo + hi) ÷ 2
            if x < xs[mid]
                hi = mid
            else
                lo = mid
            end
        end
        @inbounds begin
            t = (x - xs[lo]) / (xs[hi] - xs[lo])
            return ys[lo] + t * (ys[hi] - ys[lo])
        end
    end

    # Fallback (should not reach here)
    return ys[N]
end

"""
	PerAxis(a₁, a₂, a₃)

A component property with one value per material axis, in the material's axis
order (wood: longitudinal, radial, tangential), each entry anything a scalar
property accepts: a number, a `(a, b)` linear law, a function of temperature or
a property function. A solid's or a liquid's thermal conductivity `k`,
permeability `κ` and gas transfer coefficient `λ` may be given per axis. A line
declares the material axis it runs along (`line_mesh(x; material_axis)`), and
its problem is solved with each per-axis property replaced by its entry along
that axis ([`along_axis`](@ref)), so one material serves a line along each
axis. On a fixed mesh of two or three dimensions the problem's `orientation`
gives the axes at every face, and the conductivity is mixed along each axis
separately. The gas transport there reads one conductivity and one set of
transport coefficients per cell: a per-axis permeability or transfer
coefficient must be zero along every axis, and where gas moves the
conductivity must be the same along every axis. A per-axis property is not
evaluated as it is: calling it throws.

```julia
wood = SolidComponent(:wood; ρ = 450.0, c = 1500.0, k = PerAxis(0.35, 0.15, 0.13),
                      κ = PerAxis(1e-13, 1e-16, 1e-16), λ = 1.5e-6)
```
"""
struct PerAxis{A<:NTuple{3,AbstractPropertyFunction}} <: AbstractPropertyFunction
    axes::A
    function PerAxis(axes::A) where {A<:NTuple{3,AbstractPropertyFunction}}
        any(a -> a isa PerAxis, axes) &&
            throw(ArgumentError("the entries of a PerAxis property are scalar properties"))
        return new{A}(axes)
    end
end
PerAxis(a₁, a₂, a₃) = PerAxis((to_property(a₁), to_property(a₂), to_property(a₃)))

(::PerAxis)(T) = throw(
    ArgumentError(
        "a property with one value per material axis is evaluated along an axis: a " *
        "line declares the axis it runs along, line_mesh(x; material_axis = 1, 2 or 3), " *
        "and on a mesh of two or three dimensions the problem's orientation gives the axes",
    ),
)
identically_zero(p::PerAxis) = all(identically_zero, p.axes)

"""
	to_property(x)

Convert various inputs to a property function.
- Numbers become ConstantProperty
- Tuples of 2 numbers become LinearProperty
- Functions become CallableProperty
- Property functions pass through unchanged
"""
to_property(x::AbstractPropertyFunction) = x
to_property(x::Real) = ConstantProperty(Float64(x))
to_property(x::Tuple{Real,Real}) = LinearProperty(Float64(x[1]), Float64(x[2]))
to_property(f::Function) = CallableProperty(f)

# ============================================================================
# Unified parameter evaluation
# ============================================================================
#
# Single, AD-compatible interface for evaluating parameters that may be
# constants, functions of time, or functions of temperature. Type-stable —
# preserves Dual number types so the kernels remain AD-clean.

"""
	evaluate_param(param, t)

Evaluate a time-dependent parameter. Handles constants (`Real`) and unary
functions. For constants the AD type of `t` is preserved.
"""
@inline evaluate_param(param::Real, t) = convert(typeof(t), param)
@inline evaluate_param(param::Function, t) = param(t)

"""
	evaluate_param_T(param, T)

Evaluate a temperature-dependent parameter. Handles constants (`Real`),
unary functions, and `AbstractPropertyFunction` callables. AD type of `T`
is preserved for constants.
"""
@inline evaluate_param_T(param::Real, T) = convert(typeof(T), param)
@inline evaluate_param_T(param::Function, T) = param(T)
@inline evaluate_param_T(param::AbstractPropertyFunction, T) = param(T)
# Fast-path: ConstantProperty bypasses the dynamic-dispatch hop
# through param(T) to the value field directly.
@inline evaluate_param_T(param::ConstantProperty, T) = param.value
