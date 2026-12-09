# ============================================================================
# Boundary parameters of position and time
# ============================================================================

using ..Physics: primal

"""
	AtFace(f)

A boundary parameter that depends on position and time: `f(x, t)` with `x`
the centre of the face the condition applies on, at the current node
positions (a number on a line, an `SVector` on a mesh of more than one
dimension), and `t` the time [s]. Accepted wherever a parameter of a boundary
condition may be a number or a function of time: `HeatFluxBC`'s `flux`,
`ConvectiveBC`'s `h` and `T_inf`, `RadiativeBC`'s `ε`, `T_inf` and `F`,
`DirichletThermalBC`'s `T`, `RadiativeFluxBC`'s `flux` and `absorptivity`,
`GasReservoir`'s `P`, `T` and `mole_fractions` (a function returning the named
tuple), `NeumannPressureBC`'s `gradient`, `T` and `mole_fractions`, the
entries of `MassFluxBC`'s `fluxes` and `inflow_temperature`, a
`MassTransferFilm`'s conductance and `ConvectivePressureBC`'s `resistance`.
An emissivity, a film conductance or a resistance given as `AtFace` depends
on the face and the time in place of the surface temperature.

```julia
HeatFluxBC(AtFace((x, t) -> 5e4 * (1 - 0.1 * (x[1] - 0.05)^2 / 0.05^2)))
```
"""
struct AtFace{F}
    f::F
end

"""
	FaceValue(value)

An [`AtFace`](@ref) parameter bound at one face and time: its value there,
which the residual reads as it reads a number.
"""
struct FaceValue{T}
    value::T
end

@inline Materials.evaluate_param(p::FaceValue, t) = p.value
@inline Materials.evaluate_param_T(p::FaceValue, T) = p.value
_get_scalar_value(::AtFace) = nothing
@inline _fractions(x::FaceValue, t) = x.value

"""
	map_parameters(g, x)

`x` rebuilt with `g` applied to each of its parameters: a boundary condition,
a reservoir, a film, or a tuple of these, element by element. Anything without
parameters is returned as it is.
"""
@inline map_parameters(g, x) = x
@inline map_parameters(g, x::Tuple) = map(b -> map_parameters(g, b), x)
@inline map_parameters(g, bc::HeatFluxBC) = HeatFluxBC(g(bc.flux))
@inline map_parameters(g, bc::ConvectiveBC) = ConvectiveBC(g(bc.h), g(bc.T_inf), bc.blowing)
@inline map_parameters(g, bc::RadiativeBC) = RadiativeBC(g(bc.ε), g(bc.T_inf), g(bc.F))
@inline map_parameters(g, bc::DirichletThermalBC) = DirichletThermalBC(g(bc.T))
@inline map_parameters(g, bc::RadiativeFluxBC) =
    RadiativeFluxBC(g(bc.flux), g(bc.absorptivity), bc.distribution)
@inline map_parameters(g, bc::CombinedThermalBC) =
    CombinedThermalBC(map(b -> map_parameters(g, b), bc.bcs))
@inline map_parameters(g, r::GasReservoir) =
    GasReservoir(g(r.P), g(r.T), g(r.mole_fractions))
@inline map_parameters(g, f::MassTransferFilm) = MassTransferFilm(g(f.conductance))
@inline map_parameters(g, bc::AmbientGasBC) =
    AmbientGasBC(map_parameters(g, bc.reservoir), map_parameters(g, bc.film))
@inline map_parameters(g, bc::ConvectivePressureBC) = ConvectivePressureBC(
    map_parameters(g, bc.reservoir),
    g(bc.resistance),
    bc.flow,
    map_parameters(g, bc.film),
)
@inline map_parameters(g, bc::NeumannPressureBC) =
    NeumannPressureBC(g(bc.gradient), g(bc.T), g(bc.mole_fractions))
@inline map_parameters(g, bc::MassFluxBC) =
    MassFluxBC(g(bc.fluxes), g(bc.inflow_temperature))

# A parameter bound at the face `x` and time `t`, entry by entry for a tuple.
@inline _bind_parameter(p::AtFace, x, t) = FaceValue(p.f(x, t))
@inline _bind_parameter(p::Union{Tuple,NamedTuple}, x, t) =
    map(q -> _bind_parameter(q, x, t), p)
@inline _bind_parameter(p, x, t) = p

# A bound parameter's plain value, entry by entry for a tuple.
@inline _primal_parameter(p::FaceValue) = FaceValue(primal(p.value))
@inline _primal_parameter(p::FaceValue{<:Union{Tuple,NamedTuple}}) =
    FaceValue(map(primal, p.value))
@inline _primal_parameter(p::Union{Tuple,NamedTuple}) = map(_primal_parameter, p)
@inline _primal_parameter(p) = p

# Whether a value of type `T` holds a parameter of type `P` anywhere in its
# fields; `seen` holds the types already walked, so that a type reached again
# (a type's own `DataType`, a recursive structure) ends the walk.
function _holds(::Type{P}, ::Type{T}, seen = Set{Type}()) where {P,T}
    T <: P && return true
    T <: Union{Number,Symbol,AbstractString,Function,AbstractArray,Nothing,Type,Module} &&
        return false
    (isconcretetype(T) && isstructtype(T)) || return false
    T in seen && return false
    push!(seen, T)
    return any(F -> _holds(P, F, seen), fieldtypes(T))
end

"""
	face_dependent(x) -> Bool

Whether `x` (a condition, a reservoir, a film, a binding) holds an
[`AtFace`](@ref) parameter: a constant of its type.
"""
@generated face_dependent(x) = _holds(AtFace, x)

"""
	face_bound(x) -> Bool

Whether `x` holds a [`FaceValue`](@ref): a constant of its type.
"""
@generated face_bound(x) = _holds(FaceValue, x)

"""
	bind_face(x, position, t)

`x` with every [`AtFace`](@ref) parameter replaced by its
[`FaceValue`](@ref) at the face centre `position` and time `t`; `x` itself,
unread, when it holds none.
"""
@inline bind_face(x, position, t) =
    face_dependent(x) ? map_parameters(p -> _bind_parameter(p, position, t), x) : x

"""
	primal_face(x)

`x` with every [`FaceValue`](@ref) reduced to its plain value (the value of a
dual number); `x` itself when it holds none.
"""
@inline primal_face(x) = face_bound(x) ? map_parameters(_primal_parameter, x) : x
