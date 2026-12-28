# Shared by the tests that hold the colored Jacobian of a moving mesh to dense
# automatic differentiation: include it by path.

using Test
using Pyrolysis.Assembly: residual!
using Pyrolysis.ColoredJacobian: _held_unknowns

"""
	without_held_columns(Jd, def, ws, u, t; J = nothing) -> Matrix
	without_held_columns(Jd, cp, u, t; J = nothing) -> Matrix

The dense Jacobian `Jd` of the residual of `def` at `(u, t)` with the columns of the
positions the closure holds set to zero: the Jacobian's pattern keeps the diagonal of
such a column alone, and stores zero there. Where the closure holds no position by
coordinate, `Jd` itself.

Which positions are held is read from the definition, so what lets a column be
left out is tested here on the dense matrix and the residual, which do not read it:
a held position's row of `Jd` is zero, the diagonal included, and so is its entry of
the residual. With the colored Jacobian `J` (sparse or dense), its held columns hold
zeros alone.
"""
function without_held_columns(Jd::AbstractMatrix, def, ws, u, t; J = nothing)
    held = _held_unknowns(def)
    held === nothing && return Jd
    du = zeros(length(u))
    residual!(du, u, def, t, ws)
    @test all(iszero, view(du, held))
    @test all(iszero, view(Jd, held, :))
    J === nothing || @test all(iszero, J[:, held])
    free = copy(Jd)
    free[:, held] .= 0.0
    return free
end

without_held_columns(Jd::AbstractMatrix, cp, u, t; J = nothing) =
    without_held_columns(Jd, cp.def, cp.ws, u, t; J)
