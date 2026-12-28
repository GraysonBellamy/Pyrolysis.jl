"""
Darcy flow through a rectangle converges at second order whatever the pressure
rise. The problem is V-GT-10a's: a uniform mass source in [0, 2H] × [0, H], the
bottom sealed, the top and both sides at p₀; its steady state, by Newton's
iteration on the gas rows with the solver's residual and Jacobian, is compared
with the series solution of p². Each half cell carries its gas at its mean
pressure, so the order of the pressure's L² and L∞ errors holds at peak rises
from 1e-4 to 1e-1 of p₀, in both energy forms.
"""

using Test
using Pyrolysis

include(joinpath(@__DIR__, "..", "verification", "casedefs.jl"))
include(joinpath(@__DIR__, "..", "verification", "cases", "V-GT-10.jl"))

# The L² (volume-weighted) and L∞ errors of the cell pressures [Pa] on 2n × n
# cells, with the peak `rise` above p₀ as a share of p₀.
function _rectangle_errors(rise, n, energy_state)
    case = _vgt10_rectangle(; ratio = 1.0, stretched = false, rise)
    sources = VolumetricSources((x, t) -> (0.0, case.S), nothing)
    problem = case.build(n)
    steady = discrete_steady_gas(setup(problem; energy_state, sources))
    e = steady.P .- sqrt.(case.u.(cell_centers(problem.mesh)))
    V = cell_volumes(problem.mesh)
    return (sqrt(sum(e .^ 2 .* V) / sum(V)), maximum(abs, e))
end

@testset "Darcy flow through a rectangle is second order at every pressure rise" begin
    for energy in (:temperature, :enthalpy), rise in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1)
        coarse = _rectangle_errors(rise, 8, energy)
        fine = _rectangle_errors(rise, 16, energy)
        @test all(o -> 1.9 < o < 2.1, log2.(coarse ./ fine))
    end
end
