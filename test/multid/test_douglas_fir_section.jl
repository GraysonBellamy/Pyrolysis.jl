using Test
using Pyrolysis

# The Douglas fir section of `examples/douglas_fir_deck.jl` (fourteen components,
# five reactions, the two-way phase change of the bound water), 5 cm wide and
# 12 mm deep on 20 × 10 cells, both sides open to the ambient air, the grain
# along the section, over its first minute in the inventory form through
# `solve`. Along the grain the sides draw air in while they vent, and the pore
# pressure falls below the ambient one under the drying front. In the full tier
# only: the pull-request workflow sets `PYROLYSIS_TEST_FAST=1`. Each figure
# beside a check is this deck's.
include(joinpath(@__DIR__, "..", "..", "examples", "douglas_fir_deck.jl"))

_fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"

if !_fast()
    @testset "the Douglas fir section open at both sides with the grain along it, a minute in the inventory form" begin
        rec = ConservationRecorder()
        sol = solve(
            douglas_fir_section(20, 10; grain = true);
            DOUGLAS_FIR_SOLVE...,
            use_ale = false,
            energy_state = :enthalpy,
            callback = rec,
        )
        @test sol.retcode === :Success                       # 488 accepted, 25 rejected
        @test sol.statistics.domain_rejections == 0
        @test sol.statistics.transport_rejections == 0
        # Every surface solve, at every saved time, converged to its root's
        # tolerance on each tag
        for (tag, b) in sol.gas.boundary
            @test all(<=(2e-12), b.residual)                 # sides 1.97e-12, top 1.55e-12
        end
        audit = conservation_audit(sol, rec)
        @test abs(audit.mass.relative) <= 1e-6               # 4.2e-15
        @test abs(audit.energy.relative) <= 1e-6             # 1.7e-15
        species = gas_species_audit(sol, rec).species
        @test all(s -> abs(s.relative) <= 1e-6, species)     # 2.9e-11 at most
        # The faces' K-orthogonality defect at every saved time: round-off
        @test all(<=(1e-12), sol.gas.orthogonality)          # 1.5e-13 rad
    end
end
