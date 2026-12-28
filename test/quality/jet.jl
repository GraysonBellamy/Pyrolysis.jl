# JET.jl static type-inference checks (the Julia analogue of mypy).
#
# Run standalone:  julia --project=test/quality test/quality/jet.jl
#
# Policy (gating, owned-only): JET's *whole-package* analysis also reports on code we
# can't fix here — locals of the solver packages it takes for possibly undefined, and
# field reads, conversions and broadcasts in Base on types that do not reach them.
# `target_modules=(Pyrolysis,)` keeps the reports whose innermost frame is in code we
# own; we gate that set to zero. A misspelt field fails inside `Base.getproperty`, so
# the filter drops it. To inspect the full (noisy) report, drop `target_modules`.
using JET
using Pyrolysis
using Test

@testset "JET — type analysis (Pyrolysis-owned)" begin
    result =
        report_package(Pyrolysis; target_modules = (Pyrolysis,), toplevel_logger = nothing)
    reports = JET.get_reports(result)

    if isempty(reports)
        @info "JET: no Pyrolysis-owned reports."
    else
        @warn "JET: $(length(reports)) Pyrolysis-owned report(s) detected — see below"
        show(stdout, result)
        println(stdout)
    end

    @test isempty(reports)
end
