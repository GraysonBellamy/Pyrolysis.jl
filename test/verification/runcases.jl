"""
Verification-case harness (assert mode).

Runs every case in `test/verification/cases/` against its exact solution at
the CI resolution, with pinned tolerances and a convergence-order spot check.
The shared case definitions live in `casedefs.jl` (Test-free), which the
report-mode runner (`scripts/verification/run_reports.jl`) also consumes —
assert mode deliberately does no plotting and no artifact I/O.

Discovery: `test/runtests.jl` auto-includes `.jl` files directly under
`test/verification/` (non-recursive), so this file is the single entry point;
`casedefs.jl`, `cases/`, and `exact/` are only reached through the includes
below.
"""

using Test

include(joinpath(@__DIR__, "casedefs.jl"))

if !isdefined(@__MODULE__, :run_case_ci)
    # Set PYROLYSIS_VERIFICATION_PRINT_QOIS=1 to print every observed QoI and
    # convergence rate — the workflow for (re)pinning tolerances at 3× observed.
    _print_qois() = get(ENV, "PYROLYSIS_VERIFICATION_PRINT_QOIS", "0") == "1"

    # Set PYROLYSIS_TEST_FAST=1 to skip the convergence spot checks and the
    # cases of the full tier alone (`ci.full_tier_only`): every other case is
    # then solved at its CI resolution only (the pull-request workflow).
    _fast() = get(ENV, "PYROLYSIS_TEST_FAST", "0") == "1"
    _runs(case) = !(case.ci.full_tier_only && _fast())

    # Set PYROLYSIS_VERIFICATION_ONLY="V-RX-06,V-RX-07" to run the named cases
    # alone; unset runs all of them, an empty or unknown name is an error.
    function _selected_cases(cases)
        haskey(ENV, "PYROLYSIS_VERIFICATION_ONLY") || return cases
        names = strip.(split(ENV["PYROLYSIS_VERIFICATION_ONLY"], ","))
        unknown = setdiff(names, [c.id for c in cases])
        isempty(unknown) ||
            error("PYROLYSIS_VERIFICATION_ONLY names no case: $(join(unknown, ", "))")
        return filter(c -> c.id in names, cases)
    end

    function run_case_ci(case::VerificationCase)
        @testset "$(case.id) — $(case.title)" begin
            # Warm-up solve, discarded: the wall-time budget measures the case,
            # not Julia's compilation of its problem types. Errors surface in
            # the timed solve below.
            try
                _case_solve(case, case.build(case.ci.n_cells); case.solve_kwargs...)
            catch
            end
            wall = @elapsed begin
                problem = case.build(case.ci.n_cells)
                sol = _case_solve(case, problem; case.solve_kwargs...)
                @test sol.retcode == case.expected_retcode
                for q in case.qois(sol)
                    @testset "$(q.name)" begin
                        _print_qois() && println(
                            "[QoI] $(case.id) | $(q.name) | value=$(q.value) " *
                            "exact=$(q.exact) error=$(q.error) tol=$(q.tol)",
                        )
                        if !(q.error < q.tol)
                            @info "QoI out of tolerance" case.id q.name q.value q.exact q.error q.tol q.comment
                        end
                        @test q.error < q.tol
                    end
                end
                conv = case.ci.convergence
                if conv !== nothing && !_fast()
                    label =
                        conv.exact === nothing ?
                        "spatial convergence (expected order $(conv.expected_order))" :
                        "spatial convergence (exact: every error at most $(conv.exact))"
                    @testset "$label" begin
                        build = conv.build === nothing ? case.build : conv.build
                        errors = Float64[]
                        hs = Float64[]
                        for n in conv.n_cells
                            s = _case_solve(case, build(n); conv.solve_kwargs...)
                            @test s.retcode == case.expected_retcode
                            push!(errors, conv.error_fn(s))
                            push!(hs, 1.0 / n)
                        end
                        if conv.exact === nothing
                            rates = observed_orders(errors, hs)
                            _print_qois() && println(
                                "[QoI] $(case.id) | convergence | errors=$(errors) rates=$(rates)",
                            )
                            within =
                                all(r -> conv.min_order < r < conv.max_order, rates)
                            within || @info "convergence rates" case.id errors rates
                            @test within
                            @test mean(rates) > conv.min_mean_order
                        else
                            _print_qois() && println(
                                "[QoI] $(case.id) | convergence | errors=$(errors) exact",
                            )
                            @test all(<=(conv.exact), errors)
                        end
                    end
                end
            end
            @test wall < 5 * case.ci.budget_s
        end
    end
end

@testset "Verification suite (assert mode)" begin
    include(joinpath(@__DIR__, "exact", "selftests.jl"))

    # invokelatest: the case closures are defined during load (world-age).
    for case in Base.invokelatest(_selected_cases, load_verification_cases())
        Base.invokelatest(_runs, case) && Base.invokelatest(run_case_ci, case)
    end
end
