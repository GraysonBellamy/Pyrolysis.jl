# =============================================================================
# V-CPL-08 — A wood slab of four columns that shrinks by 40 % is its line
# =============================================================================
#
# A 12 mm board of Douglas fir at 6 % moisture is heated on its top by
# 50 kW/m² for 600 s, while the top reradiates and convects (h = 10 W/(m²·K))
# to 300 K surroundings and exchanges gas with the ambient air through a film;
# its back is adiabatic and sealed. The deck is examples/douglas_fir_deck.jl:
# the wood, four intermediates and the char, the bound water, five pyrolysis
# gases, the water vapour and the air; five pyrolysis steps; the two-way phase
# change of the bound water; gas moved through the pores by lumped transfer
# and Darcy flow. The solid shrinks as it reacts and the mesh moves with it:
# 7.22 mm of the 12 mm are left at the end.
#
# The line has n equal cells. The slab is four columns of n cells, 5 cm wide,
# its sides adiabatic and sealed, and the column closure keeps every node to
# its column. No heat and no gas then crosses the faces between the columns,
# and every column of the slab is the line: the reference is the line's solve
# of the same problem, made by the same code. The slab is solved twice. With
# the grain off the wood carries gas alike in every direction. With the grain
# on the grain lies along the slab's width, where the permeability is a
# thousand times and the transfer coefficient ten times that through the
# depth, and the material's axes are convected with the solid; through the
# depth the wood is the line's, so the reference is the same line.
#
# Every solve holds a relative tolerance of 1e-8, the gas masses to what
# 0.1 Pa of pore pressure holds, and takes its own steps. Compared at the 3601
# output times, 1/6 s apart, for each of the two slabs: the largest mass-loss
# rate (within 1e-6 relative) and its time (within one output interval); the
# temperature of the back in every column (within 1e-5 K); the thickness
# through the run and at the end (within 1e-6 of the 12 mm); and the spread of
# the thickness across the slab (within 1e-10 m). Each solve must reach 600 s
# with no event ending it.
#
# Reported beside them and not asserted: the largest tilt of a row of the
# slab, the largest share of a face's gas conductance its two-point flux
# leaves out, the least corner fraction of a cell, the matrices the split
# linear solve factored whole, the steps of the slab and the line, and, for
# the grain off, the fall of the differences: slab and line are solved again
# at a relative tolerance of 1e-9 and 0.01 Pa, and each difference at 1e-8 and
# 0.1 Pa is divided by the one found there. The differences at 1e-8 are of the
# size of the two solves' own errors in time or below it, so no factor is
# asked of their fall.

include(joinpath(@__DIR__, "..", "..", "..", "examples", "douglas_fir_deck.jl"))

function _verification_case_vcpl08()
    columns = 4
    t_end = 600.0
    times = collect(range(0.0, t_end, length = 3601))
    configurations = [
        (label = "grain off", grain = false, name = "slab, grain off"),
        (label = "grain on", grain = true, name = "slab, grain on"),
    ]

    slab(n; grain) = douglas_fir_section(
        columns,
        n;
        sides = :sealed,
        grain,
        fixed = false,
        t_end,
        output_times = times,
    )

    # A probe at the centre of the bottom cell of every column: the back is
    # adiabatic, so its temperature there is the cell's.
    function bottom_probes(n)
        x(c) = (c - 0.5) * DOUGLAS_FIR_WIDTH / columns
        z = 0.5 * DOUGLAS_FIR_THICKNESS / n
        return (; (Symbol(:column, c) => [x(c), z] for c = 1:columns)...)
    end

    # The slab with the grain off, `problem`, is solved first, then the slab
    # with the grain on and the line. `closure` is the slabs' alone: a line
    # moves by its balance rows. Every quantity is a series over the output
    # times, so one snapshot of the slab's fields is kept. With `fall` the first
    # slab and the line are solved again at a tenth of the tolerances.
    function solve_fn(problem; closure, fall = false, kwargs...)
        n = length(unique(p[2] for p in problem.mesh.positions)) - 1
        solve_slab(p; kw...) =
            suite_solve(p; closure, probes = bottom_probes(n), snapshots = [t_end], kw...)
        solve_line(; kw...) =
            suite_solve(douglas_fir_line(n; t_end, output_times = times); kw...)
        slabs = [
            solve_slab(c.grain ? slab(n; grain = true) : problem; kwargs...) for
            c in configurations
        ]
        line = solve_line(; kwargs...)
        tight = nothing
        if fall
            tenth = (
                reltol = kwargs[:reltol] / 10,
                pressure_tolerance = kwargs[:pressure_tolerance] / 10,
            )
            tight = (;
                slab = solve_slab(problem; kwargs..., tenth...),
                line = solve_line(; kwargs..., tenth...),
            )
        end
        solves = [slabs; line; tight === nothing ? [] : [tight.slab, tight.line]]
        failed = findfirst(s -> s.retcode != :Success, solves)
        retcode = failed === nothing ? :Success : solves[failed].retcode
        return (; retcode, slabs, line, tight)
    end

    # What a slab and the line are compared in. A solve that ends early is
    # compared over the output times it reached; its end is a quantity of its
    # own.
    function differences(slab, line)
        K = length(intersect(slab.t, line.t))
        slab.t[1:K] == line.t[1:K] || error("the slab's saved times are not the line's")
        s, l = slab.extras, line.extras
        ks, kl = argmax(s.MLR_gauge), argmax(l.MLR_gauge)
        nodes = slab.columns.thickness
        return (;
            peak = (s.MLR_gauge[ks], l.MLR_gauge[kl]),
            t_peak = (slab.t[ks], line.t[kl]),
            back = [
                maximum(abs(p.T[k] - l.back_temperature[k]) for p in values(slab.probes))
                for k = 1:K
            ],
            thickness = abs.(s.thickness_history[1:K] .- l.thickness_history[1:K]),
            final = (s.thickness_history[end], l.thickness_history[end]),
            spread = [maximum(c) - minimum(c) for c in eachcol(nodes)],
        )
    end

    relative_peak(d) = abs(d.peak[1] - d.peak[2]) / d.peak[2]

    # Observed figures of each configuration: the temperature form, then the
    # enthalpy form (n = 20).
    observed = [
        (
            peak = "1.3e-10 and 8.9e-10",
            back = "2.6e-7 and 3.4e-7 K",
            thickness = "1.2e-10 and 4.6e-11",
            final = "2.8e-12 and 5.2e-13",
            spread = "1.1e-16 and 2.4e-16 m",
            tilt = "9.6e-15 and 1.7e-14 rad",
            dropped = "2.6e-12 and 3.0e-12",
            corner = "1.7e-13 and 2.2e-13",
            accepted = "3653 against 3634 and 3579 against 3565",
            rejected = "83 against 87 and 72 against 70",
        ),
        (
            peak = "3.7e-9 and 4.6e-10",
            back = "1.9e-6 and 2.4e-7 K",
            thickness = "4.6e-10 and 4.1e-11",
            final = "4.5e-11 and 2.6e-13",
            spread = "2.1e-16 and 5.6e-16 m",
            tilt = "1.7e-14 and 4.5e-14 rad",
            dropped = "2.5e-13 and 7.0e-13",
            corner = "1.9e-13 and 5.5e-13",
            accepted = "3593 against 3634 and 3577 against 3565",
            rejected = "71 against 87 and 71 against 70",
        ),
    ]

    function configuration_qois(label, slab, line, seen)
        d = differences(slab, line)
        L = DOUGLAS_FIR_THICKNESS   # the thickness at the start, the scale of its changes
        stopped = count(s -> s.retcode != :Success || s.outcome != :none, (slab, line))
        largest(name, x, tol, comment) =
            QoIResult(; name = "$label: $name", value = x, error = x, tol, comment)
        against(name, (x, exact), error, tol, comment) =
            QoIResult(; name = "$label: $name", value = x, exact, error, tol, comment)
        reported(name, x, exact, comment) = QoIResult(;
            name = "$label: $name",
            value = x,
            exact,
            error = abs(x - exact),
            tol = Inf,
            comment = "$comment; reported, not asserted",
        )
        steps(name, field, seen) = reported(
            name,
            Float64(getfield(slab.statistics, field)),
            Float64(getfield(line.statistics, field)),
            "the slab's against the line's; observed $seen",
        )
        # The bounds follow the relative tolerance of 1e-8: a hundred times it for
        # the relative figures, a thousand times it in kelvin for the back.
        return [
            against(
                "largest mass-loss rate, slab against line",
                d.peak,
                relative_peak(d),
                1e-6,
                "kg/(m²·s), the error relative to the line's; observed $(seen.peak)",
            ),
            against(
                "time of the largest mass-loss rate",
                d.t_peak,
                abs(d.t_peak[1] - d.t_peak[2]),
                1 / 6,
                "s, one output interval; observed 0 in both forms",
            ),
            largest(
                "largest |T_back, slab − line| over columns and output times",
                maximum(d.back),
                1e-5,
                "K; observed $(seen.back)",
            ),
            largest(
                "largest |thickness, slab − line| over output times",
                maximum(d.thickness) / L,
                1e-6,
                "over the 12 mm at the start; observed $(seen.thickness)",
            ),
            against(
                "thickness at the end",
                d.final,
                abs(d.final[1] - d.final[2]) / L,
                1e-6,
                "m, the error over the 12 mm at the start; observed $(seen.final)",
            ),
            largest(
                "largest spread of the thickness across the slab",
                maximum(d.spread),
                1e-10,
                "m, over its five lines of nodes, every output time; " *
                "observed $(seen.spread)",
            ),
            largest(
                "solves of slab and line that an event or a failure ended",
                Float64(stopped),
                0.5,
                "of two, each to return :Success with outcome :none; " *
                "observed 0 in both forms",
            ),
            reported(
                "largest tilt of a row",
                maximum(slab.extras.row_tilt),
                0.0,
                "rad; observed $(seen.tilt)",
            ),
            reported(
                "largest share of a face's gas conductance left out",
                maximum(slab.gas.dropped_conductance),
                0.0,
                "observed $(seen.dropped)",
            ),
            reported(
                "least corner fraction of a cell",
                minimum(slab.extras.corner_fraction),
                1.0,
                "1 for a rectangle; observed $(seen.corner) below it",
            ),
            reported(
                "matrices factored whole",
                Float64(slab.statistics.whole_factorizations),
                0.0,
                "by the slab's split linear solve; observed 0 in both forms",
            ),
            steps("accepted steps", :accepted, seen.accepted),
            steps("rejected steps", :rejected, seen.rejected),
        ]
    end

    # The differences of the first slab at the tolerances themselves over those
    # at a tenth of them.
    function fall_qois(r)
        loose = differences(r.slabs[1], r.line)
        tight = differences(r.tight.slab, r.tight.line)
        fall(name, a, b, unit, seen) = QoIResult(
            name = "$(configurations[1].label): fall of the difference in $name, " *
                   "reltol 1.0e-8 over 1.0e-9",
            value = a / b,
            error = a / b,
            tol = Inf,
            comment = "times, from $(round(a; sigdigits = 3))$unit at a relative " *
                      "tolerance of 1e-8 to $(round(b; sigdigits = 3))$unit at 1e-9; " *
                      "observed $seen; reported, not asserted",
        )
        L = DOUGLAS_FIR_THICKNESS
        return [
            fall(
                "the largest mass-loss rate",
                relative_peak(loose),
                relative_peak(tight),
                "",
                "0.68 and 30",
            ),
            fall(
                "the back's temperature",
                maximum(loose.back),
                maximum(tight.back),
                " K",
                "0.54 and 14",
            ),
            fall(
                "the thickness history",
                maximum(loose.thickness) / L,
                maximum(tight.thickness) / L,
                " of the 12 mm",
                "1.1 and 18",
            ),
        ]
    end

    function qois(r)
        q = reduce(
            vcat,
            configuration_qois(c.label, s, r.line, seen) for
            (c, s, seen) in zip(configurations, r.slabs, observed)
        )
        return r.tight === nothing ? q : [q; fall_qois(r)]
    end

    # Every third output time, 0.5 s apart, the largest mass-loss rate's among
    # them.
    drawn = 1:3:length(times)

    function curves(r)
        solves = [r.line; r.slabs]
        names = ["line"; [c.name for c in configurations]]
        function history(field)
            y(s) = getfield(s.extras, field)[drawn]
            return [
                CurveSeries(label = name, x = s.t[drawn], y = y(s)) for
                (name, s) in zip(names, solves)
            ]
        end
        # A logarithmic axis takes no zero, which the back holds while it is
        # still at its start.
        function back_difference(name, slab)
            ΔT = differences(slab, r.line).back
            k = filter(k -> ΔT[k] > 0, drawn)
            return CurveSeries(label = name, x = slab.t[k], y = ΔT[k])
        end
        return [
            ReportCurve(
                name = :mass_loss_rate,
                title = "V-CPL-08: mass-loss rate of the line and of the slab",
                xlabel = "t (s)",
                ylabel = "mass-loss rate (kg/(m²·s))",
                series = history(:MLR_gauge),
            ),
            ReportCurve(
                name = :thickness_history,
                title = "V-CPL-08: thickness of the line and of the slab",
                xlabel = "t (s)",
                ylabel = "thickness (m)",
                series = history(:thickness_history),
            ),
            ReportCurve(
                name = :back_difference_history,
                title = "V-CPL-08: largest |T_back, slab − line| over the columns",
                xlabel = "t (s)",
                ylabel = "|ΔT| (K)",
                series = [
                    back_difference(c.name, s) for (c, s) in zip(configurations, r.slabs)
                ],
                yscale = :log10,
            ),
        ]
    end

    return VerificationCase(
        id = "V-CPL-08",
        title = "a wood slab of four columns that shrinks by 40 % is its line",
        tags = [
            :ale,
            :volume_change,
            :kinetics,
            :gas_transport,
            :two_dimensional,
            :orientation,
            :reduction,
            :coupled,
        ],
        references = ["the line's solve of the same problem (this code)"],
        build = n -> slab(n; grain = false),
        solve_kwargs = (;
            DOUGLAS_FIR_SOLVE...,
            use_ale = true,
            closure = :column,
            reltol = 1e-8,
            pressure_tolerance = 0.1,
        ),
        solve_fn = solve_fn,
        qois = qois,
        # warm: about 90 s a slab and 5 s the line
        ci = CIConfig(n_cells = 20, budget_s = 250.0, full_tier_only = true),
        report = (
            n_cells_ladder = [20],
            resolution = "cells through the thickness",
            solve_kwargs = (fall = true,),
            qoi_curves = (:mass_loss_rate, :thickness_history, :back_difference_history),
            note = "The reference is the line's solve of the same problem; the slab's " *
                   "mesh moves by the column closure, the line's by its balance rows.",
            curves = curves,
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vcpl08)
