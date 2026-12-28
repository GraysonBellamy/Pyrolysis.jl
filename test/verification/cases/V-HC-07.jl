# =============================================================================
# V-HC-07 — A box of columns with adiabatic sides is the line
# =============================================================================
#
# A 10 mm conductor whose specific heat and conductivity rise linearly with
# temperature (ρ = 500 kg/m³, c = 1000 + T J/(kg·K), k = 0.1 + 2·10⁻⁴ T
# W/(m·K), ε = 0.9), uniformly at 300 K, is heated on its top by 30 kW/m²
# while it reradiates and convects (h = 10 W/(m²·K)) to 300 K surroundings;
# its bottom is adiabatic. The line has n cells growing by 1.05 from the top;
# the box is four columns of 1 m width over the same node heights, its sides
# adiabatic, so each box cell has its line cell's volume. Heat then crosses no
# side face, and every column of the box is the line: the reference is the
# line's solve of the same problem, made by the same code.
#
# Both solves start with a 0.1 s step and run to 300 s. Compared at every
# output time: the step counts (equal), every box cell's temperature against
# its line cell's and the surface temperatures (within 1e-8 K), the spread
# across the columns (within 1e-10 K) and the box's energy per column against
# the line's (within 1e-12 relative). The reradiation and the temperature-
# dependent properties make the rows nonlinear, so the identity is not one of
# a linear system. A first step of 0.1 s keeps the first error estimate clear
# of round-off: from a uniform start a first step of 10⁻⁴ s carries round-off
# into the estimate, the next step amplifies it to the size of the tolerance,
# and the two solves' step sequences part.

function _verification_case_vhc07()
    columns = 4
    L = 0.01
    times = collect(0.0:30.0:300.0)
    cellid(c, l) = c + (l - 1) * columns

    function build(n)
        solid =
            SolidComponent(:solid, ρ = 500.0, c = (1000.0, 1.0), k = (0.1, 2e-4), ε = 0.9)
        z = [p[1] for p in stretched_mesh(L, n, 1.05).positions]
        heated =
            RadiativeFluxBC(3e4) +
            RadiativeBC(T_inf = 300.0) +
            ConvectiveBC(h = 10.0, T_inf = 300.0)
        return PyrolysisProblem(
            mesh = box_mesh(collect(0.0:1.0:columns), z),
            material = Material(name = :VHC07, components = (solid,), reactions = ()),
            bc_set = BoundaryConditionSet(thermal = (top = heated, bottom = AdiabaticBC())),
            T_initial = x -> 300.0,
            ξ_initial = [x -> 500.0],
            tspan = (0.0, times[end]),
            output_times = times,
        )
    end

    # The line of the box's node heights, with the box's conditions, material
    # and start; the box is solved first.
    function solve_fn(box; kwargs...)
        line = PyrolysisProblem(
            mesh = line_mesh(sort(unique(p[2] for p in box.mesh.positions))),
            material = box.material,
            bc_set = box.bc_set,
            T_initial = box.T_initial,
            ξ_initial = box.ξ_initial,
            tspan = box.tspan,
            dt_initial = box.dt_initial,
            output_times = box.output_times,
        )
        b = suite_solve(box; kwargs...)
        l = suite_solve(line; kwargs...)
        return (;
            retcode = l.retcode == :Success ? b.retcode : l.retcode,
            box = b,
            line = l,
        )
    end

    # The largest |T_box − T_line| over the cells at each output time, and
    # the largest spread across the columns.
    function differences(r)
        b, l = r.box, r.line
        snapshot_times(b) == l.t ||
            error("the box's snapshots are not at the line's saved times")
        n = size(l.T, 1)
        ΔT = zeros(length(l.t))
        spread = 0.0
        for k in eachindex(l.t)
            T = snapshot(b, k).T
            for j = 1:n, c = 1:columns
                ΔT[k] = max(ΔT[k], abs(T[cellid(c, j)] - l.T[j, k]))
                spread = max(spread, abs(T[cellid(c, j)] - T[cellid(1, j)]))
            end
        end
        return (; ΔT, spread)
    end

    function qois(r)
        b, l = r.box, r.line
        d = differences(r)
        energy = maximum(
            abs(eb / columns - el) / abs(el) for
            (eb, el) in zip(b.extras.live_energy, l.extras.live_energy)
        )
        # Observed figures: the temperature form, then the enthalpy form (n = 20).
        step_count(name, field, seen) = (
            e = abs(getfield(b.statistics, field) - getfield(l.statistics, field));
            QoIResult(
                name = name,
                value = e,
                error = e,
                tol = 0.5,
                comment = "must be equal; observed $(seen)",
            )
        )
        return [
            step_count("accepted steps, box − line", :accepted, "103 and 153 on both"),
            step_count("rejected steps, box − line", :rejected, "2 and 3 on both"),
            QoIResult(
                name = "largest |T_box − T_line| over cells and output times",
                value = maximum(d.ΔT),
                error = maximum(d.ΔT),
                tol = 1e-8,
                comment = "K; observed 2.4e-12 and 6.1e-12 K",
            ),
            QoIResult(
                name = "largest |surface T_box − surface T_line|",
                value = maximum(abs.(b.surface_T .- l.surface_T)),
                error = maximum(abs.(b.surface_T .- l.surface_T)),
                tol = 1e-8,
                comment = "K; observed 2.3e-12 and 3.4e-12 K",
            ),
            QoIResult(
                name = "largest spread across the columns",
                value = d.spread,
                error = d.spread,
                tol = 1e-10,
                comment = "K; observed 1.1e-12 and 3.4e-12 K",
            ),
            QoIResult(
                name = "largest |box energy / 4 − line energy| / line energy",
                value = energy,
                error = energy,
                tol = 1e-12,
                comment = "live energy, every output time; observed 1.8e-15",
            ),
        ]
    end

    return VerificationCase(
        id = "V-HC-07",
        title = "a box of columns with adiabatic sides is the line",
        tags = [:heat_conduction, :radiative_bc, :two_dimensional, :reduction],
        references = ["the line's solve of the same problem (this code)"],
        build = build,
        solve_kwargs = (dt = 0.1, abstol = 1e-10, reltol = 1e-8),
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(n_cells = 20, budget_s = 2.0),  # warm: both solves and QoIs 0.05 s
        report = (
            n_cells_ladder = [20],
            qoi_curves = (:surface_T_history, :difference_history),
            note = "The reference is the line's solve of the same problem; both solves " *
                   "start with a 0.1 s step, which keeps the first error estimate clear " *
                   "of round-off.",
            curves = r -> begin
                d = differences(r)
                [
                    ReportCurve(
                        name = :surface_T_history,
                        title = "V-HC-07: surface temperature of the line and of the box",
                        xlabel = "t (s)",
                        ylabel = "T_s (K)",
                        series = [
                            CurveSeries(label = "line", x = r.line.t, y = r.line.surface_T),
                            CurveSeries(label = "box", x = r.box.t, y = r.box.surface_T),
                        ],
                    ),
                    ReportCurve(
                        name = :difference_history,
                        title = "V-HC-07: largest |T_box − T_line| over the cells",
                        xlabel = "t (s)",
                        ylabel = "|ΔT| (K)",
                        series = [
                            CurveSeries(
                                label = "largest over the cells",
                                x = r.line.t[2:end],
                                y = d.ΔT[2:end],
                            ),
                        ],
                        yscale = :log10,
                    ),
                ]
            end,
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vhc07)
