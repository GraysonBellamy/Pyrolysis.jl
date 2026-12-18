# =============================================================================
# V-HC-10 — A meridian section uniform along one axis is the line of the other
# =============================================================================
#
# The conductor of V-HC-07 (ρ = 500 kg/m³, c = 1000 + T J/(kg·K),
# k = 0.1 + 2·10⁻⁴ T W/(m·K), ε = 0.9), uniformly at 300 K, is heated on one
# face by 30 kW/m² while it reradiates and convects (h = 10 W/(m²·K)) to
# 300 K surroundings; every other face is adiabatic. An axisymmetric meridian
# section (the full turn) on which the solution does not vary along one axis
# is solved beside the line of the other axis, made by the same code from the
# same node coordinates to the last bit: the reference is the line's solve.
#
# Member a: a solid cylinder of radius 10 mm heated on its side, as n rings
# × 2 rows each 1 m high, against the cylindrical line on the same node
# radii, whose measure is its unit axial length. The radii are the nodes of n
# cells growing by 1.05 from the side inward. Each box cell is its line cell's
# ring over 1 m, of the line cell's volume, its radial faces of the line's
# face areas; the faces between the rows and at the ends carry no heat, so
# each row is the line. The box's surface is its side and its back the axis,
# read as the plain mean of the axis cells' temperatures, against the line's
# face at r = 0.
#
# Member b: a slab 10 mm thick heated on top, as 2 unequal rings about the
# axis (radii 0, 0.3 and 0.5 m) × n cells along z, against the planar line on
# the same node heights, whose measure is its unit area. The heights are the
# nodes of n cells growing by 1.05 from the top down. Ring c has top and
# bottom faces of area a_c = π (ρ_c² − ρ_{c−1}²) and cells of a_c times their
# line cell's volume, so every radial weight cancels in a temperature row and
# an extensive unknown carries a_c; the faces between the rings and the side
# carry no heat, so each ring is the line.
#
# Both solves start with a 0.1 s step and run to 300 s, the box first.
# Compared at every output time: the step counts (equal), every box cell's
# temperature against its line cell's, the surface and back temperatures
# (within 1e-8 K), the spread across the uniform direction (within 1e-10 K)
# and the box's energy against the line's times the box's measure over the
# line's, 2 for the two rows and π ρ₂² = π/4 m² for the rings (within 1e-12
# relative). The reradiation and the temperature-dependent properties make
# the rows nonlinear, so the identity is not one of a linear system. A first
# step of 0.1 s keeps the first error estimate clear of round-off: from a
# uniform start a first step of 10⁻⁴ s carries round-off into the estimate,
# the next step amplifies it to the size of the tolerance, and the two
# solves' step sequences part.

function _vhc10_case(label::String)
    axial = label == "a"
    copies = 2
    L = 0.01
    ρ = 0.5 .* [0.0, 0.6, 1.0]
    times = collect(0.0:30.0:300.0)
    heated() =
        RadiativeFluxBC(3e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)
    # Box cell of line cell `l` in copy `c`, the box's first axis fastest: a
    # row of rings in member a, a ring's cells along z in member b.
    cellid(l, c, n) = axial ? l + (c - 1) * n : c + (l - 1) * copies
    # The box's measure over the line's, and its name.
    factor = axial ? Float64(copies) : π * ρ[end]^2
    measure = axial ? "2" : "(π ρ₂²)"
    # The line's axis on the box, and the box's surface and back series.
    along = axial ? 1 : 2
    series = axial ? (surface = :right, back = :axis) : (;)

    function build(n)
        solid =
            SolidComponent(:solid, ρ = 500.0, c = (1000.0, 1.0), k = (0.1, 2e-4), ε = 0.9)
        s = [p[1] for p in stretched_mesh(L, n, 1.05).positions]
        mesh =
            axial ? box_mesh(s, collect(0.0:1.0:copies); coordinates = Cylindrical()) :
            box_mesh(ρ, s; coordinates = Cylindrical())
        thermal =
            axial ? (right = heated(), bottom = AdiabaticBC(), top = AdiabaticBC()) :
            (top = heated(), bottom = AdiabaticBC(), right = AdiabaticBC())
        return PyrolysisProblem(
            mesh = mesh,
            material = Material(name = :VHC10, components = (solid,), reactions = ()),
            bc_set = BoundaryConditionSet(thermal = thermal),
            T_initial = x -> 300.0,
            ξ_initial = [x -> 500.0],
            tspan = (0.0, times[end]),
            output_times = times,
        )
    end

    # The line of the box's node coordinates along its axis, heated on top,
    # with the box's material and start; the box is solved first.
    function solve_fn(box; kwargs...)
        line = PyrolysisProblem(
            mesh = line_mesh(
                sort(unique(p[along] for p in box.mesh.positions));
                coordinates = axial ? Cylindrical() : Planar(),
            ),
            material = box.material,
            bc_set = BoundaryConditionSet(
                thermal = (top = heated(), bottom = AdiabaticBC()),
            ),
            T_initial = box.T_initial,
            ξ_initial = box.ξ_initial,
            tspan = box.tspan,
            dt_initial = box.dt_initial,
            output_times = box.output_times,
        )
        b = suite_solve(box; series..., kwargs...)
        l = suite_solve(line; kwargs...)
        return (;
            retcode = l.retcode == :Success ? b.retcode : l.retcode,
            box = b,
            line = l,
        )
    end

    # The largest |T_box − T_line| over the cells at each output time, and
    # the largest spread across the uniform direction.
    function differences(r)
        b, l = r.box, r.line
        snapshot_times(b) == l.t ||
            error("the box's snapshots are not at the line's saved times")
        n = size(l.T, 1)
        ΔT = zeros(length(l.t))
        spread = 0.0
        for k in eachindex(l.t)
            T = snapshot(b, k).T
            for j = 1:n, c = 1:copies
                ΔT[k] = max(ΔT[k], abs(T[cellid(j, c, n)] - l.T[j, k]))
                spread = max(spread, abs(T[cellid(j, c, n)] - T[cellid(j, 1, n)]))
            end
        end
        return (; ΔT, spread)
    end

    # Observed figures: the temperature form, then the enthalpy form (n = 20).
    observed = Dict(
        "a" => (
            accepted = "111 and 160 on both",
            rejected = "2 and 3 on both",
            T = "1.5e-12 and 5.5e-12 K",
            surface = "1.0e-12 and 4.8e-12 K",
            back = "8.0e-13 and 9.1e-13 K",
            spread = "1.7e-12 and 1.7e-12 K",
            energy = "1.9e-15 and 1.9e-15",
        ),
        "b" => (
            accepted = "103 and 153 on both",
            rejected = "2 and 3 on both",
            T = "1.4e-12 and 2.3e-12 K",
            surface = "1.0e-12 and 1.7e-12 K",
            back = "4.5e-13 and 4.5e-13 K",
            spread = "8.0e-13 and 1.5e-12 K",
            energy = "1.6e-15 and 1.5e-15",
        ),
    )[label]

    function qois(r)
        b, l = r.box, r.line
        d = differences(r)
        energy = maximum(
            abs(eb / factor - el) / abs(el) for
            (eb, el) in zip(b.extras.live_energy, l.extras.live_energy)
        )
        surface = maximum(abs.(b.surface_T .- l.surface_T))
        back = maximum(abs.(b.boundary_T[b.back] .- l.boundary_T[l.back]))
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
        bounded(name, e, tol, comment) =
            QoIResult(name = name, value = e, error = e, tol = tol, comment = comment)
        return [
            step_count("accepted steps, box − line", :accepted, observed.accepted),
            step_count("rejected steps, box − line", :rejected, observed.rejected),
            bounded(
                "largest |T_box − T_line| over cells and output times",
                maximum(d.ΔT),
                1e-8,
                "observed $(observed.T)",
            ),
            bounded(
                "largest |surface T_box − surface T_line|",
                surface,
                1e-8,
                "observed $(observed.surface)",
            ),
            bounded(
                "largest |back T_box − back T_line|",
                back,
                1e-8,
                "observed $(observed.back)",
            ),
            bounded(
                "largest spread across the uniform direction",
                d.spread,
                1e-10,
                "observed $(observed.spread)",
            ),
            bounded(
                "largest |box energy / $(measure) − line energy| / line energy",
                energy,
                1e-12,
                "live energy, every output time; observed $(observed.energy)",
            ),
        ]
    end

    return VerificationCase(
        id = "V-HC-10$(label)",
        title = axial ? "a meridian section uniform along z is the cylindrical line" :
                "a meridian section uniform in r is the planar line",
        tags = [
            :heat_conduction,
            :radiative_bc,
            :two_dimensional,
            :axisymmetric,
            :reduction,
        ],
        references = ["the line's solve of the same problem (this code)"],
        build = build,
        solve_kwargs = (dt = 0.1, abstol = 1e-10, reltol = 1e-8),
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(n_cells = 20, budget_s = 2.0),  # warm: both solves and QoIs 0.02 to 0.03 s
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
                        title = "V-HC-10$(label): surface temperature of the line and of the box",
                        xlabel = "t (s)",
                        ylabel = "T_s (K)",
                        series = [
                            CurveSeries(label = "line", x = r.line.t, y = r.line.surface_T),
                            CurveSeries(label = "box", x = r.box.t, y = r.box.surface_T),
                        ],
                    ),
                    ReportCurve(
                        name = :difference_history,
                        title = "V-HC-10$(label): largest |T_box − T_line| over the cells",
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

for label in ("a", "b")
    push!(VERIFICATION_CASE_BUILDERS, () -> _vhc10_case(label))
end
