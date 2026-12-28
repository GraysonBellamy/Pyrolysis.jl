# =============================================================================
# V-CPL-07 — A shrinking section of columns is its moving line
# =============================================================================
#
# A wood 10 mm thick (ρ = 500 kg/m³, c = 1500 J/(kg·K), k = 0.15 W/(m·K),
# ε = 0.9) chars by one first-order reaction (A = 10¹⁰ 1/s, E = 150 kJ/mol,
# 300 kJ/kg released) to a quarter of its mass (ρ = 150 kg/m³,
# c = 1100 J/(kg·K), k = 0.08 W/(m·K), ε = 0.95) and gives the rest off as a
# gas that stays in its cell. It is heated on one face by 50 kW/m² while it
# reradiates and convects (h = 10 W/(m²·K)) to 300 K surroundings, every other
# face adiabatic, for 60 s, and shrinks as it chars: a volume of wood leaves
# 0.25 · 500/150 = 5/6 of it. The mesh moves with the solid. A section of two
# dimensions on which nothing varies along one axis is solved beside the
# moving line of the other, made by the same code from the same node
# coordinates: the reference is the line's solve. Every node of the section
# keeps to its column (closure = :column), and the volume balances of the cells
# with the least motion that meets them must give every column the line's motion.
#
# The line has n cells growing by 1.05 from the heated face. Members a to c
# start at 300 K with 450 kg/m³ of wood, 15 of char and 0.5 of gas:
#
#   a  a planar box of four columns 1 m wide on the line's node heights,
#      heated on top, against the planar line;
#   b  a meridian section of two unequal rings about the axis (radii 0, 0.3 and
#      0.5 m) on the line's node heights, its columns along the axis, heated on
#      top, against the planar line;
#   c  a meridian section of n rings from the axis by two rows 1 m high, its
#      columns along the radius, heated on its side, against the cylindrical
#      line on the same radii.
#
# Members d and e add a lateral shrinkage law, A/A₀ = 1 − 0.3 χ̄ with χ̄ the
# conversion of the whole body, to the sections of a and b and to the planar
# line; the columns then close up by the law's uniform stretch. They start
# reacting: 600 K at the bottom rising by 20 K per mm of height, 450 kg/m³ of
# wood falling by 10 per mm, 15 of char rising by 1 per mm, and 0.5 of gas. By
# their densities these solids fill 0.87 to 1 of a cell's volume, which setup
# warns of, on section and line alike.
#
#   d  the planar box, which shrinks towards its middle; its width and its
#      depth each take the factor (A/A₀)^½;
#   e  the meridian section, whose radii take that factor towards the axis.
#
# Section and line are solved at relative tolerances of 10⁻⁶ and 10⁻⁸, each
# from a first step of 0.1 s. The section's state holds unknowns the line's does
# not, which enter its error estimates, so each takes steps of its own and the
# two differ by the integrators' errors. Each difference is therefore bounded
# from the tolerance, at both tolerances and at every output time (every 10 s,
# under the law every 5 s): a temperature within 10³ K times the tolerance (10⁻³
# and 10⁻⁵ K), and within 10² times the tolerance (10⁻⁴ and 10⁻⁶) the position
# of the heated face over the 10 mm of the start, A/A₀ against the line's, and
# the stretch x/x₀ of every node across the columns, taken from the plane or the
# axis the section shrinks towards, against (A/A₀)^½. That the columns move as
# one does not depend on the tolerance: their temperatures agree within 10⁻¹⁰ K
# (10⁻⁹ K in member e) and the positions of their heated ends within 10⁻¹² m at
# both. The algebraic rows, which hold the motion and under the law the cross
# section, stay within their tolerances over the whole run (a scaled residual
# below 1, the solver's own test of every step). How far each difference falls
# from one tolerance to the other, and the steps of section and line, are
# reported and not asserted.

using Pyrolysis.States: area_index

function _verification_case_vcpl07(label::String)
    meridian = label in ("b", "c", "e")
    radial = label == "c"            # columns along the radius
    shrinks_laterally = label in ("d", "e")
    L = 0.01
    across =
        radial ? collect(0.0:1.0:2.0) : meridian ? [0.0, 0.3, 0.5] : collect(0.0:1.0:4.0)
    copies = length(across) - 1
    along = radial ? 1 : 2           # the axis of the columns
    origin = meridian ? 0.0 : across[end] / 2   # where the law shrinks the section to
    tolerances = (1e-6, 1e-8)
    times = collect(0.0:(shrinks_laterally ? 5.0 : 10.0):60.0)
    line_coordinates = radial ? Cylindrical() : Planar()
    # The section's cell `l` along its column `c`, its first axis fastest.
    cellid(l, c, n) = radial ? l + (c - 1) * n : c + (l - 1) * copies

    T₀(z) = shrinks_laterally ? 600.0 + 2e4 * z : 300.0
    ξ₀ =
        shrinks_laterally ? (z -> 450.0 - 1e4 * z, z -> 15.0 + 1e3 * z, z -> 0.5) :
        (z -> 450.0, z -> 15.0, z -> 0.5)
    heated() =
        RadiativeFluxBC(5e4) +
        RadiativeBC(T_inf = 300.0) +
        ConvectiveBC(h = 10.0, T_inf = 300.0)

    wood() = Material(
        name = :VCPL07,
        components = (
            SolidComponent(
                :wood,
                ρ_intrinsic = 1500.0,
                λ = 0.0,
                ρ = 500.0,
                c = 1500.0,
                k = 0.15,
                ε = 0.9,
            ),
            SolidComponent(
                :char,
                ρ_intrinsic = 1800.0,
                λ = 0.0,
                ρ = 150.0,
                c = 1100.0,
                k = 0.08,
                ε = 0.95,
            ),
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
        ),
        reactions = (
            Reaction(
                :pyrolysis,
                1 => (2, 3);
                A = 1e10,
                E = 1.5e5,
                h = -3e5,
                yields = (0.25, 0.75),
            ),
        ),
        lateral_shrinkage_law = shrinks_laterally ? (χ̄ -> 1.0 - 0.3 * χ̄) : nothing,
    )

    function build(n)
        s = [p[1] for p in stretched_mesh(L, n, 1.05).positions]
        mesh =
            radial ? box_mesh(s, across; coordinates = Cylindrical(), columns = 1) :
            box_mesh(across, s; coordinates = meridian ? Cylindrical() : Planar())
        sides =
            meridian ? (right = AdiabaticBC(),) :
            (left = AdiabaticBC(), right = AdiabaticBC())
        thermal =
            radial ? (right = heated(), bottom = AdiabaticBC(), top = AdiabaticBC()) :
            (top = heated(), bottom = AdiabaticBC(), sides...)
        return PyrolysisProblem(
            mesh = mesh,
            material = wood(),
            bc_set = BoundaryConditionSet(thermal = thermal),
            T_initial = x -> T₀(x[along]),
            ξ_initial = [x -> ξ(x[along]) for ξ in ξ₀],
            tspan = (0.0, times[end]),
            output_times = times,
        )
    end

    # The section, then the line of its node coordinates along the columns with
    # its material and start, each at both tolerances.
    function solve_fn(section; kwargs...)
        line = PyrolysisProblem(
            mesh = line_mesh(
                sort(unique(p[along] for p in section.mesh.positions));
                coordinates = line_coordinates,
            ),
            material = section.material,
            bc_set = BoundaryConditionSet(
                thermal = (top = heated(), bottom = AdiabaticBC()),
            ),
            T_initial = T₀,
            ξ_initial = collect(Function, ξ₀),
            tspan = section.tspan,
            dt_initial = section.dt_initial,
            output_times = section.output_times,
        )
        faces = radial ? (surface = :right, back = :axis) : (;)
        sections = map(tolerances) do reltol
            suite_solve(section; closure = :column, reltol, faces..., kwargs...)
        end
        lines = map(reltol -> suite_solve(line; reltol, kwargs...), tolerances)
        failed = findfirst(s -> s.retcode != :Success, (sections..., lines...))
        return (;
            retcode = failed === nothing ? :Success :
                      (sections..., lines...)[failed].retcode,
            sections,
            lines,
        )
    end

    # A/A₀ of a section at output `k`: the square of its depth's ratio on the
    # planar box. A meridian section's radii take the law and its measure, the
    # wedge angle, stays: there the ratio is that of the area the state holds.
    function area_ratio(section, k)
        if !meridian
            depth = section.extras.cross_section_area_history
            return (depth[k] / depth[1])^2
        end
        area(k) = Pyrolysis.Outputs._snapshot_state(section.snapshots, k)[area_index(
            section.definition.layout,
        )]
        return area(k) / area(1)
    end

    # The largest |T_section − T_line| over the cells at each output time, and
    # over all of them the largest spread of the temperatures across the uniform
    # direction, the largest difference of a column's heated end from the
    # line's over the initial thickness and the largest spread of those ends;
    # under the law the largest differences of A/A₀ from the line's and of a
    # node's stretch from (A/A₀)^½.
    function differences(section, line)
        snapshot_times(section) == section.t == line.t ||
            error("the section's snapshots are not at the line's saved times")
        n = size(line.T, 1)
        ends = section.columns.thickness    # a column stands on its node at rest, at 0
        area = line.extras.cross_section_area_history
        x₀ = section.problem.mesh.positions
        ΔT = zeros(length(line.t))
        spread, top, ends_spread, ratio, stretch = 0.0, 0.0, 0.0, 0.0, 0.0
        for k in eachindex(line.t)
            (; T, x) = snapshot(section, k)
            for l = 1:n, c = 1:copies
                ΔT[k] = max(ΔT[k], abs(T[cellid(l, c, n)] - line.T[l, k]))
                spread = max(spread, abs(T[cellid(l, c, n)] - T[cellid(l, 1, n)]))
            end
            z = view(ends, :, k)
            top = max(top, maximum(abs, z .- line.extras.thickness_history[k]) / L)
            ends_spread = max(ends_spread, maximum(z) - minimum(z))
            shrinks_laterally || continue
            a = area_ratio(section, k)
            ratio = max(ratio, abs(a - area[k] / area[1]))
            for (p, p₀) in zip(x, x₀)
                p₀[1] == origin && continue
                stretch = max(stretch, abs((p[1] - origin) / (p₀[1] - origin) - sqrt(a)))
            end
        end
        return (; ΔT, T = maximum(ΔT), spread, top, ends_spread, ratio, stretch)
    end

    heated_end = radial ? "outer radius" : "top"
    uniform = radial ? "the two rows" : meridian ? "the two rings" : "the four columns"

    # The bound on the spread of the temperatures across the uniform direction [K],
    # which is round-off. Twelve solves of member e gave 3.98e-12, 6.82e-12, 1.09e-11,
    # 1.33e-11, 1.42e-11, 1.66e-11, 1.84e-11, 3.27e-11, 3.27e-11, 3.30e-11, 9.21e-11
    # and 1.03e-10 K, in no order of the tolerance or the energy form.
    spread_bound = label == "e" ? 1e-9 : 1e-10

    # Observed figures (n = 20), at the first tolerance and at the second: the
    # temperature form, then the enthalpy form; the steps, the section's against
    # the line's.
    observed = Dict(
        "a" => (;
            T = ("1.7e-5 and 4.3e-6 K", "5.9e-7 and 1.4e-6 K"),
            top = ("7.5e-10 and 3.5e-10", "1.0e-10 and 9.4e-11"),
            spread = ("1.3e-11 and 9.9e-12 K", "8.2e-12 and 1.4e-11 K"),
            ends_spread = ("3.3e-17 and 4.3e-17 m", "3.5e-17 and 3.5e-17 m"),
            residual = ("0.005 and 0.001", "0.017 and 0.0069"),
            falls = (T = "30 and 3", top = "7.1 and 3.8"),
            accepted = (
                "115 against 113 and 122 against 123",
                "238 against 270 and 262 against 293",
            ),
            rejected = (
                "10 against 7 and 12 against 12",
                "23 against 25 and 24 against 26",
            ),
        ),
        "b" => (;
            T = ("1.7e-5 and 6.5e-6 K", "1.2e-6 and 1.3e-6 K"),
            top = ("5.0e-10 and 1.1e-10", "1.2e-10 and 1.1e-10"),
            spread = ("1.9e-12 and 5.5e-12 K", "1.0e-12 and 1.4e-12 K"),
            ends_spread = ("2.4e-17 and 1.9e-17 m", "3.5e-18 and 1.0e-17 m"),
            residual = ("0.0043 and 0.00093", "0.019 and 0.0057"),
            falls = (T = "14 and 5.1", top = "4.3 and 1.1"),
            accepted = (
                "115 against 113 and 120 against 123",
                "235 against 270 and 260 against 293",
            ),
            rejected = (
                "11 against 7 and 13 against 12",
                "20 against 25 and 24 against 26",
            ),
        ),
        "c" => (;
            T = ("7.7e-6 and 8.2e-6 K", "1.4e-6 and 4.9e-7 K"),
            top = ("2.2e-10 and 3.2e-10", "6.2e-11 and 1.5e-11"),
            spread = ("1.6e-12 and 1.4e-12 K", "1.0e-12 and 8.0e-13 K"),
            ends_spread = ("8.7e-18 and 1.0e-17 m", "6.9e-18 and 6.9e-18 m"),
            residual = ("0.0057 and 0.0011", "0.017 and 0.009"),
            falls = (T = "5.3 and 17", top = "3.5 and 22"),
            accepted = (
                "134 against 147 and 148 against 150",
                "312 against 359 and 336 against 372",
            ),
            rejected = (
                "11 against 14 and 18 against 14",
                "31 against 26 and 32 against 25",
            ),
        ),
        "d" => (;
            T = ("6.2e-5 and 1.2e-4 K", "1.6e-6 and 1.3e-6 K"),
            top = ("4.1e-9 and 7.5e-9", "1.1e-10 and 8.5e-11"),
            ratio = ("6.3e-9 and 1.2e-8", "1.7e-10 and 1.3e-10"),
            stretch = ("1.8e-10 and 1.8e-10", "4.9e-12 and 3.4e-12"),
            spread = ("2.5e-11 and 3.4e-11 K", "2.5e-11 and 4.7e-11 K"),
            ends_spread = ("8.0e-17 and 1.1e-16 m", "1.4e-16 and 8.7e-17 m"),
            residual = ("0.6 and 0.78", "0.51 and 0.39"),
            falls = (
                T = "39 and 91",
                top = "37 and 88",
                ratio = "38 and 90",
                stretch = "37 and 53",
            ),
            accepted = (
                "551 against 616 and 544 against 623",
                "1303 against 1528 and 1307 against 1528",
            ),
            rejected = (
                "79 against 88 and 65 against 85",
                "124 against 145 and 123 against 137",
            ),
        ),
        "e" => (;
            T = ("4.8e-5 and 6.0e-5 K", "1.5e-6 and 1.1e-6 K"),
            top = ("3.4e-9 and 4.0e-9", "1.0e-10 and 7.7e-11"),
            ratio = ("5.0e-9 and 6.2e-9", "1.5e-10 and 1.2e-10"),
            stretch = ("1.9e-10 and 1.5e-10", "4.5e-12 and 2.9e-12"),
            spread = ("1.3e-11 and 1.8e-11 K", "1.1e-11 and 9.2e-11 K"),
            ends_spread = ("1.6e-17 and 5.7e-17 m", "4.7e-17 and 1.4e-16 m"),
            residual = ("0.71 and 0.39", "0.36 and 0.3"),
            falls = (
                T = "33 and 52",
                top = "34 and 51",
                ratio = "33 and 51",
                stretch = "43 and 53",
            ),
            accepted = (
                "537 against 616 and 546 against 623",
                "1310 against 1528 and 1310 against 1528",
            ),
            rejected = (
                "68 against 88 and 77 against 85",
                "138 against 145 and 139 against 137",
            ),
        ),
    )[label]

    function qois(r)
        d = map(differences, r.sections, r.lines)
        out = QoIResult[]
        for (i, reltol) in enumerate(tolerances)
            at = "reltol $reltol"
            bounded(name, e, tol, field) = push!(
                out,
                QoIResult(
                    name = "$name, $at",
                    value = e,
                    error = e,
                    tol = tol,
                    comment = "observed $(getfield(observed, field)[i])",
                ),
            )
            bounded(
                "largest |T_section − T_line| over cells and output times",
                d[i].T,
                1e3 * reltol,
                :T,
            )
            bounded(
                "largest |$heated_end − the line's| / initial thickness",
                d[i].top,
                1e2 * reltol,
                :top,
            )
            if shrinks_laterally
                bounded("largest |A/A₀ − the line's|", d[i].ratio, 1e2 * reltol, :ratio)
                bounded(
                    "largest |x/x₀ − (A/A₀)^½| of a node across the columns",
                    d[i].stretch,
                    1e2 * reltol,
                    :stretch,
                )
            end
            bounded(
                "largest spread of the temperatures across $uniform",
                d[i].spread,
                spread_bound,
                :spread,
            )
            bounded(
                "largest spread of the $heated_end across $uniform",
                d[i].ends_spread,
                1e-12,
                :ends_spread,
            )
            bounded(
                "largest scaled constraint residual of the section's run",
                r.sections[i].statistics.largest_constraint_residual,
                1.0,
                :residual,
            )
        end
        falls = (; T = "temperature", top = heated_end)
        shrinks_laterally && (falls = (; falls..., ratio = "A/A₀", stretch = "stretch"))
        for (field, name) in pairs(falls)
            fall = getfield(d[1], field) / getfield(d[2], field)
            push!(
                out,
                QoIResult(
                    name = "fall of the $name difference, reltol 1.0e-6 over 1.0e-8",
                    value = fall,
                    error = fall,
                    tol = Inf,
                    comment = "times; observed $(getfield(observed.falls, field)); " *
                              "reported, not asserted",
                ),
            )
        end
        for (i, reltol) in enumerate(tolerances), count in (:accepted, :rejected)
            section, line =
                (Float64(getfield(s[i].statistics, count)) for s in (r.sections, r.lines))
            push!(
                out,
                QoIResult(
                    name = "$count steps, section against line, reltol $reltol",
                    value = section,
                    exact = line,
                    error = abs(section - line),
                    tol = Inf,
                    comment = "observed $(getfield(observed, count)[i]); " *
                              "reported, not asserted",
                ),
            )
        end
        return out
    end

    return VerificationCase(
        id = "V-CPL-07$(label)",
        title = Dict(
            "a" => "a shrinking planar box of columns is its moving line",
            "b" => "a shrinking meridian section of axial columns is the planar moving line",
            "c" => "a shrinking meridian section of radial columns is the cylindrical moving line",
            "d" => "a planar box under a lateral shrinkage law is its moving line",
            "e" => "a meridian section under a lateral shrinkage law is its moving line",
        )[label],
        tags = [:ale, :volume_change, :two_dimensional, :reduction],
        references = ["the line's solve of the same problem (this code)"],
        build = build,
        solve_kwargs = (dt = 0.1, use_ale = true),
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(n_cells = 20, budget_s = shrinks_laterally ? 15.0 : 5.0),
        report = (
            n_cells_ladder = [20],
            resolution = "cells along the line",
            qoi_curves = (:surface_position_history, :difference_history),
            note = "The reference is the line's solve of the same problem. Section and " *
                   "line are each solved at relative tolerances of 1e-6 and 1e-8 from a " *
                   "first step of 0.1 s, the section under closure = :column.",
            curves = r -> [
                ReportCurve(
                    name = :surface_position_history,
                    title = "V-CPL-07$(label): $heated_end of the line and of the section",
                    xlabel = "t (s)",
                    ylabel = radial ? "R (m)" : "z_top (m)",
                    series = [
                        CurveSeries(label = name, x = s.t, y = s.extras.thickness_history) for (name, s) in
                        (("line", r.lines[end]), ("section", r.sections[end]))
                    ],
                ),
                ReportCurve(
                    name = :difference_history,
                    title = "V-CPL-07$(label): largest |T_section − T_line| over the cells",
                    xlabel = "t (s)",
                    ylabel = "|ΔT| (K)",
                    series = [
                        CurveSeries(
                            label = "reltol $reltol",
                            x = line.t[2:end],
                            y = differences(section, line).ΔT[2:end],
                        ) for
                        (reltol, section, line) in zip(tolerances, r.sections, r.lines)
                    ],
                    yscale = :log10,
                ),
            ],
        ),
    )
end

for label in ("a", "b", "c", "d", "e")
    push!(VERIFICATION_CASE_BUILDERS, () -> _verification_case_vcpl07(label))
end
