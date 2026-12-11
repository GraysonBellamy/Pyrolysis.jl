# =============================================================================
# V-HC-09 — An isotropic annulus on a polar mesh
# =============================================================================
#
# A conductor (k = 0.5 W/(m·K), ρ = c = 1000 in SI units: α = 5·10⁻⁷ m²/s)
# fills the annulus r_i ≤ r ≤ r_o = 0.05 m in planar coordinates, 1 m deep.
# The mesh is annulus_mesh(r, 6n): n rings of n_θ = 6n quadrilaterals whose
# sides are straight chords, so a cell's centre is the planar centroid of its
# trapezoid and the mesh's area falls short of the annulus's by the relative
# (n_θ/2) sin(2π/n_θ)/π − 1. The radial nodes of every member follow one
# rule: with r_t = max(r_i, 0.2 r_o), the first n ÷ 4 rings are uniform in
# ln r from r_i to r_t and the others uniform from r_t to r_o; where
# r_i ≥ 0.2 r_o all n rings are uniform. A small hole's term in the field
# varies on the scale of the hole, the rest on the scale of r_o. A held
# temperature is given at each face centre (AtFace), a chord's midpoint,
# inside the circle.
#
# V-HC-09a, steady: r_i = 0.2 r_o, both circles held at the harmonic field
#
#     T = 300 + 50 ln(r/r_i)/ln(r_o/r_i) + 50 (r/r_o)² cos 2θ   [K]
#
# from a uniform 325 K, integrated to t_end = 5 (r_o − r_i)²/α. Compared at
# the cell centroids at t_end: the L² (volume-weighted) and L∞ errors, the
# steadiness max |T(t_end) − T(0.8 t_end)| (below 10⁻⁶ K), and the mesh's
# area, whose relative error is the chords' closed form within 10⁻¹².
#
# V-HC-09b to e, the insulated hole: the solid disc's field
#
#     T_disc = 300 + 50 (r/r_o)^p cos pθ
#
# held on the outer circle, the inner circle insulated (no condition), from a
# uniform 300 K to t_end = 5 (r_o − r_i)²/α:
#
#     member   p   r_i/r_o   radial nodes
#     b        1   0.05      n/4 rings uniform in ln r to 0.2 r_o
#     c        1   0.2       uniform
#     d        2   0.05      n/4 rings uniform in ln r to 0.2 r_o
#     e        2   0.2       uniform
#
# The annulus with an insulated hole has its own harmonic field,
#
#     T = 300 + 50 [(r/r_o)^p + ε (r_o/r)^p] cos pθ / (1 + ε),   ε = (r_i/r_o)^(2p),
#
# against which the L² and L∞ errors and the steadiness are compared as in a.
# What the insulated hole leaves against the solid disc is the difference of
# the two fields,
#
#     T − T_disc = 50 ε [(r_o/r)^p − (r/r_o)^p] cos pθ / (1 + ε),
#
# largest on the hole's circle (about (r_i/r_o)^p of the amplitude), where no
# cell centre lies, and at r_o/2 equal to 50 ε (2^p − 2^(−p))/(1 + ε). The
# hole's error, the largest |T − T_disc| over the first ring's cells and over
# the ring nearest r_o/2, is compared with this closed form at the ring's
# centre radius: they agree within the scheme's error. The mode p = 1, a
# uniform gradient across the pith, is the one an insulated hole represents
# worst.
#
# V-HC-09f, the annulus against the line: r_i = 0.2 r_o (uniform nodes), the
# inner circle adiabatic, the outer convective (h = 50 W/(m²·K), T∞ = 300 K),
# from a uniform 400 K to Fo = α t/(r_o − r_i)² = 0.2 (640 s), the first
# step 0.1 s. The reference is the package's cylindrical line on the same
# n + 1 radial nodes, solved after the annulus. Compared at 160, 320 and
# 640 s: the largest difference of a ring's mean temperature from the line's
# cell, the largest spread within a ring (below 10⁻¹⁰ K: the full ring keeps
# the solution axisymmetric) and the step counts (equal). A polar cell's
# centre is its planar centroid, at the volume centroid in r times
# cos(π/n_θ), where the line takes the cell's midpoint, so the annulus is not
# the line's scheme at any n_θ: at a fixed number of rings their difference
# stops falling as n_θ grows. Both are second-order schemes for one problem,
# and under joint refinement (n rings of 6n cells, n line cells) their
# difference falls at order 2.
#
# The expected order is 2, in L² and in the maximum norm, from 16 rings on
# (V-HC-09f from 8 on); 8 rings is the CI rung, held to tolerances. The
# maximum-norm rate of V-HC-09b reaches the band between 32 and 64 rings:
# its largest error sits in the ring beside the small hole, 0.41 of the
# hole's radius wide at 16 rings.

# The radial nodes of every member: the rule of the header.
function _vhc09_radii(r_i, r_o, n)
    r_t = max(r_i, 0.2 * r_o)
    r_t == r_i && return collect(range(r_i, r_o; length = n + 1))
    m = n ÷ 4
    inner = [r_i * (r_t / r_i)^(k / m) for k = 0:(m-1)]
    return vcat(inner, collect(range(r_t, r_o; length = n - m + 1)))
end

_vhc09_material() = Material(
    name = :VHC09,
    components = (SolidComponent(:solid, ρ = 1000.0, c = 1000.0, k = 0.5),),
    reactions = (),
)

_vhc09_polar(x) = (hypot(x[1], x[2]), atan(x[2], x[1]))

# The rings of an annulus of n rings and 6n cells, its radial index fastest:
# ring l holds the cells l, l + n, l + 2n, …; the first n cells are the
# sector that starts at θ = 0.
_vhc09_rings(n_cells) = isqrt(n_cells ÷ 6)
_vhc09_ring(n, l) = l:n:(6*n*n)

# One steady member: the circles' conditions `thermal`, the start `T_0`, the
# field `exact(x)` the scheme approximates; `hole = (; p, ε, disc)` for the
# insulated hole's members. `observed` holds what the CI rung measured in the
# two energy forms.
function _vhc09_steady_case(
    label,
    title;
    r_i,
    thermal,
    T_0,
    exact,
    hole = nothing,
    observed,
    budget_s,
    references,
    note = nothing,
)
    r_o, α = 0.05, 5e-7
    t_end = 5 * (r_o - r_i)^2 / α
    times = [0.0, 0.8 * t_end, t_end]
    T_exact(x, t) = exact(x)

    build(n) = PyrolysisProblem(
        mesh = annulus_mesh(_vhc09_radii(r_i, r_o, n), 6n),
        material = _vhc09_material(),
        bc_set = BoundaryConditionSet(thermal = thermal),
        T_initial = x -> T_0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, t_end),
        output_times = times,
    )

    function final_error(sol)
        sol.t == times || error("the solve's saved times are not the output times")
        return field_error(sol, lastindex(times), T_exact)
    end

    # What the insulated hole leaves against the solid disc at radius r, at
    # θ = 0.
    hole_closed(r) = ((; p, ε) = hole; 50 * ε * ((r_o / r)^p - (r / r_o)^p) / (1 + ε))

    # The hole's error over the first ring and over the ring whose centre
    # radius is nearest r_o/2: the largest |T − T_disc| over the ring's cells,
    # and the closed form at the ring's centre radius.
    function hole_errors(sol)
        x = cell_centers(sol.problem.mesh)
        T = snapshot(sol, lastindex(times)).T
        n = _vhc09_rings(length(T))
        radius(l) = hypot(x[l]...)
        ring(l) = (
            value = maximum(abs(T[i] - hole.disc(x[i])) for i in _vhc09_ring(n, l)),
            closed = hole_closed(radius(l)),
        )
        return (first = ring(1), mid = ring(argmin(l -> abs(radius(l) - r_o / 2), 1:n)))
    end

    function qois(sol)
        e = final_error(sol)
        k = lastindex(times)
        steadiness = maximum(abs, snapshot(sol, k).T .- snapshot(sol, k - 1).T)
        out = [
            QoIResult(
                name = "L² cell-temperature error at t_end",
                value = e.L2,
                exact = 0.0,
                error = e.L2,
                tol = 3 * observed.L2,
                comment = "3× observed $(observed.L2) K (n = 8, both energy forms)",
            ),
            QoIResult(
                name = "L∞ cell-temperature error at t_end",
                value = e.Linf,
                exact = 0.0,
                error = e.Linf,
                tol = 3 * observed.Linf,
                comment = "3× observed $(observed.Linf) K (n = 8, both energy forms)",
            ),
            QoIResult(
                name = "steadiness, max |T(t_end) − T(0.8 t_end)|",
                value = steadiness,
                exact = 0.0,
                error = steadiness,
                tol = 1e-6,
                comment = "K; criterion; observed $(observed.steadiness) K (n = 8, temperature and inventory forms)",
            ),
        ]
        if hole === nothing
            n_θ = 6 * _vhc09_rings(Pyrolysis.Meshes.n_cells(sol.problem.mesh.topology))
            area = sum(cell_volumes(sol.problem.mesh)) / (π * (r_o^2 - r_i^2)) - 1
            chord = (n_θ / 2) * sin(2π / n_θ) / π - 1
            push!(
                out,
                QoIResult(
                    name = "mesh area's relative error against the chords' (n_θ/2) sin(2π/n_θ)/π − 1",
                    value = area,
                    exact = chord,
                    error = abs(area - chord),
                    tol = 1e-12,
                    comment = "criterion; observed $(observed.area) (n = 8, both energy forms)",
                ),
            )
        else
            h = hole_errors(sol)
            for (where, q, seen) in (
                ("the first ring", h.first, observed.hole_first),
                ("the ring nearest r_o/2", h.mid, observed.hole_mid),
            )
                push!(
                    out,
                    QoIResult(
                        name = "hole's error, max |T − T_disc| over $(where), against the closed form at its centre radius",
                        value = q.value,
                        exact = q.closed,
                        error = abs(q.value - q.closed),
                        tol = 3 * seen,
                        comment = "K; 3× observed $(seen) K (n = 8, both energy forms)",
                    ),
                )
            end
        end
        return out
    end

    # The first sector's cells, from the inner circle out, against the field
    # along the ray through their centroids.
    function radial_curves(sol)
        x = cell_centers(sol.problem.mesh)
        T = snapshot(sol, lastindex(times)).T
        n = _vhc09_rings(length(T))
        r = [hypot(x[l]...) for l = 1:n]
        θ = atan(x[1][2], x[1][1])
        along(f) = ρ -> f((ρ * cos(θ), ρ * sin(θ)))
        curves = [
            ReportCurve(
                name = :radial_profile,
                title = "V-HC-09$(label): temperature along the first sector at t_end",
                xlabel = "r (m)",
                ylabel = "T (K)",
                series = [
                    CurveSeries(
                        label = "cells of the sector at θ = π/n_θ",
                        x = r,
                        y = T[1:n],
                        exact = along(exact),
                    ),
                ],
            ),
        ]
        if hole !== nothing
            push!(
                curves,
                ReportCurve(
                    name = :hole_error,
                    title = "V-HC-09$(label): the hole's error T − T_disc along the first sector",
                    xlabel = "r (m)",
                    ylabel = "T − T_disc (K)",
                    series = [
                        CurveSeries(
                            label = "cells of the sector at θ = π/n_θ",
                            x = r,
                            y = [T[l] - hole.disc(x[l]) for l = 1:n],
                            exact = ρ -> hole_closed(ρ) * cos(hole.p * θ),
                        ),
                    ],
                ),
            )
        end
        return curves
    end

    return VerificationCase(
        id = "V-HC-09$(label)",
        title = title,
        tags = [:heat_conduction, :two_dimensional, :polar_mesh, :steady],
        references = references,
        build = build,
        solve_kwargs = (reltol = 1e-8,),
        qois = qois,
        ci = CIConfig(
            n_cells = 8,
            budget_s = budget_s,
            convergence = ConvergenceSpec(
                n_cells = [16, 32],
                error_fn = sol -> final_error(sol).L2,
                expected_order = 2.0,
                min_order = 1.9,
                max_order = 2.1,
                min_mean_order = 1.9,
                solve_kwargs = (reltol = 1e-8,),
            ),
        ),
        report = merge(
            (
                n_cells_ladder = [8, 16, 32, 64],
                resolution = "rings (the annulus has n rings of 6n cells)",
                qoi_curves = hole === nothing ? (:radial_profile,) :
                             (:radial_profile, :hole_error),
                curves = radial_curves,
                error_norms = sol -> (e = final_error(sol); (L2 = e.L2, Linf = e.Linf)),
            ),
            note === nothing ? (;) : (; note),
        ),
    )
end

function _verification_case_vhc09a()
    r_o = 0.05
    r_i = 0.2 * r_o
    exact(x) = (
        (r, θ) = _vhc09_polar(x);
        300 + 50 * log(r / r_i) / log(r_o / r_i) + 50 * (r / r_o)^2 * cos(2θ)
    )
    held = DirichletThermalBC(AtFace((x, t) -> exact(x)))
    return _vhc09_steady_case(
        "a",
        "annulus on a polar mesh, both circles held at a harmonic field (steady)";
        r_i,
        thermal = (inner = held, outer = held),
        T_0 = 325.0,
        exact,
        observed = (
            L2 = 0.3460,
            Linf = 0.8691,
            steadiness = "1.1e-13 and 1.1e-13",
            area = "2.2e-16",
        ),
        # warm CI rung and QoIs 0.7-0.8 s; with the spot checks 27.9 and 31.4 s
        # (temperature, inventory form), the 16- and 32-ring solves compiling
        budget_s = 32.0,
        references = ["ln r and r² cos 2θ are harmonic: the steady field is a closed form"],
    )
end

function _vhc09_hole_case(label, p, frac, observed)
    r_o = 0.05
    r_i = frac * r_o
    ε = frac^(2p)
    disc(x) = ((r, θ) = _vhc09_polar(x); 300 + 50 * (r / r_o)^p * cos(p * θ))
    holed(x) = (
        (r, θ) = _vhc09_polar(x);
        300 + 50 * ((r / r_o)^p + ε * (r_o / r)^p) * cos(p * θ) / (1 + ε)
    )
    return _vhc09_steady_case(
        label,
        "annulus on a polar mesh, an insulated hole in the disc's field, p = $(p), r_i = $(frac) r_o";
        r_i,
        thermal = (outer = DirichletThermalBC(AtFace((x, t) -> disc(x))),),
        T_0 = 300.0,
        exact = holed,
        hole = (; p, ε, disc),
        observed,
        # warm CI rung and QoIs 0.2-0.9 s; with the spot checks 23.8 and 31.6 s
        # for b (temperature, inventory form), the 16- and 32-ring solves
        # compiling, 8.7-18.5 s for c to e
        budget_s = 32.0,
        references = [
            "the insulated hole's steady field, mode p of Laplace's equation in the annulus (closed form)",
        ],
        note = "The hole's error is the solution against the solid disc's field: " *
               "the insulated hole's field less the disc's, " *
               "50 ε ((r_o/r)^p − (r/r_o)^p) cos pθ/(1 + ε), ε = (r_i/r_o)^(2p), " *
               "largest on the hole's circle, where no cell centre lies. It is " *
               "reported over the first ring's cells and over the ring nearest " *
               "r_o/2, beside the closed form at the ring's centre radius.",
    )
end

function _verification_case_vhc09f()
    r_o = 0.05
    r_i = 0.2 * r_o
    α = 5e-7
    t_end = 0.2 * (r_o - r_i)^2 / α
    times = [0.0, t_end / 4, t_end / 2, t_end]
    cooled = ConvectiveBC(h = 50.0, T_inf = 300.0)

    build(n) = PyrolysisProblem(
        mesh = annulus_mesh(_vhc09_radii(r_i, r_o, n), 6n),
        material = _vhc09_material(),
        bc_set = BoundaryConditionSet(thermal = (outer = cooled,)),
        T_initial = x -> 400.0,
        ξ_initial = [x -> 1000.0],
        tspan = (0.0, t_end),
        output_times = times,
    )

    # The cylindrical line on the annulus's radial nodes, which are the first
    # n + 1 nodes of its mesh (the ray θ = 0, where x = r exactly), with the
    # annulus's material, start and times; the annulus is solved first.
    function solve_fn(annulus; kwargs...)
        n = _vhc09_rings(Pyrolysis.Meshes.n_cells(annulus.mesh.topology))
        r = [p[1] for p in annulus.mesh.positions[1:(n+1)]]
        line = PyrolysisProblem(
            mesh = line_mesh(r; coordinates = Cylindrical()),
            material = annulus.material,
            bc_set = BoundaryConditionSet(thermal = (top = cooled,)),
            T_initial = annulus.T_initial,
            ξ_initial = annulus.ξ_initial,
            tspan = annulus.tspan,
            dt_initial = annulus.dt_initial,
            output_times = annulus.output_times,
        )
        a = suite_solve(annulus; kwargs...)
        l = suite_solve(line; kwargs...)
        return (;
            retcode = l.retcode == :Success ? a.retcode : l.retcode,
            annulus = a,
            line = l,
        )
    end

    # Ring means [ring, time], the largest |ring mean − line cell| over rings
    # and output times, and the largest spread within a ring.
    function differences(res)
        a, l = res.annulus, res.line
        snapshot_times(a) == l.t ||
            error("the annulus's snapshots are not at the line's saved times")
        n = size(l.T, 1)
        means = zeros(n, length(l.t))
        ring_line, spread = 0.0, 0.0
        for k in eachindex(l.t)
            T = snapshot(a, k).T
            for j = 1:n
                ring = T[_vhc09_ring(n, j)]
                means[j, k] = mean(ring)
                ring_line = max(ring_line, abs(means[j, k] - l.T[j, k]))
                spread = max(spread, maximum(ring) - minimum(ring))
            end
        end
        return (; means, ring_line, spread)
    end

    function qois(res)
        a, l = res.annulus, res.line
        d = differences(res)
        step_count(name, field, seen) = (
            e = abs(getfield(a.statistics, field) - getfield(l.statistics, field));
            QoIResult(
                name = name,
                value = e,
                error = e,
                tol = 0.5,
                comment = "must be equal; observed $(seen)",
            )
        )
        return [
            QoIResult(
                name = "ring–line difference, max |ring mean − line cell| over rings and output times",
                value = d.ring_line,
                exact = 0.0,
                error = d.ring_line,
                tol = 3 * 0.2632,
                comment = "K; 3× observed 0.2632 K (n = 8, both energy forms)",
            ),
            QoIResult(
                name = "largest spread within a ring",
                value = d.spread,
                exact = 0.0,
                error = d.spread,
                tol = 1e-10,
                comment = "K; criterion; observed 7.4e-13 and 5.1e-13 K (n = 8, temperature and inventory forms)",
            ),
            step_count(
                "accepted steps, annulus − line",
                :accepted,
                "56 and 72 on both (n = 8, temperature and inventory forms)",
            ),
            step_count(
                "rejected steps, annulus − line",
                :rejected,
                "0 on both (n = 8, both energy forms)",
            ),
        ]
    end

    function curves(res)
        a, l = res.annulus, res.line
        d = differences(res)
        x = cell_centers(a.problem.mesh)
        n = size(l.T, 1)
        r_ring = [hypot(x[j]...) for j = 1:n]
        r_line = cell_centers(l.problem.mesh)
        return [
            ReportCurve(
                name = :ring_means,
                title = "V-HC-09f: ring means of the annulus and the line's cells",
                xlabel = "r (m)",
                ylabel = "T (K)",
                series = vcat(
                    [
                        CurveSeries(
                            label = "annulus, t = $(Int(round(l.t[k]))) s",
                            x = r_ring,
                            y = d.means[:, k],
                        ) for k = 2:length(l.t)
                    ],
                    [
                        CurveSeries(
                            label = "line, t = $(Int(round(l.t[k]))) s",
                            x = r_line,
                            y = l.T[:, k],
                        ) for k = 2:length(l.t)
                    ],
                ),
            ),
            ReportCurve(
                name = :ring_line_difference,
                title = "V-HC-09f: ring mean − line cell",
                xlabel = "r (m)",
                ylabel = "ΔT (K)",
                series = [
                    CurveSeries(
                        label = "t = $(Int(round(l.t[k]))) s",
                        x = r_line,
                        y = d.means[:, k] .- l.T[:, k],
                    ) for k = 2:length(l.t)
                ],
            ),
        ]
    end

    return VerificationCase(
        id = "V-HC-09f",
        title = "annulus on a polar mesh against the cylindrical line (transient, radial)",
        tags = [
            :heat_conduction,
            :convective_bc,
            :two_dimensional,
            :polar_mesh,
            :reduction,
        ],
        references = ["the cylindrical line's solve on the same radial nodes (this code)"],
        build = build,
        solve_kwargs = (dt = 0.1, reltol = 1e-9),
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(
            n_cells = 8,
            # warm CI rung and QoIs 0.5 s; with the spot checks 20.2 and 23.3 s
            # (temperature, inventory form), the 16- and 32-ring solves compiling
            budget_s = 24.0,
            convergence = ConvergenceSpec(
                n_cells = [16, 32],
                error_fn = res -> differences(res).ring_line,
                expected_order = 2.0,
                min_order = 1.9,
                max_order = 2.1,
                min_mean_order = 1.9,
                solve_kwargs = (dt = 0.1, reltol = 1e-9),
            ),
        ),
        report = (
            n_cells_ladder = [8, 16, 32, 64],
            resolution = "rings (the annulus has n rings of 6n cells)",
            qoi_curves = (:ring_means, :ring_line_difference),
            curves = curves,
            # The spread within a ring is a QoI on every rung, not an error
            # norm to fit an order to.
            error_norms = res -> (ring_line = differences(res).ring_line,),
            note = "The reference is the package's cylindrical line on the same radial " *
                   "nodes. A polar cell's centre is the planar centroid of its " *
                   "trapezoid, at the volume centroid in r times cos(π/n_θ), where the " *
                   "line takes the cell's midpoint: the annulus is not the line's scheme " *
                   "at any n_θ, and at a fixed number of rings their difference stops " *
                   "falling as n_θ grows. Both are second-order schemes for the same " *
                   "problem, so under joint refinement (n rings of 6n cells against n " *
                   "line cells) their difference falls at order 2.",
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vhc09a)
for (label, p, frac, observed) in (
    # The errors at n = 8 [K], equal to seven digits in the two energy forms.
    (
        "b",
        1,
        0.05,
        (
            L2 = 2.739e-2,
            Linf = 0.2915,
            steadiness = "9.7e-13 and 1.1e-13",
            hole_first = 0.2881,
            hole_mid = 2.338e-2,
        ),
    ),
    (
        "c",
        1,
        0.2,
        (
            L2 = 4.146e-2,
            Linf = 0.1354,
            steadiness = "7.8e-12 and 2.8e-13",
            hole_first = 0.1201,
            hole_mid = 7.993e-2,
        ),
    ),
    (
        "d",
        2,
        0.05,
        (
            L2 = 9.063e-2,
            Linf = 0.1863,
            steadiness = "5.7e-13 and 5.7e-14",
            hole_first = 5.098e-2,
            hole_mid = 7.644e-2,
        ),
    ),
    (
        "e",
        2,
        0.2,
        (
            L2 = 4.400e-2,
            Linf = 0.1035,
            steadiness = "8.5e-13 and 5.7e-14",
            hole_first = 7.020e-2,
            hole_mid = 2.190e-2,
        ),
    ),
)
    push!(VERIFICATION_CASE_BUILDERS, () -> _vhc09_hole_case(label, p, frac, observed))
end
push!(VERIFICATION_CASE_BUILDERS, _verification_case_vhc09f)
