# =============================================================================
# V-HC-11f — A ring-oriented annulus of a reacting per-axis material against
# the cylindrical line
# =============================================================================
#
# A wood (ρ = 500 kg/m³, c = 1500 J/(kg·K), k = (0.35, 0.15, 0.13) W/(m·K)
# along its longitudinal, radial and tangential axes) chars to a char
# (ρ = 150, c = 1100, k = (0.10, 0.07, 0.05)) by one first-order reaction
# with no gas (A = 10⁴ 1/s, E = 80 kJ/mol, h = 300 kJ/kg, endothermic). It
# fills the annulus r_i = 0.2 r_o ≤ r ≤ r_o = 0.02 m, 1 m deep, on the polar
# mesh annulus_mesh(r, 6n): n rings of 6n quadrilaterals, the radial nodes by
# V-HC-09's rule, which at r_i = 0.2 r_o makes them uniform. Its grain runs
# along the cylinder's axis and its rings about the centre
# (rings_about((0, 0))): the conductivity is k_R r̂r̂ᵀ + k_T θ̂θ̂ᵀ in the plane,
# with k_R ≠ k_T in both components, so a tangential conductance taken where
# a radial one is due would show. The outer circle is heated by a hot gas
# (ConvectiveBC, h = 25 W/(m²·K), T∞ = 700 K), the inner circle adiabatic
# (no condition), from a uniform 300 K of wood to t_end = 800 s: the wood
# chars inward from the outer circle (on the line of 64 cells the outer
# cell's conversion is 0.634, the cell at r_o/2's 0.075 and the inner's
# 0.032 at t_end), and the outer ring's conversion is partial (a QoI holds it
# inside (0.2, 0.9)), so the oriented kernels mix two components of different
# anisotropy along a turning frame through a reaction.
#
# The reference is the package's cylindrical line on the same n + 1 radial
# nodes (line_mesh(r; coordinates = Cylindrical(), material_axis = 2)): the
# line conducts along the material's second axis, the radial one, which is
# what the rings conduct along r. Compared at 200, 400 and 800 s: the largest
# difference of a ring's mean temperature from the line's cell, the largest
# spread within a ring (below 10⁻¹⁰ K: the full ring under rings about its
# centre keeps the solution axisymmetric) and the step counts (equal). As in
# V-HC-09f, a polar cell's centre is its planar centroid, where the line takes
# the cell's midpoint, so the annulus is not the line's scheme at any n_θ;
# under joint refinement (n rings of 6n cells, n line cells) their difference
# falls at order 2, every pair of rungs within 0.1 of it. Under the uniform
# frame grain_along(3; radial = 1), whose axes do not follow the rings, the
# difference does not fall with refinement (7.29, 8.19 and 8.41 K on 8, 16
# and 32 rings).
#
# 8 rings is the CI rung, held to tolerances; the CI spot check is the rate
# from 16 to 32 rings.

# The radial nodes: V-HC-09's rule, which at r_i = 0.2 r_o gives n uniform
# rings.
_vhc11f_radii(r_i, r_o, n) = collect(range(r_i, r_o; length = n + 1))

# The rings of an annulus of n rings and 6n cells, the radial index fastest:
# ring l holds the cells l, l + n, l + 2n, …
_vhc11f_rings(n_cells) = isqrt(n_cells ÷ 6)
_vhc11f_ring(n, l) = l:n:(6*n*n)

_vhc11f_material() = Material(
    name = :VHC11f,
    components = (
        SolidComponent(:wood, ρ = 500.0, c = 1500.0, k = PerAxis(0.35, 0.15, 0.13)),
        SolidComponent(:char, ρ = 150.0, c = 1100.0, k = PerAxis(0.10, 0.07, 0.05)),
    ),
    reactions = (Reaction(:charring, 1 => 2; A = 1e4, E = 8e4, h = 3e5),),
)

function _verification_case_vhc11f()
    r_o = 0.02
    r_i = 0.2 * r_o
    t_end = 800.0
    times = [0.0, t_end / 4, t_end / 2, t_end]
    heated = ConvectiveBC(h = 25.0, T_inf = 700.0)
    ρ_wood = 500.0

    build(n) = PyrolysisProblem(
        mesh = annulus_mesh(_vhc11f_radii(r_i, r_o, n), 6n),
        material = _vhc11f_material(),
        bc_set = BoundaryConditionSet(thermal = (outer = heated,)),
        orientation = rings_about((0.0, 0.0)),
        T_initial = x -> 300.0,
        ξ_initial = [x -> ρ_wood, x -> 0.0],
        tspan = (0.0, t_end),
        output_times = times,
    )

    # The cylindrical line on the annulus's radial nodes, the first n + 1
    # nodes of its mesh (the ray θ = 0, where x = r exactly), along the
    # material's radial axis, with the annulus's material, start and times;
    # the annulus is solved first.
    function solve_fn(annulus; kwargs...)
        n = _vhc11f_rings(Pyrolysis.Meshes.n_cells(annulus.mesh.topology))
        r = [p[1] for p in annulus.mesh.positions[1:(n+1)]]
        line = PyrolysisProblem(
            mesh = line_mesh(r; coordinates = Cylindrical(), material_axis = 2),
            material = annulus.material,
            bc_set = BoundaryConditionSet(thermal = (top = heated,)),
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
    # and output times, the largest spread within a ring, and the outer
    # ring's mean conversion of wood at t_end.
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
                ring = T[_vhc11f_ring(n, j)]
                means[j, k] = mean(ring)
                ring_line = max(ring_line, abs(means[j, k] - l.T[j, k]))
                spread = max(spread, maximum(ring) - minimum(ring))
            end
        end
        ξ = snapshot(a, lastindex(l.t)).ξ
        conversion = 1 - mean(ξ[1, _vhc11f_ring(n, n)]) / ρ_wood
        return (; means, ring_line, spread, conversion)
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
                tol = 3 * 1.093,
                comment = "K; 3× observed 1.093 K (n = 8, both energy forms)",
            ),
            QoIResult(
                name = "largest spread within a ring",
                value = d.spread,
                exact = 0.0,
                error = d.spread,
                tol = 1e-10,
                comment = "K; criterion; observed 1.1e-12 and 8.0e-13 K (n = 8, temperature and enthalpy forms)",
            ),
            QoIResult(
                name = "outer ring's conversion of wood at t_end, inside (0.2, 0.9)",
                value = d.conversion,
                exact = 0.55,
                error = abs(d.conversion - 0.55),
                tol = 0.35,
                comment = "criterion: the outer ring chars partly, so the run mixes the components; observed 0.4929 (n = 8, both energy forms)",
            ),
            step_count(
                "accepted steps, annulus − line",
                :accepted,
                "147 and 189 on both (n = 8, temperature and enthalpy forms)",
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
                title = "V-HC-11f: ring means of the annulus and the line's cells",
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
                title = "V-HC-11f: ring mean − line cell",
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
        id = "V-HC-11f",
        title = "ring-oriented annulus of a reacting per-axis material against the cylindrical line (transient, radial)",
        tags = [
            :heat_conduction,
            :convective_bc,
            :two_dimensional,
            :polar_mesh,
            :per_axis,
            :orientation,
            :pyrolysis,
            :reduction,
        ],
        references = [
            "the cylindrical line's solve on the same radial nodes along the material's radial axis (this code)",
        ],
        build = build,
        solve_kwargs = (dt = 0.1, reltol = 1e-9),
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(
            n_cells = 8,
            # warm CI rung and QoIs 1.3 and 1.4 s; with the spot check 57.8 and
            # 79.7 s (temperature, enthalpy form), the 16- and 32-ring solves
            # compiling
            budget_s = 80.0,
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
                   "nodes, along the material's radial axis. A polar cell's centre is " *
                   "the planar centroid of its trapezoid, where the line takes the " *
                   "cell's midpoint: the annulus is not the line's scheme at any n_θ, " *
                   "and under joint refinement (n rings of 6n cells against n line " *
                   "cells) their difference falls at order 2.",
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vhc11f)
