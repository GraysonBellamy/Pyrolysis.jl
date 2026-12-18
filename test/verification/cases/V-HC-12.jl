# =============================================================================
# V-HC-12 — Hollow cylinder with different radial and axial conductivities
# =============================================================================
#
# A wood-like solid (ρ = 500 kg/m³, c = 1500 J/(kg·K)) whose conductivity is
# given per material axis, k = (0.8, 0.2, 0.15) W/(m·K) along its
# longitudinal, radial and tangential axes, fills the hollow cylinder
# a = 0.01 m ≤ r ≤ b = 0.03 m, 0 ≤ z ≤ H = 0.02 m. Its grain runs along the
# cylinder's axis and its radial axis along r (grain_along(2; radial = 1)), so
# k_z = 0.8 and k_r = 0.2 W/(m·K): the axial conductivity is four times the
# radial one, and the azimuth is the tangential axis. The mesh is the
# meridian section [a, b] × [0, H] revolved over the full turn, n × n uniform
# rectangles, fixed.
#
# The inner wall r = a is held at T∞ + ΔT cos λ₁z, T∞ = 300 K, ΔT = 200 K,
# given at each face centre; the outer wall r = b convects to T∞ with
# h_r = 40 W/(m²·K) and the end z = H with h_z = 60 W/(m²·K); the end z = 0
# is a symmetry plane. With ζ₁ the first root of ζ tan ζ = h_z H/k_z = 1.5,
# λ₁ = ζ₁/H and μ₁ = λ₁ √(k_z/k_r), the steady temperature is the first term
# of the series of exact/hollow_cylinder_series.jl (weights c = (1, 0)),
#
#   T = T∞ + ΔT R₁(r) cos(λ₁ z),
#   R₁ = α₁ I₀(μ₁ r) + β₁ K₀(μ₁ r),   R₁(a) = 1,   −k_r R₁′(b) = h_r R₁(b).
#
# The inner wall's profile is that one mode, so the solution is analytic and
# every corner is compatible. The heat leaving through the outer wall is
# Θ b h_r ΔT R₁(b) sin(λ₁ H)/λ₁, through the end Θ h_z ΔT cos(λ₁ H) ∫ r R₁ dr
# over [a, b], and their sum enters through the inner wall (Θ = 2π).
#
# The solve starts from the exact field at the centroids and runs to 3000 s.
# The slowest mode of the operator decays in about 140 s (radially as a slab
# of width b − a held on one side with Bi = 4, axially as one with Bi = 1.5),
# so at 3000 s what is left of the start is the integrator's tolerance.
# Beside each solve, two Newton steps on the energy rows from the exact field
# give the discrete steady state T_ss, and the steadiness
#
#   s = ‖T(3000 s) − T_ss‖ / ‖T_ss − T_exact‖
#
# (the volume-weighted L² norm at the centroids) must stay below 10⁻³ on
# every rung. The cell temperatures are compared with the exact field at the
# centroids of the meridian section, the L² norm weighted by the cells'
# volumes of revolution, and the largest error; the heat flows through the
# outer wall, the end and the inner wall, each the mean net flux times the
# area at 3000 s, with the closed forms (relative errors). The expected
# spatial order is 2 in both norms from 16 cells a side on; 8 cells a side
# is the CI rung, held to tolerances, and the CI spot check is the L² rate
# from 16 to 32.


function _verification_case_vhc12()
    a, b, H = 0.01, 0.03, 0.02
    ρ, c = 500.0, 1500.0
    k_L, k_R, k_T = 0.8, 0.2, 0.15
    h_r, h_z = 40.0, 60.0
    T_inf, ΔT = 300.0, 200.0
    Θ = 2π
    times = [0.0, 1500.0, 2700.0, 3000.0]
    series = hollow_cylinder_series(;
        a,
        b,
        H,
        k_r = k_R,
        k_z = k_L,
        h_r,
        h_z,
        T_inf,
        ΔT,
        c = (1.0, 0.0),
    )
    exact(x) = hollow_cylinder_T(series, x[1], x[2])
    T_exact(x, t) = exact(x)
    flows = (
        outer = hollow_cylinder_outer_flow(series, Θ),
        top = hollow_cylinder_end_flow(series, Θ),
        inner = hollow_cylinder_inner_flow(series, Θ),
    )

    function build(n)
        solid = SolidComponent(:solid, ρ = ρ, c = c, k = PerAxis(k_L, k_R, k_T))
        film_r = ConvectiveBC(h = h_r, T_inf = T_inf)
        film_z = ConvectiveBC(h = h_z, T_inf = T_inf)
        held = DirichletThermalBC(AtFace((x, t) -> hollow_cylinder_inner_T(series, x[2])))
        return PyrolysisProblem(
            mesh = box_mesh(
                range(a, b; length = n + 1),
                range(0.0, H; length = n + 1);
                coordinates = Cylindrical(),
                fixed = true,
            ),
            material = Material(name = :VHC12, components = (solid,), reactions = ()),
            bc_set = BoundaryConditionSet(
                thermal = (left = held, right = film_r, top = film_z),
                symmetry = (:bottom,),
            ),
            orientation = grain_along(2; radial = 1),
            T_initial = exact,
            ξ_initial = [x -> ρ],
            tspan = (0.0, times[end]),
            output_times = times,
        )
    end

    function solve_fn(problem; kwargs...)
        sol = suite_solve(problem; kwargs...)
        prepared = setup(problem; energy_state = VERIFICATION_ENERGY_STATE)
        steady = discrete_steady_temperatures_from_start(prepared)
        return (; retcode = sol.retcode, sol, steady)
    end

    # The volume-weighted L² norm of cell values on the solve's mesh.
    function weighted(sol, d)
        V = cell_volumes(sol.problem.mesh)
        return sqrt(sum(d .^ 2 .* V) / sum(V))
    end
    T_cells(sol) = exact.(cell_centers(sol.problem.mesh))

    # The errors at the last output time, and the steadiness against the
    # discrete steady state.
    function norms(r)
        sol = r.sol
        k = lastindex(sol.t)
        e = field_error(sol, k, T_exact)
        s =
            weighted(sol, snapshot(sol, k).T .- r.steady.T) /
            weighted(sol, r.steady.T .- T_cells(sol))
        return (L2 = e.L2, Linf = e.Linf, steadiness = s)
    end

    # The heat leaving through the outer wall and the end, and entering
    # through the inner wall, at the last output time [W, full turn]: `net`
    # is the flux into the body.
    function heat_flows(sol)
        k = lastindex(sol.t)
        inflow(tag) = sol.boundary_heat_flux[tag].net[k] * sol.boundary_area[tag][k]
        return (outer = -inflow(:right), top = -inflow(:top), inner = inflow(:left))
    end

    function qois(r)
        m = norms(r)
        Q = heat_flows(r.sol)
        out = [
            QoIResult(
                name = "L² cell-temperature error at 3000 s",
                value = m.L2,
                exact = 0.0,
                error = m.L2,
                tol = 3 * 0.9687,
                comment = "3× observed 0.9687 K (n = 8, both energy forms)",
            ),
            QoIResult(
                name = "L∞ cell-temperature error at 3000 s",
                value = m.Linf,
                exact = 0.0,
                error = m.Linf,
                tol = 3 * 2.929,
                comment = "3× observed 2.929 K (n = 8, both energy forms)",
            ),
        ]
        for (tag, what, seen) in (
            (:outer, "heat flow out through the outer wall", 4.262e-3),
            (:top, "heat flow out through the end z = H", 1.710e-2),
            (:inner, "heat flow in through the inner wall", 1.392e-2),
        )
            push!(
                out,
                QoIResult(
                    name = "$(what) at 3000 s, relative error",
                    value = Q[tag],
                    exact = flows[tag],
                    error = abs(Q[tag] - flows[tag]) / abs(flows[tag]),
                    tol = 3 * seen,
                    comment = "W, net flux × area over the full turn; 3× observed $(seen) (n = 8, both energy forms)",
                ),
            )
        end
        append!(
            out,
            [
                QoIResult(
                    name = "steadiness ‖T(3000 s) − T_ss‖ / ‖T_ss − T_exact‖",
                    value = m.steadiness,
                    exact = 0.0,
                    error = m.steadiness,
                    tol = 1e-3,
                    comment = "criterion; observed 1.2e-9 and 1.2e-9 (n = 8, temperature and enthalpy forms)",
                ),
                QoIResult(
                    name = "steady state's energy-row residual / the start's",
                    value = r.steady.residual,
                    exact = 0.0,
                    error = r.steady.residual,
                    tol = 1e-8,
                    comment = "criterion; observed 6.5e-14 and 1.9e-13 (n = 8, temperature and enthalpy forms)",
                ),
            ],
        )
        return out
    end

    return VerificationCase(
        id = "V-HC-12",
        title = "hollow cylinder with different radial and axial conductivities, r–z (steady)",
        tags = [
            :heat_conduction,
            :convective_bc,
            :two_dimensional,
            :axisymmetric,
            :per_axis,
            :orientation,
            :steady,
        ],
        references = [
            "separation of variables: the slab eigenvalues in z and the modified Bessel functions I₀, K₀ in r (exact/hollow_cylinder_series.jl, self-tested)",
        ],
        build = build,
        solve_kwargs = (abstol = 1e-10, reltol = 1e-8),
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(
            n_cells = 8,
            # warm CI rung, steady state and QoIs 0.8 and 0.9 s; with the spot
            # check 44.9 and 44.3 s (temperature, enthalpy form), the 16- and
            # 32-cell solves compiling
            budget_s = 45.0,
            convergence = ConvergenceSpec(
                n_cells = [16, 32],
                error_fn = r -> norms(r).L2,
                expected_order = 2.0,
                min_order = 1.9,
                max_order = 2.1,
                min_mean_order = 1.9,
                solve_kwargs = (abstol = 1e-10, reltol = 1e-8),
            ),
        ),
        report = (
            n_cells_ladder = [8, 16, 32, 64],
            resolution = "cells a side (the meridian section is n × n)",
            # The steadiness and the heat flows are QoIs on every rung, not
            # error norms to fit an order to.
            error_norms = r -> (m = norms(r); (L2 = m.L2, Linf = m.Linf)),
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vhc12)
