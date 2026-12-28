# =============================================================================
# V-MMS-06 — Per-axis conductivity under a turned frame on a distorted mesh, integrated to steady state
# =============================================================================
#
# The manufactured temperature T = 300 + 100 sin(πx₁) sin(πx₂) K on the unit
# square (exact/planar_mms.jl), held at 300 K on the four sides, under the
# conductivity k K with K = R diag(4, 1) Rᵀ, R the rotation by 30°, and
# ρ = c = k = 1000 in SI units: the material's conductivity is
# PerAxis(4k, k, k), its first axis at 30° in the plane, its second across it
# and its third the unresolved direction. The source −∇·(kK∇T)/(ρc),
# evaluated at the cell centroids, makes it steady. The mesh is the n × n box
# mesh of the square moved by a smooth distortion that keeps the outline, so
# the faces are neither axis-aligned nor orthogonal to the lines joining the
# centroids, and the cross part of the flux enters every face.
#
# The solve starts from the manufactured field at the centroids and runs to
# 1000 s, so the error grows from zero to the discretization's steady error.
# The slowest mode of the operator decays in 20 to 51 s (its eigenvalue lies
# between 2π² λ_min(K) and π² tr K, times the diffusivity 10⁻³ m²/s), so at
# 1000 s what is left of the start is the integrator's tolerance. Beside each
# solve, two Newton steps on the energy rows give the discrete steady state
# T_ss, and the steadiness
#
#   s = ‖T(1000 s) − T_ss‖ / ‖T_ss − T_exact‖
#
# (the volume-weighted L² norm at the centroids) must stay below 10⁻³ on
# every resolution, which keeps the transient out of the measured order. The
# expected spatial order of the L² error is 2, asserted on 16 → 32 (1.91; 1.98
# on 32 → 64). The pair 8 → 16 is reported, not asserted (1.74): on 8 cells a
# side nearly half the cells lie beside the held sides, where the fitted
# gradients, second order with the held temperatures among their data, lower
# that rung's error the most. The largest error reaches order 2 once the mesh
# resolves the distortion (1.36, 1.82, 1.95 on the ladder's pairs).

function _verification_case_vmms06()
    times = [0.0, 500.0, 900.0, 1000.0]
    sources = VolumetricSources(nothing, planar_mms_source)
    exact(x, t) = planar_mms_T(x)
    # The material's first axis along 30° in the plane, its second across it,
    # its third the unresolved direction.
    θ = π / 6
    frame = SMatrix{3,3}(cos(θ), sin(θ), 0.0, -sin(θ), cos(θ), 0.0, 0.0, 0.0, 1.0)

    function build(n)
        held = DirichletThermalBC(300.0)
        solid = SolidComponent(
            :s,
            ρ = PLANAR_MMS_ρ,
            c = PLANAR_MMS_c,
            k = PerAxis(4000.0, 1000.0, 1000.0),
        )
        return PyrolysisProblem(
            mesh = box_mesh(
                range(0.0, 1.0; length = n + 1),
                range(0.0, 1.0; length = n + 1);
                transform = planar_mms_square,
                fixed = true,
            ),
            material = Material(name = :VMMS06, components = (solid,), reactions = ()),
            bc_set = BoundaryConditionSet(
                thermal = (left = held, right = held, bottom = held, top = held),
            ),
            T_initial = planar_mms_T,
            ξ_initial = [x -> PLANAR_MMS_ρ],
            tspan = (0.0, times[end]),
            output_times = times,
            orientation = frame,
        )
    end

    function solve_fn(problem; kwargs...)
        sol = suite_solve(problem; sources, kwargs...)
        prepared = setup(problem; energy_state = VERIFICATION_ENERGY_STATE, sources)
        steady = discrete_steady_temperatures(prepared)
        return (; retcode = sol.retcode, sol, steady)
    end

    # The volume-weighted L² norm of cell values on the solve's mesh.
    function weighted(sol, d)
        V = cell_volumes(sol.problem.mesh)
        return sqrt(sum(d .^ 2 .* V) / sum(V))
    end
    T_exact(sol) = planar_mms_T.(cell_centers(sol.problem.mesh))

    # The errors at the last output time, and the steadiness against the
    # discrete steady state.
    function norms(r)
        sol = r.sol
        k = lastindex(sol.t)
        e = field_error(sol, k, exact)
        s =
            weighted(sol, snapshot(sol, k).T .- r.steady.T) /
            weighted(sol, r.steady.T .- T_exact(sol))
        return (L2 = e.L2, Linf = e.Linf, steadiness = s)
    end

    function qois(r)
        m = norms(r)
        return [
            QoIResult(
                name = "L² cell-temperature error at 1000 s",
                value = m.L2,
                exact = 0.0,
                error = m.L2,
                tol = 0.1444,
                comment = "3× observed 4.810e-2 K (n = 32, both energy forms)",
            ),
            QoIResult(
                name = "L∞ cell-temperature error at 1000 s",
                value = m.Linf,
                exact = 0.0,
                error = m.Linf,
                tol = 0.4524,
                comment = "3× observed 0.1508 K (n = 32, both energy forms)",
            ),
            QoIResult(
                name = "steadiness ‖T(1000 s) − T_ss‖ / ‖T_ss − T_exact‖",
                value = m.steadiness,
                exact = 0.0,
                error = m.steadiness,
                tol = 1e-3,
                comment = "criterion; observed 1.4e-12 and 7.8e-13 (n = 32, temperature and enthalpy forms)",
            ),
            QoIResult(
                name = "steady state's energy-row residual / largest source row",
                value = r.steady.residual,
                exact = 0.0,
                error = r.steady.residual,
                tol = 1e-8,
                comment = "criterion; observed 1.4e-13 and 1.6e-13 (n = 32, temperature and enthalpy forms)",
            ),
        ]
    end

    return VerificationCase(
        id = "V-MMS-06",
        title = "per-axis conductivity under a turned frame on a distorted mesh, integrated to steady state",
        tags = [:mms, :heat_conduction, :two_dimensional, :per_axis, :orientation],
        references = [
            "Roache, Verification and Validation in Computational Science (MMS methodology)",
            "exact/planar_mms.jl (the field, the source and the distortion, self-tested)",
        ],
        build = build,
        solve_kwargs = (abstol = 1e-10, reltol = 1e-8),
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(
            n_cells = 32,
            # warm CI solve, steady state and QoIs 0.43 s; with the weekly ladder
            # 10.6 s, its first rung compiling
            budget_s = 10.0,
            convergence = ConvergenceSpec(
                # observed rate 1.913 (16 → 32)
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
            resolution = "cells a side",
            qoi_curves = (:error_history, :diagonal_error),
            curves = r -> begin
                sol = r.sol
                Tx = T_exact(sol)
                steady_L2 = weighted(sol, r.steady.T .- Tx)
                n = isqrt(length(Tx))
                diagonal = [i + (i - 1) * n for i = 1:n]
                centres = cell_centers(sol.problem.mesh)
                d = [sqrt(centres[i][1]^2 + centres[i][2]^2) for i in diagonal]
                T_end = snapshot(sol, lastindex(sol.t)).T
                [
                    ReportCurve(
                        name = :error_history,
                        title = "V-MMS-06: L² error of the cell temperatures",
                        xlabel = "t (s)",
                        ylabel = "L² error (K)",
                        series = [
                            CurveSeries(
                                label = "solve; line: the discrete steady state's error",
                                x = sol.t,
                                y = [
                                    field_error(sol, k, exact).L2 for k in eachindex(sol.t)
                                ],
                                exact = t -> steady_L2,
                            ),
                        ],
                    ),
                    ReportCurve(
                        name = :diagonal_error,
                        title = "V-MMS-06: cell error along the diagonal at 1000 s",
                        xlabel = "distance from (0, 0) along the diagonal (m)",
                        ylabel = "T − T_exact (K)",
                        series = [
                            CurveSeries(
                                label = "solve at 1000 s",
                                x = d,
                                y = T_end[diagonal] .- Tx[diagonal],
                            ),
                            CurveSeries(
                                label = "discrete steady state",
                                x = d,
                                y = r.steady.T[diagonal] .- Tx[diagonal],
                            ),
                        ],
                    ),
                ]
            end,
            # The steadiness is a QoI on every rung (ladder_qois.csv), not an
            # error norm to fit an order to.
            error_norms = r -> (m = norms(r); (L2 = m.L2, Linf = m.Linf)),
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vmms06)
