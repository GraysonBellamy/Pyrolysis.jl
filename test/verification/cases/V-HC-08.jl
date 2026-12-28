# =============================================================================
# V-HC-08 — Finite cylinder cooled on its side and its ends, axisymmetric
# =============================================================================
#
# A solid cylinder of radius R = 0.02 m and height 2H = 0.04 m of a conductor
# (k = 0.5 W/(m·K), ρ = 1000 kg/m³, c = 1000 J/(kg·K): α = 5·10⁻⁷ m²/s),
# uniformly at Tᵢ = 400 K, cools to T∞ = 300 K by convection through its side
# r = R, h_r = 50 W/(m²·K), and through its ends z = ±H under the member's
# condition:
#
#     member   ends z = ±H                     Bi_r = h_r R/k   Bi_z = h_z H/k
#     a        convective, h_z = 100 W/(m²·K)   2                4
#     b        held at T∞                       2                ∞
#
# The solve takes the upper half: the meridian section [0, R] × [0, H]
# revolved about the axis (r–z coordinates, the full turn), n × n uniform
# rectangles, fixed; the mid-plane z = 0 is a symmetry plane and the axis
# takes no condition. The operator (1/r) ∂_r(r ∂_r T) + ∂²T/∂z² and the
# conditions separate, so the exact temperature is the product of the slab
# series in z (exact/slab_series.jl; for the held end the eigenvalues
# (2n − 1)π/2) and the cylinder series in r (exact/cylinder_series.jl):
#
#   (T − T∞)/(Tᵢ − T∞) = θ(z/H, α t/H²) · Θ(r/R, α t/R²)
#
# with 80 roots each; Fo = α t/R² = 0.2 at 160 s. A held end meets the uniform
# start with a jump: member b's largest error at 40 s lies on the axis inside
# the held end's thermal layer, and falls at order 2 as the rest.
#
# Compared at 40, 80 and 160 s: the cell temperatures against the exact field
# at the cells' centroids in the meridian section, the L² norm weighted by
# the cells' volumes of revolution, and the largest error; the mean
# temperature of the cells on the axis (the solution's series on the axis,
# whose faces have no area: the plain mean of those cells' temperatures)
# against the mean of the exact field at their centroids, at r = Δr/2; and the
# heat flowing in through the side, its mean net flux times its area, against
#
#   Q = 2π k (Tᵢ − T∞) H ∂Θ/∂r̃(1) ⟨θ⟩
#
# with ⟨θ⟩ the slab factor's mean over [0, H]. The expected spatial order is
# 2 in both norms at every time, for both members: each pair of the ladder
# within 0.1 of it. The two scalar quantities are held to tolerances and not
# to an order.

function _vhc08_case(label::String)
    ρ, c, k = 1000.0, 1000.0, 0.5
    R, H = 0.02, 0.02
    T_i, T_inf = 400.0, 300.0
    h_r, h_z = 50.0, 100.0
    α = k / (ρ * c)
    times = [40.0, 80.0, 160.0]
    λ = cylinder_biot_eigenvalues(h_r * R / k, 80)
    ζ = label == "a" ? biot_eigenvalues(h_z * H / k, 80) : [(2n - 1) * π / 2 for n = 1:80]
    Fo_r(t) = α * t / R^2
    Fo_z(t) = α * t / H^2
    T_exact(x, t) =
        T_inf +
        (T_i - T_inf) *
        slab_convective_theta(x[2] / H, Fo_z(t), ζ) *
        cylinder_convective_theta(x[1] / R, Fo_r(t), λ)
    # The heat flowing in through the side over the full turn [W].
    function Q_side(t)
        per_length = 2π * k * (T_i - T_inf) * cylinder_convective_dtheta(1.0, Fo_r(t), λ)
        return per_length * H * slab_convective_theta_mean(Fo_z(t), ζ)
    end

    # At n = 8, the larger of the two energy forms, at 40, 80 and 160 s: the
    # errors [K], the axis cells' mean error [K] and the side flow's relative
    # error; each tolerance is three times its entry.
    observed = Dict(
        "a" => (
            L2 = [2.808e-1, 1.967e-1, 1.016e-1],
            Linf = [5.372e-1, 4.126e-1, 1.443e-1],
            axis = [2.691e-2, 1.255e-1, 4.218e-2],
            side = [2.029e-5, 2.119e-3, 2.969e-3],
        ),
        "b" => (
            L2 = [4.913e-1, 2.503e-1, 1.302e-1],
            Linf = [9.531e-1, 4.108e-1, 1.719e-1],
            axis = [2.400e-1, 4.344e-2, 1.067e-1],
            side = [4.390e-3, 5.089e-3, 5.468e-3],
        ),
    )[label]

    function build(n)
        side = ConvectiveBC(h = h_r, T_inf = T_inf)
        ends =
            label == "a" ? ConvectiveBC(h = h_z, T_inf = T_inf) : DirichletThermalBC(T_inf)
        solid = SolidComponent(:solid, ρ = ρ, c = c, k = k)
        return PyrolysisProblem(
            mesh = box_mesh(
                range(0.0, R; length = n + 1),
                range(0.0, H; length = n + 1);
                coordinates = Cylindrical(),
                fixed = true,
            ),
            material = Material(name = :VHC08, components = (solid,), reactions = ()),
            bc_set = BoundaryConditionSet(
                thermal = (right = side, top = ends),
                symmetry = (:bottom,),
            ),
            T_initial = x -> T_i,
            ξ_initial = [x -> ρ],
            tspan = (0.0, times[end]),
            output_times = vcat(0.0, times),
        )
    end

    # The cells on the axis, ordered along z.
    function axis_cells(sol)
        topo = sol.problem.mesh.topology
        x = cell_centers(sol.problem.mesh)
        cells = [topo.faces[f].cells[1] for f in Pyrolysis.Meshes.axis_faces(topo)]
        return sort(cells; by = i -> x[i][2])
    end
    # The cells next to the mid-plane, ordered along r.
    function midplane_cells(sol)
        x = cell_centers(sol.problem.mesh)
        z_min = minimum(p[2] for p in x)
        return sort(
            [i for i in eachindex(x) if isapprox(x[i][2], z_min; rtol = 1e-12)];
            by = i -> x[i][1],
        )
    end
    function axis_mean_exact(sol, t)
        x = cell_centers(sol.problem.mesh)
        cells = axis_cells(sol)
        return sum(T_exact(x[i], t) for i in cells) / length(cells)
    end
    side_flow(sol, kk) =
        sol.boundary_heat_flux[:right].net[kk] * sol.boundary_area[:right][kk]

    function qois(sol)
        out = QoIResult[]
        for (j, t) in enumerate(times)
            kk = j + 1
            e = field_error(sol, kk, T_exact)
            for (name, value, seen) in (
                ("L² cell-temperature error", e.L2, observed.L2[j]),
                ("L∞ cell-temperature error", e.Linf, observed.Linf[j]),
            )
                push!(
                    out,
                    QoIResult(
                        name = "$(name), t = $(Int(t)) s",
                        value = value,
                        exact = 0.0,
                        error = value,
                        tol = 3 * seen,
                        comment = "3× observed $(seen) K (n = 8)",
                    ),
                )
            end
            axis_T, axis_exact = sol.boundary_T[:axis][kk], axis_mean_exact(sol, t)
            push!(
                out,
                QoIResult(
                    name = "mean temperature of the axis cells, t = $(Int(t)) s",
                    value = axis_T,
                    exact = axis_exact,
                    error = abs(axis_T - axis_exact),
                    tol = 3 * observed.axis[j],
                    comment = "the exact field at the cells' centroids; 3× observed $(observed.axis[j]) K (n = 8)",
                ),
            )
            Q, Q_exact = side_flow(sol, kk), Q_side(t)
            push!(
                out,
                QoIResult(
                    name = "heat flow in through the side, t = $(Int(t)) s (relative)",
                    value = Q,
                    exact = Q_exact,
                    error = abs(Q - Q_exact) / abs(Q_exact),
                    tol = 3 * observed.side[j],
                    comment = "net flux × area, full turn; 3× observed $(observed.side[j]) (n = 8)",
                ),
            )
        end
        return out
    end

    norms(sol) = [field_error(sol, j + 1, T_exact) for j in eachindex(times)]

    return VerificationCase(
        id = "V-HC-08$(label)",
        title = label == "a" ? "finite cylinder cooled on its side and ends, r–z" :
                "finite cylinder cooled on its side, ends held, r–z",
        tags = [:heat_conduction, :convective_bc, :two_dimensional, :axisymmetric],
        references = [
            "Carslaw & Jaeger (1959) §3.11 (slab) and ch. VII (cylinder) eigenfunction series; the finite cylinder's solution is their product",
        ],
        build = build,
        solve_kwargs = (abstol = 1e-8, reltol = 1e-8),
        qois = qois,
        ci = CIConfig(
            n_cells = 8,
            # warm CI solve, QoIs and spot check 0.10-0.24 s; 8.0-12.5 s in the
            # run, its rung 16 compiling (a mesh size not yet solved)
            budget_s = 10.0,
            convergence = ConvergenceSpec(
                # observed rates 2.009 (a) and 2.006 (b), 8 → 16
                n_cells = [8, 16],
                error_fn = sol -> field_error(sol, lastindex(sol.t), T_exact).L2,
                expected_order = 2.0,
                min_order = 1.9,
                max_order = 2.1,
                min_mean_order = 1.9,
                solve_kwargs = (abstol = 1e-8, reltol = 1e-8),
            ),
        ),
        report = (
            n_cells_ladder = [8, 16, 32, 64],
            resolution = "cells along r and along z (the meridian section is n × n)",
            profile_times = times,
            note = "The largest error of member a lies next to the convective end at 40 s, " *
                   "in the axis cell on the mid-plane at 80 s and inside at 160 s; of member " *
                   "b on the axis below the held end at 40 s and inside later.",
            qoi_curves = (:midplane_profiles, :axis_profiles, :side_heat_flow),
            curves = sol -> begin
                x = cell_centers(sol.problem.mesh)
                row, column = midplane_cells(sol), axis_cells(sol)
                z_row, r_column = x[row[1]][2], x[column[1]][1]
                r, z = [x[i][1] for i in row], [x[i][2] for i in column]
                [
                    ReportCurve(
                        name = :midplane_profiles,
                        title = "V-HC-08$(label): temperature of the cells next to the mid-plane",
                        xlabel = "r (m) (axis at 0)",
                        ylabel = "T (K)",
                        series = [
                            CurveSeries(
                                label = "t = $(Int(t)) s",
                                x = r,
                                y = snapshot(sol, j+1).T[row],
                                exact = r -> T_exact((r, z_row), t),
                            ) for (j, t) in enumerate(times)
                        ],
                    ),
                    ReportCurve(
                        name = :axis_profiles,
                        title = "V-HC-08$(label): temperature of the cells on the axis",
                        xlabel = "z (m) (mid-plane at 0)",
                        ylabel = "T (K)",
                        series = [
                            CurveSeries(
                                label = "t = $(Int(t)) s",
                                x = z,
                                y = snapshot(sol, j+1).T[column],
                                exact = z -> T_exact((r_column, z), t),
                            ) for (j, t) in enumerate(times)
                        ],
                    ),
                    ReportCurve(
                        name = :side_heat_flow,
                        title = "V-HC-08$(label): heat flowing in through the side",
                        xlabel = "t (s)",
                        ylabel = "Q (W), full turn",
                        series = [
                            CurveSeries(
                                label = "side (r = R)",
                                x = sol.t[2:end],
                                y = [side_flow(sol, kk) for kk = 2:lastindex(sol.t)],
                                exact = Q_side,
                            ),
                        ],
                    ),
                ]
            end,
            error_norms = sol -> begin
                e = norms(sol)
                (
                    L2_40s = e[1].L2,
                    Linf_40s = e[1].Linf,
                    L2_80s = e[2].L2,
                    Linf_80s = e[2].Linf,
                    L2_160s = e[3].L2,
                    Linf_160s = e[3].Linf,
                )
            end,
        ),
    )
end

for label in ("a", "b")
    push!(VERIFICATION_CASE_BUILDERS, () -> _vhc08_case(label))
end
