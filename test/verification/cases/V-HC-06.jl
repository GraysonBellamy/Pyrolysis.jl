# =============================================================================
# V-HC-06 — Rectangle cooled on two adjacent sides, isotropic and orthotropic
# =============================================================================
#
# A section L_x × L_z = 0.04 m × 0.02 m of a conductor (k = 0.2 W/(m·K),
# ρ = 1000 kg/m³, c = 1000 J/(kg·K)), uniformly at Tᵢ = 473.15 K, convects
# to T∞ = 293.15 K with h = 20 W/(m²·K) on its right (x = L_x) and top
# (z = L_z) sides; the left and bottom sides are adiabatic. The conductivity
# is k a_x along x and k a_z along z: isotropic in member a; in member b
# PerAxis(4k, k, k), the material's first axis along x and its second along z
# (grain_along(1; radial = 2)):
#
#     member   (a_x, a_z)   Bi_x = hL_x/(k a_x)   Bi_z   Fo_x(600 s)   Fo_z(600 s)
#     a        (1, 1)       4                     2      0.075         0.3
#     b        (4, 1)       1                     2      0.3           0.3
#
# In member b, L_x/√a_x = L_z: both directions diffuse at the same rate. The
# problem separates, so the exact temperature is the product of two slab
# series (exact/slab_series.jl), each with its own Biot and Fourier number:
#
#   (T − T∞)/(Tᵢ − T∞) = θ(x/L_x, Fo_x) · θ(z/L_z, Fo_z),  Fo_• = α a_• t/L_•²
#
# with 80 roots, machine-accurate from Fo = 1.1e-3 (Fo_x at 60 s is 7.5e-3 in
# member a). A side's mean temperature is the factor at the side times the
# other factor's mean over its slab.
#
# The mesh is 2n × n uniform rectangles, the faces normal to the material's
# axes, so no face has a tangential part: this case verifies the conduction
# normal to the faces along each material axis and the convective sides;
# V-MMS-06 verifies a frame oblique to the faces. Fields are compared
# at the cell centroids, the L² norm weighted by the cell volumes; the sides'
# means are the area-weighted face temperatures of the solve's per-tag series.
# The expected spatial order is 2, every pair of the ladder within 0.1 of it.

function _vhc06_case(label::String, a_x::Float64, a_z::Float64; with_convergence::Bool)
    ρ, c, k, h = 1000.0, 1000.0, 0.2, 20.0
    L_x, L_z = 0.04, 0.02
    T_i, T_inf = 473.15, 293.15
    α = k / (ρ * c)
    times = [60.0, 150.0, 300.0, 600.0]
    λx = biot_eigenvalues(h * L_x / (k * a_x), 80)
    λz = biot_eigenvalues(h * L_z / (k * a_z), 80)
    Fo_x(t) = α * a_x * t / L_x^2
    Fo_z(t) = α * a_z * t / L_z^2
    θx(x̃, t) = slab_convective_theta(x̃, Fo_x(t), λx)
    θz(z̃, t) = slab_convective_theta(z̃, Fo_z(t), λz)
    T_exact(x, t) = T_inf + (T_i - T_inf) * θx(x[1] / L_x, t) * θz(x[2] / L_z, t)
    T_right(t) =
        T_inf + (T_i - T_inf) * θx(1.0, t) * slab_convective_theta_mean(Fo_z(t), λz)
    T_top(t) = T_inf + (T_i - T_inf) * slab_convective_theta_mean(Fo_x(t), λx) * θz(1.0, t)
    isotropic = a_x == a_z == 1.0

    # Errors at n = 20 [K], the larger of the two energy forms, at 60, 150,
    # 300 and 600 s; each tolerance is three times its entry.
    observed = Dict(
        "a" => (
            L2 = [5.160e-2, 4.342e-2, 3.413e-2, 2.210e-2],
            Linf = [1.558e-1, 9.706e-2, 6.241e-2, 3.417e-2],
            right = [7.848e-2, 4.655e-3, 1.386e-2, 1.606e-2],
            top = [8.962e-2, 1.470e-2, 4.780e-3, 3.687e-3],
        ),
        "b" => (
            L2 = [4.262e-2, 3.603e-2, 2.738e-2, 1.535e-2],
            Linf = [1.055e-1, 7.167e-2, 4.562e-2, 2.306e-2],
            right = [2.666e-3, 1.279e-2, 1.714e-2, 1.651e-2],
            top = [9.665e-2, 2.158e-2, 1.249e-3, 6.759e-4],
        ),
    )[label]

    function build(n)
        cool = ConvectiveBC(h = h, T_inf = T_inf)
        solid = SolidComponent(
            :solid,
            ρ = ρ,
            c = c,
            k = isotropic ? k : PerAxis(k * a_x, k * a_z, k),
        )
        return PyrolysisProblem(
            mesh = box_mesh(
                range(0.0, L_x; length = 2n + 1),
                range(0.0, L_z; length = n + 1);
                fixed = true,
            ),
            material = Material(name = :VHC06, components = (solid,), reactions = ()),
            bc_set = BoundaryConditionSet(
                thermal = (
                    right = cool,
                    top = cool,
                    left = AdiabaticBC(),
                    bottom = AdiabaticBC(),
                ),
            ),
            T_initial = x -> T_i,
            ξ_initial = [x -> ρ],
            tspan = (0.0, times[end]),
            output_times = vcat(0.0, times),
            orientation = isotropic ? nothing : grain_along(1; radial = 2),
        )
    end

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
                        comment = "3× observed $(seen) K (n = 20)",
                    ),
                )
            end
            for (tag, exact, seen) in
                ((:right, T_right, observed.right[j]), (:top, T_top, observed.top[j]))
                value = sol.boundary_T[tag][kk]
                push!(
                    out,
                    QoIResult(
                        name = "mean $(tag) temperature, t = $(Int(t)) s",
                        value = value,
                        exact = exact(t),
                        error = abs(value - exact(t)),
                        tol = 3 * seen,
                        comment = "area-weighted face temperatures; 3× observed $(seen) K (n = 20)",
                    ),
                )
            end
        end
        return out
    end

    final_error(sol) = field_error(sol, lastindex(sol.t), T_exact)

    return VerificationCase(
        id = "V-HC-06$(label)",
        title = isotropic ? "rectangle cooled on two sides, isotropic" :
                "rectangle cooled on two sides, conductivity $(a_x)k along x and $(a_z)k along z",
        tags = isotropic ? [:heat_conduction, :convective_bc, :two_dimensional] :
               [
            :heat_conduction,
            :convective_bc,
            :two_dimensional,
            :per_axis,
            :orientation,
        ],
        references = [
            "Carslaw & Jaeger (1959) §3.11 (slab eigenfunction series); the rectangle's solution is the product of two of them",
        ],
        build = build,
        solve_kwargs = (abstol = 1e-10, reltol = 1e-8),
        qois = qois,
        ci = CIConfig(
            n_cells = 20,
            # warm CI solve and QoIs 0.31-0.37 s; with the weekly ladder 10.5 s,
            # its first rung compiling
            budget_s = with_convergence ? 10.0 : 5.0,
            convergence = if with_convergence
                ConvergenceSpec(
                    # observed rate 2.001 (10 → 20)
                    n_cells = [10, 20],
                    error_fn = sol -> final_error(sol).L2,
                    expected_order = 2.0,
                    min_order = 1.9,
                    max_order = 2.1,
                    min_mean_order = 1.9,
                    solve_kwargs = (abstol = 1e-10, reltol = 1e-8),
                )
            else
                nothing
            end,
        ),
        report = (
            n_cells_ladder = [10, 20, 40, 80],
            resolution = "cells along z (the mesh is 2n × n)",
            profile_times = times,
            qoi_curves = (:T_profiles, :side_T_history),
            curves = sol -> begin
                centres = cell_centers(sol.problem.mesh)
                x_last = maximum(x[1] for x in centres)
                column = sort(
                    [
                        i for i in eachindex(centres) if
                        isapprox(centres[i][1], x_last; rtol = 1e-12)
                    ];
                    by = i -> centres[i][2],
                )
                z = [centres[i][2] for i in column]
                [
                    ReportCurve(
                        name = :T_profiles,
                        title = "V-HC-06$(label): temperature of the column of cells nearest x = L_x",
                        xlabel = "z (m) (adiabatic bottom at 0)",
                        ylabel = "T (K)",
                        series = [
                            CurveSeries(
                                label = "t = $(Int(t)) s",
                                x = z,
                                y = snapshot(sol, j+1).T[column],
                                exact = z -> T_exact((x_last, z), t),
                            ) for (j, t) in enumerate(times)
                        ],
                    ),
                    ReportCurve(
                        name = :side_T_history,
                        title = "V-HC-06$(label): mean temperature of the cooled sides",
                        xlabel = "t (s)",
                        ylabel = "T (K)",
                        series = [
                            CurveSeries(
                                label = "right side (x = L_x)",
                                x = sol.t[2:end],
                                y = sol.boundary_T[:right][2:end],
                                exact = T_right,
                            ),
                            CurveSeries(
                                label = "top side (z = L_z)",
                                x = sol.t[2:end],
                                y = sol.boundary_T[:top][2:end],
                                exact = T_top,
                            ),
                        ],
                    ),
                ]
            end,
            error_norms = final_error,
        ),
    )
end

for (label, a_x, a_z) in (("a", 1.0, 1.0), ("b", 4.0, 1.0))
    push!(
        VERIFICATION_CASE_BUILDERS,
        () -> _vhc06_case(label, a_x, a_z; with_convergence = label == "a"),
    )
end
