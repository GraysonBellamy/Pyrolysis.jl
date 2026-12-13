# =============================================================================
# V-HC-13 — Per-axis conductivity under a turned frame on a box of distorted
# hexahedra (steady)
# =============================================================================
#
# One inert solid (ρ = c = 1000 in SI units) whose conductivity is given per
# material axis, k = (0.8, 0.2, 0.5) W/(m·K), fills the box [0, L]³,
# L = 0.05 m, under the uniform frame Q = R_y R_z with
#
#     R_z = [0.8 −0.6 0; 0.6 0.8 0; 0 0 1],   R_y = [0.6 0 −0.8; 0 1 0; 0.8 0 0.6],
#
# whose axes (0.48, 0.6, 0.64), (−0.36, 0.8, −0.48) and (−0.8, 0, 0.6) lie
# along no coordinate direction, so K = Q diag(k) Qᵀ is full. With
# S = diag(k)^(−1/2) Qᵀ and ξ = S x/L, S K Sᵀ = I and
#
#     T = T₀ + ΔT u(ξ),   u = ξ₁ξ₂ξ₃ + ξ₁³ − 3ξ₁ξ₂² + ξ₁² − ξ₃²,
#
# T₀ = 400 K, ΔT = 5 K, satisfies ∇·(K∇T) = (ΔT/L²) Δ_ξ u = 0: a K-harmonic
# cubic, spanning 354.3 to 453.7 K over the box. The mesh is the n × n × n box
# mesh of the cube, every node moved by
#
#     x ↦ x + 0.05 L sin(πx/L) sin(πy/L) sin(πz/L) (1, −0.5, 0.75),
#
# which is zero on the six sides, so they stay planar while the cells inside
# are neither parallelepipeds nor orthogonal to the lines joining their
# centroids; the mesh is fixed. All six sides are held at the exact field,
# given at each face centre (AtFace).
#
# The answer is the discretization's steady state, found without integrating
# in time: two Newton steps on the energy rows from the exact field at the
# centroids (the problem is linear, so the second step leaves round-off).
# Compared at the centroids: the L² (volume-weighted) and L∞ errors against
# the exact field, and the energy rows' residual after the steps relative to
# the residual at the start (at most 10⁻¹⁰ on every rung). The expected order
# is 2 in both norms. The largest error sits in a cell beside a held side,
# and the L∞ rate rises with refinement: the L² rate is held on 8 → 16 and
# 16 → 32 cells a side, the L∞ rate on 16 → 32 only; the pairs from 4, and
# the L∞ pair 8 → 16 (where an isotropic solid on the same mesh is as slow),
# are reported. 4 cells a side is the CI rung, held to tolerances.

function _verification_case_vhc13()
    L = 0.05
    k = SVector(0.8, 0.2, 0.5)
    R_z = SMatrix{3,3}(0.8, 0.6, 0.0, -0.6, 0.8, 0.0, 0.0, 0.0, 1.0)
    R_y = SMatrix{3,3}(0.6, 0.0, 0.8, 0.0, 1.0, 0.0, -0.8, 0.0, 0.6)
    Q = R_y * R_z
    S = (1 ./ sqrt.(k)) .* Q'
    T_0, ΔT = 400.0, 5.0
    ρ, c = 1000.0, 1000.0
    # Five diffusion times of the smallest conductivity, the problem's time
    # span: the steady state is found at its start, nothing is integrated.
    t_end = 5 * L^2 / (minimum(k) / (ρ * c))
    direction = SVector(1.0, -0.5, 0.75)

    u(ξ) = ξ[1] * ξ[2] * ξ[3] + ξ[1]^3 - 3ξ[1] * ξ[2]^2 + ξ[1]^2 - ξ[3]^2
    exact(x) = T_0 + ΔT * u(S * SVector(x[1], x[2], x[3]) / L)
    move(x) = x + 0.05 * L * sinpi(x[1] / L) * sinpi(x[2] / L) * sinpi(x[3] / L) * direction

    function build(n)
        nodes = collect(range(0.0, L; length = n + 1))
        held = DirichletThermalBC(AtFace((x, t) -> exact(x)))
        tags = (:left, :right, :front, :back, :bottom, :top)
        return PyrolysisProblem(
            mesh = box_mesh(nodes, nodes, nodes; transform = move, fixed = true),
            material = Material(
                name = :VHC13,
                components = (SolidComponent(:solid, ρ = ρ, c = c, k = PerAxis(k...)),),
                reactions = (),
            ),
            bc_set = BoundaryConditionSet(thermal = NamedTuple{tags}(map(_ -> held, tags))),
            orientation = Q,
            T_initial = exact,
            ξ_initial = [x -> ρ],
            tspan = (0.0, t_end),
        )
    end

    # The discrete steady state beside the set-up problem; nothing is
    # integrated in time.
    function solve_fn(problem; kwargs...)
        prepared = setup(problem; energy_state = VERIFICATION_ENERGY_STATE, kwargs...)
        steady = discrete_steady_temperatures_from_start(prepared)
        return (; retcode = :Success, problem, steady)
    end

    function norms(r)
        x = cell_centers(r.problem.mesh)
        V = cell_volumes(r.problem.mesh)
        e = r.steady.T .- exact.(x)
        return (L2 = sqrt(sum(e .^ 2 .* V) / sum(V)), Linf = maximum(abs, e))
    end

    function qois(r)
        m = norms(r)
        return [
            QoIResult(
                name = "L² cell-temperature error of the steady state",
                value = m.L2,
                exact = 0.0,
                error = m.L2,
                tol = 3 * 0.3831,
                comment = "3× observed 0.3831 K (n = 4, both energy forms)",
            ),
            QoIResult(
                name = "L∞ cell-temperature error of the steady state",
                value = m.Linf,
                exact = 0.0,
                error = m.Linf,
                tol = 3 * 1.038,
                comment = "3× observed 1.038 K (n = 4, both energy forms)",
            ),
            QoIResult(
                name = "steady state's energy-row residual / the start's",
                value = r.steady.residual,
                exact = 0.0,
                error = r.steady.residual,
                tol = 1e-10,
                comment = "criterion; observed 7.4e-14 and 8.9e-14 (n = 4, temperature and enthalpy forms)",
            ),
        ]
    end

    return VerificationCase(
        id = "V-HC-13",
        title = "per-axis conductivity under a turned frame on a box of distorted hexahedra (steady)",
        tags = [:heat_conduction, :three_dimensional, :per_axis, :orientation, :steady],
        references = [
            "a K-harmonic cubic: T₀ + ΔT u(S x/L) with S K Sᵀ = I and Δu = 0 (closed form)",
        ],
        build = build,
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(
            n_cells = 4,
            # warm CI rung (set-up, Newton steps and QoIs) 0.17 and 0.22 s
            # (temperature, enthalpy form)
            budget_s = 1.0,
        ),
        report = (
            n_cells_ladder = [4, 8, 16, 32],
            resolution = "cells a side (the box has n³ hexahedra)",
            expected_order = 2.0,
            # The residual is a QoI on every rung, not an error norm to fit an
            # order to.
            error_norms = norms,
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vhc13)
