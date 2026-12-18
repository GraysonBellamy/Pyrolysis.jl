# =============================================================================
# V-HC-11 — A ring-orthotropic cross-section on a polar mesh
# =============================================================================
#
# A wood-like solid (ρ = c = 1000 in SI units) whose conductivity is given per
# material axis, k = (k_L, k_R, k_T) along its longitudinal, radial and
# tangential axes with k_L = 0.5 and k_T = 0.2 W/(m·K), fills a cross-section
# of a log in planar coordinates, 1 m deep. Its growth rings are centred on
# the pith c (rings_about(c)): the grain runs along the log's axis, normal to
# the section, and in the section the conductivity is
#
#     K = k_R r̂r̂ᵀ + k_T θ̂θ̂ᵀ
#
# with r̂ pointing away from c and θ̂ along the ring. With (ρ, φ) polar about
# c, ∇·(K∇T) = k_R ρ⁻¹ ∂(ρ ∂T/∂ρ)/∂ρ + k_T ρ⁻² ∂²T/∂φ², and
#
#     T = T₀ + ΔT (ρ/r_o)^m cos nφ,   m = n √(k_T/k_R),
#
# T₀ = 400 K, ΔT = 100 K, n = 2, is steady wherever ρ > 0 (the two terms are
# k_R m² and −k_T n² times ΔT ρ^(m−2) cos nφ / r_o^m). The field has no mean
# over φ.
#
#     member   mesh                                   pith c               k_R/k_T   m
#     a        annulus, r_i = 0.2 r_o, 6n cells       (0, 0)               4         1
#     b        the same                               (0, 0)               1/4       4
#     c        sector r ∈ [0.2, 1] r_o, θ ∈ [0, π/2]   −0.1 r_o (1, 1)/√2   4         1
#     d        the same sector                        −0.3 r_o (1, 1)/√2   4         1
#     e        the annulus of member a                (0.1 r_o, 0)         4         1
#
# r_o = 0.05 m. The annulus has n rings of 6n quadrilaterals, the sector n
# rings of n; their sides are straight chords, and the radial nodes follow
# V-HC-09's rule, which at r_i = 0.2 r_o makes the n rings uniform. On the
# annulus of a and b the rings are centred on the pith: every face's normal is
# a principal direction of K at its centre, and cos nφ is periodic. On the
# sector the pith lies outside the mesh, below and to the left of the origin,
# so the frame turns across every cell and every face carries the tensor's
# cross part; φ about c is single-valued and smooth there, within
# [0.066, 1.505] rad for c and [0.173, 1.398] rad for d. In e the pith lies
# inside the hole, 0.1 r_o off the centre of the annulus: the frame turns
# against the mesh by up to asin(0.1/0.2) = 30° on the inner circle, and φ
# about c runs once around with the mesh. Every side of the mesh is held at
# the exact field, given at each face centre (AtFace), a chord's midpoint.
#
# Each member starts from a uniform T₀ and runs to t_end = 5 (0.8 r_o)²/α,
# α = min(k_R, k_T)/(ρc), which sets the slowest decay. Compared at the cell
# centroids at t_end: the L² (area-weighted) and L∞ errors against the exact
# field, and the steadiness max |T(t_end) − T(0.8 t_end)| (below 10⁻⁶ K on
# every rung).
#
# The expected order is 2 in both norms; what each member's rates show:
#
# - a: order 2 in L² and L∞ from 16 rings on.
# - b: L² order 2 from 16 rings on. The m = 4 field curves most in the outer
#   ring, where its largest error sits; the L∞ rate rises with refinement and
#   reaches the band between 32 and 64 rings, the pair it is held to.
# - c, d: the largest error sits in the first column of cells beside a held
#   straight side of the sector, where the face carries the tensor's cross
#   part and its held value enters the flux with the derivative along the
#   face, and decays inward over a few columns. The L∞ rate rises with
#   refinement and reaches the band between 128 and 256 rings, the only pair
#   it is held to; the L² rate is held on 32 → 64 and 64 → 128.
# - e: the largest error sits beside the hole, where the frame turns most
#   against the mesh; L² order 2 from 16 rings on, and the L∞ rate, rising
#   with refinement, held on 32 → 64.
#
# 8 rings is the CI rung, held to tolerances. The CI spot check is the L²
# rate from 16 to 32 rings for a, b and e; c and d have none (their held
# pairs lie on the report's rungs 32 to 256).

# The radial nodes: V-HC-09's rule, which at r_i = 0.2 r_o gives n uniform
# rings.
_vhc11_radii(r_i, r_o, n) = collect(range(r_i, r_o; length = n + 1))

# One member: the pith `pith` (a tuple), the ratio k_R/k_T, the mesh `mesh(n)`
# and its held sides `tags`; `observed` holds what the CI rung measured in the
# two energy forms and the CI budget, `convergence` whether the CI spot check
# runs.
function _vhc11_case(
    label,
    title;
    pith,
    ratio,
    mesh,
    tags,
    resolution,
    observed,
    convergence,
    ladder,
    note,
)
    r_o = 0.05
    ρ, c_p = 1000.0, 1000.0
    k_L, k_T = 0.5, 0.2
    k_R = ratio * k_T
    T_0, ΔT, n_mode = 400.0, 100.0, 2
    m = n_mode * sqrt(k_T / k_R)
    α = min(k_R, k_T) / (ρ * c_p)
    t_end = 5 * (0.8 * r_o)^2 / α
    times = [0.0, 0.8 * t_end, t_end]

    function exact(x)
        dx, dy = x[1] - pith[1], x[2] - pith[2]
        return T_0 + ΔT * (hypot(dx, dy) / r_o)^m * cos(n_mode * atan(dy, dx))
    end
    T_exact(x, t) = exact(x)
    held = DirichletThermalBC(AtFace((x, t) -> exact(x)))

    build(n) = PyrolysisProblem(
        mesh = mesh(n),
        material = Material(
            name = :VHC11,
            components = (
                SolidComponent(:solid, ρ = ρ, c = c_p, k = PerAxis(k_L, k_R, k_T)),
            ),
            reactions = (),
        ),
        bc_set = BoundaryConditionSet(thermal = NamedTuple{tags}(map(_ -> held, tags))),
        orientation = rings_about(pith),
        T_initial = x -> T_0,
        ξ_initial = [x -> ρ],
        tspan = (0.0, t_end),
        output_times = times,
    )

    function final_error(sol)
        sol.t == times || error("the solve's saved times are not the output times")
        return field_error(sol, lastindex(times), T_exact)
    end

    function qois(sol)
        e = final_error(sol)
        k = lastindex(times)
        steadiness = maximum(abs, snapshot(sol, k).T .- snapshot(sol, k - 1).T)
        return [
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
                comment = "K; criterion; observed $(observed.steadiness) K (n = 8, temperature and enthalpy forms)",
            ),
        ]
    end

    spot_check =
        convergence ?
        ConvergenceSpec(
            n_cells = [16, 32],
            error_fn = sol -> final_error(sol).L2,
            expected_order = 2.0,
            min_order = 1.9,
            max_order = 2.1,
            min_mean_order = 1.9,
            solve_kwargs = (reltol = 1e-8,),
        ) : nothing

    return VerificationCase(
        id = "V-HC-11$(label)",
        title = title,
        tags = [
            :heat_conduction,
            :two_dimensional,
            :polar_mesh,
            :per_axis,
            :orientation,
            :steady,
        ],
        references = [
            "the steady field of K = k_R r̂r̂ᵀ + k_T θ̂θ̂ᵀ about the pith: (ρ/r_o)^m cos nφ with m = n √(k_T/k_R) (closed form)",
        ],
        build = build,
        solve_kwargs = (reltol = 1e-8,),
        qois = qois,
        ci = CIConfig(n_cells = 8, budget_s = observed.budget_s, convergence = spot_check),
        report = (
            n_cells_ladder = ladder,
            resolution = resolution,
            error_norms = sol -> (e = final_error(sol); (L2 = e.L2, Linf = e.Linf)),
            expected_order = 2.0,
            note = note,
        ),
    )
end

function _vhc11_annulus(label, ratio, observed; offset = 0.0, note)
    r_o = 0.05
    return _vhc11_case(
        label,
        offset == 0 ?
        "ring-orthotropic annulus about its centre, k_R/k_T = $(ratio) (steady)" :
        "ring-orthotropic annulus, the pith $(offset) r_o off its centre, k_R/k_T = $(ratio) (steady)";
        pith = (offset * r_o, 0.0),
        ratio,
        mesh = n -> annulus_mesh(_vhc11_radii(0.2 * r_o, r_o, n), 6n),
        tags = (:inner, :outer),
        resolution = "rings (the annulus has n rings of 6n cells)",
        observed,
        convergence = true,
        ladder = [8, 16, 32, 64],
        note,
    )
end

function _vhc11_sector(label, offset, observed)
    r_o = 0.05
    s = offset * r_o / sqrt(2.0)
    return _vhc11_case(
        label,
        "ring-orthotropic quarter sector, the pith outside it at $(offset) r_o, k_R/k_T = 4 (steady)";
        pith = (-s, -s),
        ratio = 4.0,
        mesh = n -> sector_mesh(
            _vhc11_radii(0.2 * r_o, r_o, n),
            collect(range(0.0, π / 2; length = n + 1)),
        ),
        tags = (:inner, :outer, :start, :stop),
        resolution = "rings (the sector has n rings of n cells)",
        observed,
        convergence = false,
        ladder = [8, 16, 32, 64, 128, 256],
        note = "The frame turns against the mesh beside the held straight sides, " *
               "where the faces carry the tensor's cross part: the largest error " *
               "sits in the first column of cells beside a held straight side and " *
               "decays inward. Its rate rises with refinement and is held on " *
               "128 → 256 rings only; the L² rate on 32 → 64 and 64 → 128.",
    )
end

# The errors at n = 8 [K], equal to eight digits in the two energy forms, the
# steadiness [K] in the temperature and enthalpy forms, and the CI budget.
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vhc11_annulus(
        "a",
        4.0,
        (
            L2 = 2.693e-2,
            Linf = 5.298e-2,
            steadiness = "5.7e-13 and 2.3e-13",
            # warm CI rung and QoIs 0.3-1.0 s; with the spot check 56.6 and
            # 56.7 s for a (temperature, enthalpy form), the 16- and 32-ring
            # solves compiling, 10.8-17.1 s for b and e
            budget_s = 57.0,
        );
        note = "The rings are centred on the pith: every face's normal is a " *
               "principal direction of the conductivity, and the flux is the " *
               "two-point flux along it.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vhc11_annulus(
        "b",
        0.25,
        (
            L2 = 0.4109,
            Linf = 1.116,
            steadiness = "4.0e-13 and 4.5e-13",
            # warm CI rung and QoIs 0.3-1.0 s; with the spot check 56.6 and
            # 56.7 s for a (temperature, enthalpy form), the 16- and 32-ring
            # solves compiling, 10.8-17.1 s for b and e
            budget_s = 57.0,
        );
        note = "The m = 4 field curves most in the outer ring, where the largest " *
               "error sits: the maximum norm's rate rises with refinement and is " *
               "held on 32 → 64 rings only.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vhc11_sector(
        "c",
        0.1,
        (
            L2 = 0.2289,
            Linf = 0.5319,
            steadiness = "2.8e-13 and 2.3e-13",
            # warm CI rung and QoIs 0.06-0.55 s (both energy forms)
            budget_s = 1.0,
        ),
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vhc11_sector(
        "d",
        0.3,
        (
            L2 = 0.1633,
            Linf = 0.3888,
            steadiness = "2.8e-13 and 6.3e-13",
            # warm CI rung and QoIs 0.06-0.55 s (both energy forms)
            budget_s = 1.0,
        ),
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vhc11_annulus(
        "e",
        4.0,
        (
            L2 = 8.697e-2,
            Linf = 0.3581,
            steadiness = "6.3e-13 and 7.4e-13",
            # warm CI rung and QoIs 0.3-1.0 s; with the spot check 56.6 and
            # 56.7 s for a (temperature, enthalpy form), the 16- and 32-ring
            # solves compiling, 10.8-17.1 s for b and e
            budget_s = 57.0,
        );
        offset = 0.1,
        note = "The pith lies in the hole, off the centre: the frame turns against " *
               "the mesh by up to 30° on the inner circle, beside which the largest " *
               "error sits. The maximum norm's rate rises with refinement and is " *
               "held on 32 → 64 rings only.",
    ),
)
