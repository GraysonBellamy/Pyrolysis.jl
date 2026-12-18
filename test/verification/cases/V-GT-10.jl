# =============================================================================
# V-GT-10 — Steady Darcy flow of a uniformly produced gas through a rectangle
# =============================================================================
#
# One ideal gas (M = 0.029 kg/mol, μ = 2e-5 Pa·s) is produced uniformly, at S
# [kg/(m³·s)], in the pores (porosity 0.5) of an inert solid at 300 K and
# leaves by Darcy flow alone (the lumped transfer law with no gas transfer
# coefficient). The solid fills [0, W] × [0, H], H = 0.01 m, 1 m deep; its
# permeability is given per material axis, κ = (ρκ₀, κ₀, κ₀) with
# κ₀ = 1e-12 m² and ρ the ratio of the member. With u = p² and
# K_a = κ_a M/(2 μ R T) along each axis a, the steady pressure obeys a linear
# equation,
#
#     −∇·(K ∇u) = S.
#
#     member   ρ      W         grain      sides at a given pressure
#     a        1      2H        along x    left, right, top at p₀; bottom sealed
#     b        1000   2H √ρ     along x    the same
#     c        10     2H        along x    the same
#     d        10     2H √ρ     tilted     all four, at the exact field
#
# p₀ = 1e5 Pa. The sides open to reservoirs at the solid's temperature, in
# direct contact (no film), so the body stays isothermal. In a, b and c the
# exact pressure is the series of exact/darcy_series.jl (`DarcyRectangle`),
#
#     u = p₀² + S x (W − x)/(2 K_x) − Σ_{n odd} A_n sin(α_n x) cosh(γ_n z)/cosh(γ_n H),
#
# α_n = nπ/W, γ_n = α_n √(K_x/K_z), A_n = 4 S/(n π K_x α_n²), and S puts its
# peak, at the middle of the sealed bottom, at 1.001 p₀: 100 Pa above p₀, so
# small that p = √u is nearly linear in u and the errors in p are those of the
# linear problem (test/multid/test_darcy_order.jl holds a's order at rises to
# 0.1 p₀). Stretching b's width by √ρ makes its solution a's in the stretched
# coordinate: b shows that each coefficient reaches the faces it belongs to, c
# what the mesh makes of an anisotropic pressure field.
#
# In d the grain is turned by θ = 0.0833° out of the x axis, which puts K n at
# 0.75° from n on the faces across z and at a tenth of that on the faces
# across x: the two-point flux between cell centres, which the gas takes,
# holds K n and not the part of the flux along the face. The exact field is
#
#     u = c₀ − a X² − b Z² − c X Z,   S = 2 (K_xx a + K_zz b + K_xz c),
#
# X and Z from the centre, with c₀ = (1.001 p₀)², a = b/ρ, c = √(ab) and b
# such that u = p₀² at the two corners where it is lowest (a = 1.1434e10,
# b = 1.1434e11, c = 3.6158e10 Pa²/m²), and each face of the four sides is held
# at √u at its centre.
#
# The answer is the steady state of the discretization, found by Newton's
# iteration on the gas mass rows (`discrete_steady_gas`), on 2n × n uniform
# cells of a fixed mesh. Compared: the cell pressures with p = √u at the
# centroids, L² (volume-weighted) and L∞ [Pa], and the gas leaving through each
# side with the exact outflow (relative error). On every mesh the outflows sum
# to the source, S W H, to 1e-9, and no cell lies below p₀ by more than 1e-8 of
# the rise. The expected order is 2 in both norms, held on 16 → 32 and
# 32 → 64 in a and b and on 32 → 64 and 64 → 128 in c, whose coarser pairs do
# not resolve the layer under its open top, 1/γ₁ = 0.2 H thick. The outflows of
# a and b split evenly between the top and the two sides and are exact to
# round-off; those of c, where they do not, converge at a rate between 1.6 and
# 2.1 on the same pairs, held below 2 by the two corners where an open side
# meets the open top, about which u has an r² log r term. In d the part of the
# flux the two-point form leaves out, K_xz ∂u/∂x through the bottom and the top
# and K_xz ∂u/∂z through the left and the right, stays as the mesh is refined:
# the outflow through each side has no order, and is held to 2 % of itself at
# every resolution.
#
# On 16 cells along z, a is also integrated in time, from p₀ to 0.2 s (20 times
# the pressure's diffusion time H² μ φ/(κ₀ p₀) = 0.01 s): its final pressures
# are held to the Newton iteration's within 1e-8 of the rise, its outflows, as
# get_boundary_exchange reports them, within 1e-8, and the mass ledger of the
# gas closes to 1e-6 of the gas produced in the enthalpy form.

# The gas, the solid and the pressure p₀ of the steady Darcy cases.
_vgt10_medium() = (T = 300.0, p_0 = 1e5, M = 0.029, μ = 2e-5, φ = 0.5, κ_0 = 1e-12)

# The coefficient of u = p² in the steady mass balance, κM/(2μRT).
function _vgt10_K(κ)
    (; T, M, μ) = _vgt10_medium()
    return κ * M / (2 * μ * Pyrolysis.Materials.R_GAS * T)
end

# An inert solid whose permeability is `ratio` times κ₀ along its first axis
# and κ₀ along the other two, on `mesh`, its pores at p₀; `open` names the
# sides open to a reservoir, each with its pressure (a number or an `AtFace`);
# the other sides of `tags` are sealed.
function _vgt10_problem(mesh, ratio, orientation; open, tags)
    (; T, p_0, M, μ, φ, κ_0) = _vgt10_medium()
    reservoir(P) =
        AmbientGasBC(GasReservoir(; P, T, mole_fractions = (gas = 1.0,)); film = nothing)
    sealed = filter(tag -> !haskey(open, tag), tags)
    return PyrolysisProblem(
        mesh = mesh,
        material = Material(
            name = :steady_darcy,
            gas_viscosity = μ,
            components = (
                SolidComponent(
                    :matrix;
                    ρ = 400.0,
                    φ,
                    c = 1200.0,
                    k = 0.2,
                    κ = PerAxis(ratio * κ_0, κ_0, κ_0),
                    λ = 0.0,
                ),
                GaseousComponent(:gas; M, c = 1000.0, k = 0.03),
            ),
        ),
        bc_set = BoundaryConditionSet(
            thermal = NamedTuple{tags}(map(_ -> AdiabaticBC(), tags)),
            mass = merge(
                map(reservoir, open),
                NamedTuple{sealed}(map(_ -> ImpermeableBC(), sealed)),
            ),
        ),
        orientation = orientation,
        T_initial = x -> T,
        ξ_initial = [x -> 400.0, x -> φ * p_0 * M / (Pyrolysis.Materials.R_GAS * T)],
        tspan = (0.0, 0.2),
        output_times = [0.0, 0.1, 0.2],
    )
end

# One steady Darcy case. `build(n)` is its problem, `S` its uniform source
# [kg/(m³·s)], `u(x)` the exact p² [Pa²], `outflow` the exact mass rate through
# each open side [kg/s], `total` the mass rate of the source [kg/s] and `rise`
# the exact field's peak above p₀ [Pa]. `outflow_tol(tag)` is the bound of
# each side's relative error with its provenance, `observed` the errors
# [Pa] of the CI resolution. `integrated` is the number of cells of the mesh
# that is also integrated in time (0: none) and `convergence` the pair of the
# CI spot check (`nothing`: none).
function _vgt10_case(;
    id,
    title,
    tags,
    references,
    build,
    S,
    u,
    outflow,
    total,
    rise,
    outflow_tol,
    observed,
    integrated = 0,
    solve_kwargs = (;),
    ci_n,
    budget_s,
    convergence,
    ladder,
    resolution,
    abscissa,
    note,
)
    (; p_0) = _vgt10_medium()
    sources = VolumetricSources((x, t) -> (0.0, S), nothing)
    exact(x) = sqrt(u(x))

    # The steady state by Newton's iteration, and on the mesh of `integrated`
    # cells the solve in time with its recorder.
    function solve_fn(problem; kwargs...)
        prepared =
            setup(problem; energy_state = VERIFICATION_ENERGY_STATE, sources, kwargs...)
        steady = discrete_steady_gas(prepared)
        length(steady.P) == integrated ||
            return (; retcode = :Success, problem, steady, transient = nothing)
        recorder = ConservationRecorder()
        sol = suite_solve(problem; sources, callback = recorder, kwargs...)
        return (; retcode = sol.retcode, problem, steady, transient = (; sol, recorder))
    end

    outflow_error(r, tag) = (r.steady.outflow[tag].total - outflow[tag]) / outflow[tag]

    function norms(r)
        x = cell_centers(r.problem.mesh)
        V = cell_volumes(r.problem.mesh)
        e = r.steady.P .- exact.(x)
        sides = keys(outflow)
        columns = map(tag -> Symbol(:outflow_, tag), sides)
        return merge(
            (L2 = sqrt(sum(e .^ 2 .* V) / sum(V)), Linf = maximum(abs, e)),
            NamedTuple{columns}(map(tag -> abs(outflow_error(r, tag)), sides)),
        )
    end

    function transient_qois(r)
        (; sol, recorder) = r.transient
        P = snapshot(sol, lastindex(sol.t)).P
        apart = maximum(abs, P .- r.steady.P) / rise
        sides = map(keys(outflow)) do tag
            flux = get_boundary_exchange(sol, tag).fluxes[1, end]
            steady = r.steady.outflow[tag].fluxes[1]
            abs(flux - steady) / abs(steady)
        end
        ledger = gas_species_audit(sol, recorder).species.gas.relative
        return [
            QoIResult(
                name = "pressures integrated to 0.2 s against the Newton iteration's, share of the rise",
                value = apart,
                exact = 0.0,
                error = apart,
                tol = 1e-8,
                comment = "criterion; the largest over the cells of snapshot(sol, k).P",
            ),
            QoIResult(
                name = "outflows integrated to 0.2 s against the Newton iteration's",
                value = maximum(sides),
                exact = 0.0,
                error = maximum(sides),
                tol = 1e-8,
                comment = "criterion; the largest relative difference over the open sides of get_boundary_exchange",
            ),
            QoIResult(
                name = "gas mass ledger's relative defect",
                value = abs(ledger),
                exact = 0.0,
                error = abs(ledger),
                tol = VERIFICATION_ENERGY_STATE === :enthalpy ? 1e-6 : Inf,
                comment = "of the solve in time (gas_species_audit); criterion in the enthalpy form, reported in the temperature form",
            ),
        ]
    end

    function qois(r)
        m = norms(r)
        P = r.steady.P
        out = [
            QoIResult(
                name = "L² cell-pressure error of the steady state",
                value = m.L2,
                exact = 0.0,
                error = m.L2,
                tol = 3 * observed.L2,
                comment = "Pa; 3× observed $(observed.L2) Pa (n = $(ci_n), both energy forms)",
            ),
            QoIResult(
                name = "L∞ cell-pressure error of the steady state",
                value = m.Linf,
                exact = 0.0,
                error = m.Linf,
                tol = 3 * observed.Linf,
                comment = "Pa; 3× observed $(observed.Linf) Pa (n = $(ci_n), both energy forms)",
            ),
        ]
        for tag in keys(outflow)
            e = outflow_error(r, tag)
            tol, comment = outflow_tol(tag)
            push!(
                out,
                QoIResult(;
                    name = "gas outflow through the side :$(tag), signed relative error",
                    value = e,
                    exact = 0.0,
                    error = abs(e),
                    tol,
                    comment,
                ),
            )
        end
        sum_out = sum(side.total for side in r.steady.outflow)
        deficit = (p_0 - minimum(P)) / (maximum(P) - p_0)
        append!(
            out,
            [
                QoIResult(
                    name = "gas outflow summed over the open tags",
                    value = sum_out,
                    exact = total,
                    error = abs(sum_out - total) / total,
                    tol = 1e-9,
                    comment = "kg/s against the source's rate; criterion",
                ),
                QoIResult(
                    name = "lowest pressure's deficit below p_0, share of the rise",
                    value = deficit,
                    exact = NaN,
                    error = max(deficit, 0.0),
                    tol = 1e-8,
                    comment = "negative where every cell is above p₀; criterion",
                ),
            ],
        )
        if haskey(r.steady.outflow, :axis)
            largest = r.steady.outflow.axis.largest
            push!(
                out,
                QoIResult(
                    name = "gas flux through the axis faces",
                    value = largest,
                    exact = 0.0,
                    error = largest,
                    tol = floatmin(Float64),
                    comment = "kg/(m²·s), the largest over the faces; exactly zero",
                ),
            )
        end
        r.transient === nothing || append!(out, transient_qois(r))
        return out
    end

    # The pressure's rise along three rows of cells: the lowest, the middle
    # one and the highest.
    function curves(r)
        x = cell_centers(r.problem.mesh)
        height(c) = round(c[2]; sigdigits = 10)
        heights = sort(unique(height(c) for c in x))
        series = map((1, length(heights) ÷ 2, length(heights))) do k
            z = heights[k]
            row = [i for i in eachindex(x) if height(x[i]) == z]
            CurveSeries(
                label = "z = $(round(1000z; sigdigits = 3)) mm",
                x = [x[i][1] for i in row],
                y = r.steady.P[row] .- p_0,
                exact = s -> exact((s, z)) - p_0,
            )
        end
        return [
            ReportCurve(
                name = :pressure,
                title = "$(id): pressure above p₀ along three rows of cells",
                xlabel = "$(abscissa) (m)",
                ylabel = "p − p₀ (Pa)",
                series = collect(series),
            ),
        ]
    end

    spot_check =
        convergence === nothing ? nothing :
        ConvergenceSpec(;
            n_cells = convergence,
            error_fn = r -> norms(r).L2,
            expected_order = 2.0,
            min_order = 1.9,
            max_order = 2.1,
            min_mean_order = 1.9,
            solve_kwargs,
        )

    return VerificationCase(;
        id,
        title,
        tags,
        references,
        build,
        solve_kwargs,
        solve_fn,
        qois,
        ci = CIConfig(; n_cells = ci_n, budget_s, convergence = spot_check),
        report = (; n_cells_ladder = ladder, resolution, error_norms = norms, curves, note),
    )
end

const _VGT10_TAGS = (:left, :right, :bottom, :top)

# Members a, b and c: the peak pressure rises by the share `rise` of p₀.
function _vgt10_rectangle(; ratio, stretched, rise = 1e-3)
    (; p_0, κ_0) = _vgt10_medium()
    H = 0.01
    W = 2H * (stretched ? sqrt(ratio) : 1.0)
    field(S) = DarcyRectangle(;
        S,
        K_x = _vgt10_K(ratio * κ_0),
        K_z = _vgt10_K(κ_0),
        W,
        H,
        u_0 = p_0^2,
    )
    S = (((1 + rise) * p_0)^2 - p_0^2) / (darcy_rectangle_u(field(1.0), W / 2, 0.0) - p_0^2)
    s = field(S)
    build(n) = _vgt10_problem(
        box_mesh(
            collect(range(0.0, W; length = 2n + 1)),
            collect(range(0.0, H; length = n + 1));
            fixed = true,
        ),
        ratio,
        grain_along(1; radial = 2);
        open = (left = p_0, right = p_0, top = p_0),
        tags = _VGT10_TAGS,
    )
    q = darcy_rectangle_outflow(s)
    return (;
        build,
        S,
        u = x -> darcy_rectangle_u(s, x[1], x[2]),
        outflow = (left = q.left, right = q.right, top = q.top),
        total = q.total,
        rise = rise * p_0,
    )
end

# Member d: the grain tilted out of the x axis so that K n lies `defect`
# degrees from n on the faces across z. A normal at θ from the axis across the
# grain has tan(θ + defect) = ratio · tan θ, a quadratic in tan θ.
function _vgt10_tilted(; ratio, defect, rise = 1e-3)
    (; p_0, κ_0) = _vgt10_medium()
    H = 0.01
    W = 2H * sqrt(ratio)
    t = tand(defect)
    θ = atan(2t / ((ratio - 1) + sqrt((ratio - 1)^2 - 4 * ratio * t^2)))
    K_1, K_2 = _vgt10_K(ratio * κ_0), _vgt10_K(κ_0)
    c_0 = ((1 + rise) * p_0)^2
    b = (c_0 - p_0^2) / (W^2 / (4 * ratio) + H^2 / 4 + W * H / (4 * sqrt(ratio)))
    f = DarcyQuadratic(;
        c_0,
        a = b / ratio,
        b,
        c = b / sqrt(ratio),
        K_xx = K_2 + (K_1 - K_2) * cos(θ)^2,
        K_zz = K_2 + (K_1 - K_2) * sin(θ)^2,
        K_xz = (K_1 - K_2) * sin(θ) * cos(θ),
        W,
        H,
    )
    u(x) = darcy_quadratic_u(f, x[1], x[2])
    frame = SMatrix{3,3}(cos(θ), sin(θ), 0.0, -sin(θ), cos(θ), 0.0, 0.0, 0.0, 1.0)
    held = AtFace((x, t) -> sqrt(u(x)))
    build(n) = _vgt10_problem(
        box_mesh(
            collect(range(0.0, W; length = 2n + 1)),
            collect(range(0.0, H; length = n + 1));
            fixed = true,
        ),
        ratio,
        frame;
        open = (left = held, right = held, bottom = held, top = held),
        tags = _VGT10_TAGS,
    )
    q = darcy_quadratic_outflow(f)
    return (;
        build,
        S = darcy_quadratic_source(f),
        u,
        outflow = (left = q.left, right = q.right, bottom = q.bottom, top = q.top),
        total = q.total,
        rise = rise * p_0,
    )
end

const _VGT10_SERIES_REFERENCE = "separation of variables: the line's parabola less a cosine-hyperbolic remainder (exact/darcy_series.jl, self-tested)"

# The outflows the symmetry of the split makes exact.
_vgt10_exact_split(tag) =
    (1e-9, "criterion; exact by symmetry, observed at most 1.7e-12 (n = 8 to 64)")

# The bounds of outflow errors that converge, from those observed at the CI
# resolution `n`, by side.
_vgt10_observed_split(n; seen...) =
    tag -> (3 * seen[tag], "3× observed $(seen[tag]) (n = $(n), both energy forms)")

# The tolerances of the solve in time.
const _VGT10_TIGHT = (reltol = 1e-9, abstol = 1e-11, pressure_tolerance = 1e-3)

_vgt10_member(label, title; tags, references, kwargs...) = _vgt10_case(;
    id = "V-GT-10$(label)",
    title,
    tags = [:gas_transport, :darcy, :two_dimensional, :per_axis, :orientation, tags...],
    references,
    resolution = "cells along z (the rectangle has 2n × n)",
    abscissa = "x",
    kwargs...,
)

push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt10_member(
        "a",
        "steady Darcy flow through a rectangle, isotropic";
        tags = (:steady,),
        references = [_VGT10_SERIES_REFERENCE],
        _vgt10_rectangle(ratio = 1.0, stretched = false)...,
        outflow_tol = _vgt10_exact_split,
        observed = (L2 = 0.1260, Linf = 0.1612),
        integrated = 2 * 16^2,
        solve_kwargs = _VGT10_TIGHT,
        ci_n = 16,
        # warm CI rung and QoIs, the solve in time among them, 1.6 and 1.4 s
        # (temperature, enthalpy form); with the spot check 2.1 and 1.9 s
        budget_s = 3.0,
        convergence = [16, 32],
        ladder = [8, 16, 32, 64],
        note = "The outflows' errors are round-off and have no order. " *
               "The mesh of 16 cells along z is also integrated in time (its row of " *
               "the table times both solves): at 0.2 s its pressures lie within " *
               "8.8e-13 of the rise of the Newton iteration's, its outflows within " *
               "1.8e-12, and the mass ledger of the gas closes to 1.0e-9 and 9.5e-9 " *
               "of the gas produced (temperature, enthalpy form).",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt10_member(
        "b",
        "steady Darcy flow through a rectangle, κ_x/κ_z = 1000, the width stretched by its root";
        tags = (:steady,),
        references = [_VGT10_SERIES_REFERENCE],
        _vgt10_rectangle(ratio = 1000.0, stretched = true)...,
        outflow_tol = _vgt10_exact_split,
        observed = (L2 = 0.1260, Linf = 0.1612),
        ci_n = 16,
        # warm CI rung and QoIs 0.2 s; with the spot check 0.4 and 0.6 s
        # (temperature, enthalpy form)
        budget_s = 1.0,
        convergence = [16, 32],
        ladder = [8, 16, 32, 64],
        note = "The pressure errors are the isotropic member's: the two problems are " *
               "one in the stretched coordinate. The outflows' errors are round-off " *
               "and have no order.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt10_member(
        "c",
        "steady Darcy flow through a rectangle, κ_x/κ_z = 10";
        tags = (:steady,),
        references = [_VGT10_SERIES_REFERENCE],
        _vgt10_rectangle(ratio = 10.0, stretched = false)...,
        outflow_tol = _vgt10_observed_split(
            32;
            left = 1.051e-3,
            right = 1.051e-3,
            top = 5.071e-3,
        ),
        observed = (L2 = 0.06723, Linf = 0.2322),
        ci_n = 32,
        # warm CI rung and QoIs 0.3 s; with the spot check 1.2 and 1.1 s
        # (temperature, enthalpy form)
        budget_s = 2.0,
        convergence = [32, 64],
        ladder = [8, 16, 32, 64, 128],
        note = "The largest pressure error sits at the middle of the open top.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt10_member(
        "d",
        "steady Darcy flow through a rectangle, the grain tilted to a defect of 0.75°, κ ratio 10";
        tags = (:steady, :mms),
        references = [
            "a quadratic p² under the full permeability tensor (closed form, exact/darcy_series.jl, self-tested)",
        ],
        _vgt10_tilted(ratio = 10.0, defect = 0.75)...,
        outflow_tol = tag -> (0.02, "criterion: 2 % of the side's own outflow"),
        observed = (L2 = 0.04402, Linf = 0.06778),
        ci_n = 32,
        # warm CI rung and QoIs 0.7 and 0.8 s (temperature, enthalpy form)
        budget_s = 1.0,
        convergence = nothing,
        ladder = [8, 16, 32, 64],
        note = "The errors do not converge to zero: the two-point flux leaves out the " *
               "part of the flux along the face at every resolution. Each side's error " *
               "is held to 2 % of its outflow.",
    ),
)
