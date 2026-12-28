# =============================================================================
# V-GT-14 — Steady Darcy flow through a slab shrunk with its grain along the mesh lines
# =============================================================================
#
# One ideal gas (M = 0.029 kg/mol, μ = 2e-5 Pa·s) is produced in the pores of an
# inert solid at 300 K, a slab W = 0.10 m long and H = 0.02 m thick, and leaves by
# Darcy flow alone (the lumped transfer law with no gas transfer coefficient) into
# air at p₀ = 101325 Pa, which meets the open sides in direct contact (no film).
# The bottom is sealed. The permeability is κ⊥ = 1e-13 m² across the grain and ρκ⊥
# along it, and the grain lies along x in the slab before it shrinks.
#
# The mesh of 5n × n cells, n = 40, moves with the solid, its nodes along their
# columns (`closure = :column`). It is set up on the rectangle [0, W] × [0, H] and
# its nodes are then placed where a shrinkage along z leaves them,
#
#     (X, Z) ↦ (X, Z h(X)),
#
# the gas of every cell at p₀. The cells are the solid's, so the grain turns with
# the rows of the mesh and stays along them. The solver takes the gas along the
# line between two cell centres, with the grain's direction at each face from the
# mesh's own map; where the rows are tilted it leaves out the flux that a pressure
# gradient along the face drives, and the case measures what that costs.
#
#     member  ends    top     source g       ρ              h(X)
#     a       sealed  open    1              10², 10³, 10⁴  1 − a sin(πX/W), a = 0.3, 0.5
#     b       sealed  open    1 + cos(πX/W)  the same       the same
#     c       open    open    1              the same       the same
#     d       open    open    1 + cos(πX/W)  the same       the same
#     e       sealed  open    1, and b's     0.1            1 − a sin(πX/W), a = 0.0476
#     f       open    sealed  1              10²            1 and 0.9964 on alternate
#                                                           lines of nodes
#
# The rows of a to d are tilted by up to 10.7° (a = 0.3) and 17.4° (a = 0.5). Those
# of e, whose grain is the direction that conducts least, are tilted by up to
# 1.71°, a slope of 0.0299: the two-point flux leaves out 0.298 of the conductance
# along the grain, just under the 0.3 at which the package ends a solve. Those of f
# zigzag from one column to the next, the top row by slopes of ±0.144: their
# alternation is 0.144, against the 0.2 at which the package ends a solve.
#
# The source is S g [kg/(m³·s)]. With K⊥ = κ⊥ M/(2 μ R T) the steady pressure obeys
#
#     −∇·(K̂ ∇u) = g,   p² = p₀² + u S/K⊥,   K̂ = ρ e eᵀ + e⊥ e⊥ᵀ,
#
# e the grain, along (1, Z h′(X)); the two-point flux is linear in p² as well, so
# no relative error depends on S, which raises p² by some 0.2 p₀² at the peak. The
# reference is the bilinear finite-element solution of that equation on twice the
# mesh, 10n × 2n elements, with K̂ formed at each Gauss point from the exact h and
# h′ (exact/darcy_fe.jl).
#
# The answer is the steady state of the discretization at the placed mesh, found by
# Newton's iteration on the gas mass rows (`discrete_steady_gas`), the solid and
# the temperatures held. Compared, over the flows of a member: the peak of p² − p₀²
# with the reference's; the shares of the outflow that leave through each end, each
# quarter of the top and the top's left half; the outflow with the source, within
# 1e-9; and the lowest pressure, which must not fall below p₀.
#
# On 200 × 40 cells the peak errs by at most 0.14 % in a and b and 0.21 % in c and
# d, held to 0.3 %. The largest error of a and b, at ρ = 10⁴, falls to 0.04 %
# against 800 × 160 elements: most of it is the reference's own. With sealed ends
# the share through the top's left half errs by at most 0.11 percentage points, held
# to 0.25; with open ends by up to 0.37 at ρ = 10⁴, where the top drains only a
# layer W/(π√ρ) = 0.3 mm thick under it, about one cell, and there it is printed and
# not held. The peak errs by +1.3 and +1.6 % in e and by −1.4 % in f, held to 5 %.
#
# Each of these bounds is that of its own flows on this mesh. Neither they nor the
# package's two limits bound the error of the gas flux on tilted rows in general. A
# flow printed with e's, and held to nothing, stays inside both limits and errs by
# more than 5 %: ρ = 10, sealed ends, all of the gas from the slab's top fifth
# (g = 5 there), and rows shaped by two periods of a cosine,
# h = 1 − 0.35 (1 − cos(4πX/W)), whose slope reaches 0.88 (41°). The two-point flux
# leaves out 0.087 of the conductance along the grain, the rows do not alternate,
# and the peak errs by +5.2 %.

using Pyrolysis.Kernels:
    GasTransportKernel, ThermalBoundaryKernel, dropped_conductance, exchanging_faces
using Pyrolysis.Meshes: row_alternation, row_faces
using Pyrolysis.States: n_components, position_index

# The slab [0, W] × [0, H], its solid (`ρ` in the slab, `ρ_i` of the skeleton),
# the gas in its pores, and the state of the air outside.
_vgt14_slab() = (
    W = 0.10,
    H = 0.02,
    T = 300.0,
    p_0 = 101325.0,
    M = 0.029,
    μ = 2e-5,
    κ = 1e-13,
    ρ = 200.0,
    ρ_i = 1500.0,
)

# The coefficient of p² across the grain in the steady mass balance, κ⊥M/(2μRT).
function _vgt14_K()
    (; T, M, μ, κ) = _vgt14_slab()
    return κ * M / (2 * μ * Pyrolysis.Materials.R_GAS * T)
end

# The slab on 5n × n cells before it shrinks, its permeability along the grain
# `ratio` times the one across it, its pores at p₀.
function _vgt14_problem(n, ratio; open_ends, open_top)
    (; W, H, T, p_0, M, μ, κ, ρ, ρ_i) = _vgt14_slab()
    air = GasReservoir(; P = p_0, T, mole_fractions = (air = 1.0,))
    side(is_open) = is_open ? AmbientGasBC(air; film = nothing) : ImpermeableBC()
    mass = (
        left = side(open_ends),
        right = side(open_ends),
        bottom = side(false),
        top = side(open_top),
    )
    return PyrolysisProblem(
        mesh = box_mesh(
            collect(range(0.0, W; length = 5n + 1)),
            collect(range(0.0, H; length = n + 1)),
        ),
        material = Material(
            name = :shrunk_slab,
            gas_transport = LumpedTransfer(),
            gas_viscosity = μ,
            components = (
                SolidComponent(
                    :matrix;
                    ρ,
                    ρ_intrinsic = ρ_i,
                    c = 1500.0,
                    k = 0.15,
                    κ = PerAxis(ratio * κ, κ, κ),
                    λ = 0.0,
                ),
                GaseousComponent(:air; M, c = 1000.0, k = 0.026),
            ),
        ),
        bc_set = BoundaryConditionSet(; thermal = map(_ -> AdiabaticBC(), mass), mass),
        orientation = grain_along(1; radial = 2),
        T_initial = x -> T,
        ξ_initial = [
            x -> ρ,
            x -> (1 - ρ / ρ_i) * p_0 * M / (Pyrolysis.Materials.R_GAS * T),
        ],
        tspan = (0.0, 1.0),
    )
end

# The poses, (X, Z) ↦ (X, Z h(X)), on the mesh of 5n columns: one hump; two
# periods of a cosine; every other line of nodes lowered, the rest where they
# stood, so that the top row's faces slope by ±`steepness`, whatever n.
function _vgt14_hump(a)
    (; W, H) = _vgt14_slab()
    return n -> ShrunkSlab(;
        W,
        H,
        height = X -> 1 - a * sinpi(X / W),
        slope = X -> -a * π / W * cospi(X / W),
    )
end
function _vgt14_wave(a)
    (; W, H) = _vgt14_slab()
    return n -> ShrunkSlab(;
        W,
        H,
        height = X -> 1 - a / 2 * (1 - cospi(4 * X / W)),
        slope = X -> -2π * a / W * sinpi(4 * X / W),
    )
end
function _vgt14_alternating(steepness)
    (; W, H) = _vgt14_slab()
    return n -> begin
        width = W / 5n
        phase(X) = mod(X / width, 2)
        ShrunkSlab(;
            W,
            H,
            height = X -> 1 - steepness * width / H * min(phase(X), 2 - phase(X)),
            slope = X -> (phase(X) < 1 ? -steepness : steepness) / H,
        )
    end
end

# The gas source's variation g(X, Z), of mean one over the slab before it shrinks.
const _VGT14_SOURCES = (
    uniform = (X, Z) -> one(X),
    graded = (X, Z) -> 1 + cospi(X / _vgt14_slab().W),
    layer = (X, Z) -> Z >= 0.8 * _vgt14_slab().H ? 5 * one(X) : zero(X),
)

# One steady flow: the permeability's ratio, the pose, the name of the source's
# variation and the sides open to the air, with the label its curves carry.
_vgt14_flow(label, ratio, pose, source; open_ends = false, open_top = true) =
    (; label, ratio, pose, source, open_ends, open_top)

# The finite-element reference of a flow at twice the mesh of n cells across the
# slab, computed once for each flow and n.
const _VGT14_REFERENCES = Dict{Any,Any}()
function _vgt14_reference(flow, n)
    (; label, ratio, pose, source, open_ends, open_top) = flow
    key = (label, ratio, source, open_ends, open_top, n)
    return get!(_VGT14_REFERENCES, key) do
        darcy_fe(
            pose(n),
            10n,
            2n;
            ratio,
            source = _VGT14_SOURCES[source],
            open_ends,
            open_top,
        )
    end
end

# Writes the pose into the start state of the prepared problem: every node of the
# reference mesh at (X, Z h(X)), the gas of every cell at p₀ in the pores that are
# left, its energy at the start's temperature.
function _vgt14_pose!(prepared, slab)
    (; def, u0, T0) = prepared
    layout = def.layout
    X = reinterpret(SVector{2,Float64}, def.setup.reference.positions)
    for (n, (x, z)) in enumerate(X)
        u0[position_index(layout, n, 1)] = x
        u0[position_index(layout, n, 2)] = z * slab.height(x)
    end
    ds = prepared.ws.derived
    derive!(ds, u0, layout, def.setup)
    gas = only(gas_component_indices(def.setup.material.components))
    for i = 1:Pyrolysis.Meshes.n_cells(layout)
        u0[mass_index(layout, i, gas)] *= _vgt14_slab().p_0 / ds.P[i]
        m = ntuple(j -> u0[mass_index(layout, i, j)], n_components(layout))
        u0[energy_index(layout, i)] =
            energy_state_value(energy_state(layout), def.setup, T0[i], m, i)
    end
    return prepared
end

# The steady state of one flow on the slab of `problem`, n cells across: the
# source's `S`; `peak`, the largest (p² − p₀²) K⊥/S [m²], the reference's u; the
# centres `x` and the pressures `bottom` [Pa] of the lowest row of cells; the
# `lowest` pressure [Pa]; the shares of the outflow through each end and through
# each quarter of the top; the outflow's relative difference from the source,
# `ledger`; the Newton `steps`; and of the posed mesh the largest slope of the top
# row, `steepest`, the largest share of a face's conductance that the two-point
# flux leaves out, `left_out`, and the rows' `alternation`.
function _vgt14_steady(problem, flow, n; kwargs...)
    (; W, H, p_0) = _vgt14_slab()
    slab, g = flow.pose(n), _VGT14_SOURCES[flow.source]
    # In the slab before it shrinks this S would raise p² by p₀²/5 at the peak if all
    # of the gas left through the top or, where the ends are open, all through them.
    S = _vgt14_K() * p_0^2 / 5 * (flow.open_ends ? 8 * flow.ratio / W^2 : 2 / H^2)
    sources =
        VolumetricSources((x, t) -> (0.0, S * g(x[1], x[2] / slab.height(x[1]))), nothing)
    prepared = setup(problem; energy_state = VERIFICATION_ENERGY_STATE, sources, kwargs...)
    steady = discrete_steady_gas(_vgt14_pose!(prepared, slab))

    # The workspace holds the steady state `discrete_steady_gas` ended on.
    def, ds, c = prepared.def, prepared.ws.derived, prepared.ws.contributions
    topo, geometry = def.setup.topology, ds.geometry
    gas = only(gas_component_indices(def.setup.material.components))
    total = sum(side.total for side in steady.outflow)
    source = sum(@view c.S_mass[gas, :])
    top = boundary_faces(topo, :top)
    quarters = zeros(4)
    for f in top
        quarter = ceil(Int, 4 * geometry.face_center[f][1] / W)
        quarters[quarter] += c.F_mass[gas, f] * geometry.face_area[f] / total
    end
    before = MeshGeometry{Float64}(topo)
    geometry!(
        before,
        def.setup.reference.positions,
        def.setup.reference.cross_section,
        topo,
    )
    rows = row_faces(topo, before.node_position, before.face_normal)
    boundary = find_kernel(ThermalBoundaryKernel, def.kernels)
    left_out = dropped_conductance(
        find_kernel(GasTransportKernel, def.kernels),
        ds,
        topo;
        exchanging = exchanging_faces(boundary, topo),
    )
    # The cells lie along x first, from the bottom row up.
    bottom = 1:5n
    return (;
        flow,
        n,
        S,
        peak = (maximum(steady.P)^2 - p_0^2) * _vgt14_K() / S,
        x = [geometry.cell_center[i][1] for i in bottom],
        bottom = steady.P[bottom],
        lowest = minimum(steady.P),
        left = steady.outflow.left.total / total,
        right = steady.outflow.right.total / total,
        quarters = Tuple(quarters),
        ledger = (total - source) / source,
        steps = steady.iterations,
        steepest = maximum(
            abs(geometry.face_normal[f][1] / geometry.face_normal[f][2]) for f in top
        ),
        left_out = left_out.largest,
        alternation = row_alternation(rows, geometry.face_normal).largest,
    )
end

# The entry of `errors` largest in magnitude.
_vgt14_worst(errors) = argmax(abs, errors)

# One member: its flows, held to the bounds, and those only printed, `shown`.
# `peak_tol` [%] bounds the peak's error. With `half_tol` [points] the worst
# errors of the shares are given, that through the top's left half held to it;
# without, every share of every flow. `observed` holds the measured values, the
# temperature form's and then the enthalpy form's.
function _vgt14_case(
    label,
    title;
    flows,
    shown = (),
    peak_tol,
    half_tol = nothing,
    observed,
    tags = (),
    budget_s,
    note,
)
    (; W, p_0) = _vgt14_slab()
    open_ends = first(flows).open_ends
    deck(flow, n) = _vgt14_problem(n, flow.ratio; flow.open_ends, flow.open_top)

    # The case's problem is the first flow's deck, solved first.
    function solve_fn(problem; kwargs...)
        n = length(unique(p[2] for p in problem.mesh.positions)) - 1
        steady(flow) = _vgt14_steady(
            flow === first(flows) ? problem : deck(flow, n),
            flow,
            n;
            kwargs...,
        )
        return (;
            retcode = :Success,
            flows = map(steady, flows),
            shown = map(steady, shown),
        )
    end

    reference(r) = _vgt14_reference(r.flow, r.n)
    # The shares of the outflow [%] by place: the left end, the quarters of the
    # top from the left, the right end.
    shares(s) = 100 .* (s.left, s.quarters..., s.right)
    share_errors(r) = shares(r) .- shares(reference(r))
    peak_error(r) = 100 * (r.peak / reference(r).peak - 1)

    # The error of the largest magnitude over the flows, `measure(r)` one flow's;
    # the comment names the flow it sits on.
    function worst(name, measure, rs; tol, unit, seen)
        errors = map(measure, rs)
        k = argmax(abs.(errors))
        asserted = isfinite(tol) ? "" : "; reported, not asserted"
        return QoIResult(;
            name,
            value = errors[k],
            exact = 0.0,
            error = abs(errors[k]),
            tol,
            comment = "$(unit), at $(rs[k].flow.label); observed $(seen)$(asserted)",
        )
    end
    reported(name, value, unit, seen; exact = NaN, error = abs(value)) = QoIResult(;
        name,
        value,
        exact,
        error,
        tol = Inf,
        comment = "$(unit); observed $(seen); reported, not asserted",
    )

    function share_qois(rs)
        rows = [
            worst(
                "share of the outflow through the top's left half, the flows' worst error",
                r -> sum(share_errors(r)[2:3]),
                rs;
                tol = half_tol,
                unit = "percentage points",
                seen = observed.half,
            ),
            worst(
                "share of the outflow through a quarter of the top, the flows' worst error",
                r -> _vgt14_worst(share_errors(r)[2:5]),
                rs;
                tol = Inf,
                unit = "percentage points",
                seen = observed.quarter,
            ),
        ]
        open_ends && push!(
            rows,
            worst(
                "share of the outflow through an end, the flows' worst error",
                r -> _vgt14_worst(share_errors(r)[[1, 6]]),
                rs;
                tol = Inf,
                unit = "percentage points",
                seen = observed.ends,
            ),
        )
        return rows
    end

    # Every share of one flow, and what the package's two limits read on its mesh.
    function flow_qois(r, seen)
        places = (
            "the left end",
            ("quarter $(k) of the top from the left" for k = 1:4)...,
            "the right end",
        )
        (; open_ends, open_top) = r.flow
        flow = r.flow.label   # `label` is the member's
        is_open = (open_ends, ntuple(_ -> open_top, 4)..., open_ends)
        rows = map(findall(collect(is_open)), seen.shares) do k, errors
            reported(
                "$(flow): share of the outflow through $(places[k])",
                shares(r)[k],
                "%, the error in percentage points",
                errors;
                exact = shares(reference(r))[k],
                error = abs(share_errors(r)[k]),
            )
        end
        return [
            rows
            reported(
                "$(flow): share of the conductance left out by the two-point flux",
                r.left_out,
                "the largest over the faces; the package ends a solve above $(Pyrolysis.Integration.DROPPED_CONDUCTANCE_LIMIT)",
                seen.left_out,
            )
            reported(
                "$(flow): alternation of the rows",
                r.alternation,
                "the package ends a solve above $(Pyrolysis.Integration.ROW_ALTERNATION_LIMIT)",
                seen.alternation,
            )
        ]
    end

    function qois(result)
        rs = result.flows
        steps = maximum(r.steps for r in rs)
        above = minimum(r.lowest for r in rs) - p_0
        out = [
            worst(
                "peak pressure's error against the reference, the flows' worst",
                peak_error,
                rs;
                tol = peak_tol,
                unit = "% of the peak of p² − p₀²",
                seen = observed.peak,
            ),
        ]
        if half_tol === nothing
            foreach((r, seen) -> append!(out, flow_qois(r, seen)), rs, observed.flows)
        else
            append!(out, share_qois(rs))
        end
        append!(
            out,
            [
                QoIResult(
                    name = "Newton steps to the steady state, the most over the flows",
                    value = steps,
                    error = steps,
                    tol = 26,
                    comment = "at most 25, where the iteration gives up; observed $(observed.steps)",
                ),
                worst(
                    "gas outflow against the source, the flows' worst relative difference",
                    r -> r.ledger,
                    rs;
                    tol = 1e-9,
                    unit = "relative to the source; criterion",
                    seen = observed.ledger,
                ),
                QoIResult(
                    name = "lowest pressure of the flows less p₀",
                    value = above,
                    error = max(-above, 0.0),
                    tol = floatmin(Float64),
                    comment = "Pa; no cell below p₀, the error its deficit; observed $(observed.lowest)",
                ),
            ],
        )
        for (r, seen) in zip(result.shown, get(observed, :shown, ()))
            push!(
                out,
                reported(
                    "$(r.flow.label): peak pressure's error against the reference",
                    peak_error(r),
                    "% of the peak of p² − p₀²",
                    seen.peak,
                ),
                reported(
                    "$(r.flow.label): largest slope of the rows",
                    r.steepest,
                    "the top row's",
                    seen.steepest,
                ),
            )
            append!(out, flow_qois(r, seen))
        end
        return out
    end

    function curves(result)
        rs = (result.flows..., result.shown...)
        K = _vgt14_K()
        # The reference's pressure on the line of the lowest cells' centres, the
        # second row of its nodes.
        function along_bottom(r)
            u = reference(r).u[:, 2]
            return x -> begin
                place = clamp(x / W, 0.0, 1.0) * (length(u) - 1)
                k = min(floor(Int, place), length(u) - 2)
                u_x = u[k+1] + (place - k) * (u[k+2] - u[k+1])
                sqrt(p_0^2 + u_x * r.S / K) - p_0
            end
        end
        return [
            ReportCurve(
                name = :bottom_pressure,
                title = "V-GT-14$(label): pressure above p₀ along the bottom row of cells",
                xlabel = "x (m)",
                ylabel = "p − p₀ (Pa)",
                series = [
                    CurveSeries(
                        label = r.flow.label,
                        x = r.x,
                        y = r.bottom .- p_0,
                        exact = along_bottom(r),
                    ) for r in rs
                ],
            ),
            ReportCurve(
                name = :outflow_shares,
                title = "V-GT-14$(label): where the gas leaves",
                xlabel = "1 the left end, 2 to 5 the quarters of the top, 6 the right end",
                ylabel = "share of the outflow (%)",
                series = [
                    CurveSeries(
                        label = r.flow.label,
                        x = collect(1.0:6.0),
                        y = collect(shares(r)),
                        exact = k -> shares(reference(r))[round(Int, k)],
                    ) for r in rs
                ],
            ),
        ]
    end

    return VerificationCase(;
        id = "V-GT-14$(label)",
        title,
        tags = [
            :gas_transport,
            :darcy,
            :two_dimensional,
            :ale,
            :per_axis,
            :orientation,
            :steady,
            tags...,
        ],
        references = [
            "bilinear finite elements at twice the mesh, the permeability tensor convected exactly at each Gauss point (exact/darcy_fe.jl, self-tested)",
        ],
        build = n -> deck(first(flows), n),
        solve_kwargs = (use_ale = true, closure = :column),
        solve_fn,
        qois,
        ci = CIConfig(; n_cells = 40, budget_s),
        report = (;
            n_cells_ladder = [40],
            resolution = "cells across the slab",
            curves,
            note,
        ),
    )
end

# The six flows of members a to d.
_vgt14_humps(source; open_ends) = Tuple(
    _vgt14_flow("ratio $(ratio), a = $(a)", ratio, _vgt14_hump(a), source; open_ends)
    for ratio in (100, 1000, 10000) for a in (0.3, 0.5)
)

push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt14_case(
        "a",
        "steady Darcy flow through a slab shrunk with its grain along the mesh lines, sealed ends, a uniform source";
        flows = _vgt14_humps(:uniform; open_ends = false),
        peak_tol = 0.3,
        half_tol = 0.25,
        observed = (
            peak = "+0.141 and +0.141",
            half = "9.2e-12 and 8.8e-12",
            quarter = "0.289 and 0.289",
            steps = "7 and 9",
            ledger = "1.0e-14 and 2.0e-14",
            lowest = "+102 and +102 Pa",
        ),
        tags = (:sealed,),
        # warm, the six flows 17 to 25 s on a busy machine
        budget_s = 20.0,
        note = "The flows are symmetric about the slab's middle, so the share through the " *
               "top's left half is a half and its error round-off; the graded source of " *
               "V-GT-14b is where that share can err.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt14_case(
        "b",
        "steady Darcy flow through a slab shrunk with its grain along the mesh lines, sealed ends, a graded source";
        flows = _vgt14_humps(:graded; open_ends = false),
        peak_tol = 0.3,
        half_tol = 0.25,
        observed = (
            peak = "+0.140 and +0.140",
            half = "-0.110 and -0.110",
            quarter = "-0.349 and -0.349",
            steps = "8 and 9",
            ledger = "1.2e-14 and 2.8e-14",
            lowest = "+78 and +78 Pa",
        ),
        tags = (:sealed,),
        # warm, the six flows 17 to 25 s on a busy machine
        budget_s = 20.0,
        note = "The largest error of the peak, at a ratio of 10⁴, is 0.04 % against 800 × 160 " *
               "elements; the largest of a quarter's share, at 10², is the two-point flux's.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt14_case(
        "c",
        "steady Darcy flow through a slab shrunk with its grain along the mesh lines, open ends, a uniform source";
        flows = _vgt14_humps(:uniform; open_ends = true),
        peak_tol = 0.3,
        half_tol = Inf,
        observed = (
            peak = "-0.213 and -0.213",
            half = "-0.210 and -0.210",
            quarter = "-0.148 and -0.148",
            ends = "+0.210 and +0.210",
            steps = "9 and 7",
            ledger = "3.1e-14 and 4.5e-14",
            lowest = "+11.2 and +11.2 Pa",
        ),
        tags = (:open,),
        # warm, the six flows 16 to 26 s on a busy machine
        budget_s = 20.0,
        note = "With open ends most of the gas leaves along the grain: 82 to 84 % " *
               "of it at a ratio of 10² and 98 to 99 % at 10⁴.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt14_case(
        "d",
        "steady Darcy flow through a slab shrunk with its grain along the mesh lines, open ends, a graded source";
        flows = _vgt14_humps(:graded; open_ends = true),
        peak_tol = 0.3,
        half_tol = Inf,
        observed = (
            peak = "-0.190 and -0.190",
            half = "-0.375 and -0.375",
            quarter = "-0.284 and -0.284",
            ends = "+0.329 and +0.329",
            steps = "8 and 8",
            ledger = "1.8e-14 and 2.2e-14",
            lowest = "+1.31 and +1.31 Pa",
        ),
        tags = (:open,),
        # warm, the six flows 16 to 26 s on a busy machine
        budget_s = 20.0,
        note = "The graded source sends 64 to 75 % of the gas through the left end. The errors " *
               "of the shares are largest at a ratio of 10⁴; they are printed and not held.",
    ),
)
# The hump whose largest slope is 0.0299 has a = 0.0299 W/(πH). The flow shown
# beside e's has rows as steep as 41°, which both of the package's limits admit.
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt14_case(
        "e",
        "steady Darcy flow through a slab shrunk with its grain along the mesh lines, the grain the less permeable direction";
        flows = map((:uniform, :graded)) do source
            a = 0.0299 * _vgt14_slab().W / (π * _vgt14_slab().H)
            _vgt14_flow("ratio 0.1, $(source) source", 0.1, _vgt14_hump(a), source)
        end,
        shown = (
            _vgt14_flow("ratio 10, rows tilted to 41°", 10.0, _vgt14_wave(0.7), :layer),
        ),
        peak_tol = 5.0,
        observed = (
            peak = "+1.57 and +1.57",
            steps = "7 and 8",
            ledger = "4.1e-15 and 3.9e-15",
            lowest = "+3.13 and +3.13 Pa",
            flows = (
                (
                    shares = ntuple(_ -> "0.135 and 0.135", 4),
                    left_out = "0.298 and 0.298",
                    alternation = "0 and 0",
                ),
                (
                    shares = (
                        "0.230 and 0.230",
                        "0.229 and 0.229",
                        "0.042 and 0.042",
                        "0.040 and 0.040",
                    ),
                    left_out = "0.298 and 0.298",
                    alternation = "0 and 0",
                ),
            ),
            shown = ((
                peak = "+5.16 and +5.16",
                steepest = "0.879 and 0.879",
                shares = ntuple(_ -> "at most 1e-12 and 1e-12", 4),
                left_out = "0.0868 and 0.0868",
                alternation = "2.5e-15 and 2.5e-15",
            ),),
        ),
        tags = (:sealed,),
        # warm, the three flows 8 to 10 s on a busy machine
        budget_s = 10.0,
        note = "The rows of the flow at a ratio of 10 are far steeper than those of the two " *
               "flows held to the bound. Its error past 5 % is one that both of the package's " *
               "limits let a solve carry; it is printed and not held.",
    ),
)
push!(
    VERIFICATION_CASE_BUILDERS,
    () -> _vgt14_case(
        "f",
        "steady Darcy flow along the grain of a slab whose rows zigzag from one column to the next";
        flows = (
            _vgt14_flow(
                "ratio 100, zigzag rows",
                100,
                _vgt14_alternating(0.144),
                :uniform;
                open_ends = true,
                open_top = false,
            ),
        ),
        peak_tol = 5.0,
        observed = (
            peak = "-1.45 and -1.45",
            steps = "8 and 7",
            ledger = "3.1e-15 and 5.3e-14",
            lowest = "+101 and +101 Pa",
            flows = ((
                shares = ("7e-13 and 1e-12", "7e-13 and 1e-12"),
                left_out = "0.00142 and 0.00142",
                alternation = "0.144 and 0.144",
            ),),
        ),
        tags = (:open,),
        # warm, 3 s on a busy machine
        budget_s = 5.0,
        note = "The two-point flux takes the gas straight from one cell centre to the next, " *
               "where the grain follows the bent row; the error grows about as the square of " *
               "the zigzag's slope.",
    ),
)
