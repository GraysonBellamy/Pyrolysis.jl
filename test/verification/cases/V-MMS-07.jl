# =============================================================================
# V-MMS-07 — Manufactured solutions on a moving meridian section
# =============================================================================
#
# The meridian section of a solid cylinder from its axis, 1 cm in radius and
# 1 cm high, on n × n quadrilaterals smoothly distorted, over 5 s: the mesh
# moves, and the solve is held at 5 s against manufactured fields of the
# temperature and of two concentrations (exact/meridian_mms.jl), at the cells'
# centroids where they are then and weighted by their volumes of revolution
# then. The flux of the manufactured temperature enters through the side and
# the two ends. On the CI mesh of 8 cells a side the errors stay within three
# times those measured; the orders are read on 16 → 32 and 32 → 64 cells a
# side.
#
# Members a to d move the mesh by a prescribed velocity over two inert solids
# of different density, specific heat and conductivity, at rest. Every
# inventory then crosses the faces at the mesh-relative velocity, at the
# upwind cell's value.
#
# - a: uniform fields, the outline shrinking along r and z and the interior
#   swirling. The relative fluxes of a uniform state balance the change of the
#   cells' volumes on any mesh, so the errors are the time integration's: at
#   most 1e-5 of each concentration (a hundred times the relative tolerance)
#   and 1e-10 K, on every rung. No order shows this: a relative flux that
#   breaks the balance at second order leaves the orders of b to d as they
#   are.
# - b: fields of (r, t), the mesh moving along z by an amount that varies in r,
#   and c: fields of (z, t), the mesh moving along r with the outer radius.
#   The fields do not vary along the motion, so the upwind value is the face's
#   to second order: the L² errors fall at an order between 1.9 and 2.1. On c
#   the pair 8 → 16 is below it for the temperature (1.74), and is reported.
# - d: fields of (r, z, t) under a's motion. The upwind value is first order
#   along the motion, and so is the solution: the order approaches 1 from
#   below, and lies between 0.9 and 1.1 on 32 → 64. The pairs before it are
#   reported.
#
# Members e and f move the mesh with the solid, under the column closure. A
# solid turns to gas; its strain rate is posed first, so that the velocity
# along the columns is its integral in closed form, and its concentration
# follows from the kinetics. Nothing crosses a face, and the L² errors of the
# temperature, the solid and the gas fall at an order between 1.9 and 2.1. The
# columns run along the height in e and along the radius in f. The largest
# distance of a node from its exact trajectory is reported: it falls at order 2
# along the radius and at order 1 along the height, where the velocities the
# cells' balances leave free alternate from column to column with an amplitude
# that is largest on the axis. The cells' volumes are held whatever that
# amplitude.
#
# - g: the order in time. The fields of d on rectangles that contract along r
#   and z, so that no face's relative velocity reverses (at a reversal the
#   upwind side changes and the flux has a kink, which costs the order in
#   time). Fixed steps of 1, 1/2, 1/4, 1/8 and 1/16 s against 1/64 s on 8 × 8
#   cells, by the largest difference of a cell's temperature at 5 s. The
#   integrator's order is 5; the last two pairs lie between 4.5 and 5.5.
# - h: a uniform state of a reacting solid stays uniform under the column
#   closure. Wood turns to 15 % char and 85 % gas on 6 × 6 rectangles, from
#   650 K, every side adiabatic, over 60 s, to half its volume, with the
#   columns along the height and then along the radius. At every accepted step
#   the spread over the cells is at most 1e-10 K, and 1e-12 of each
#   concentration (the solids' relative to the wood's at the start, the gas's
#   to its largest at the time).

const _VMMS07_TIME = 5.0
const _VMMS07_TOLERANCES = (abstol = 1e-7, reltol = 1e-7)

# The section on n × n cells with the member's manufactured start, sources and
# fluxes. A prescribed velocity moves every node; under the column closure the
# columns start from the bottom or from the axis.
function _vmms07_problem(s::MeridianMMS, n)
    radii = range(0.0, MERIDIAN_MMS_R; length = n + 1)
    heights = range(0.0, MERIDIAN_MMS_H; length = n + 1)
    options = s isa ReactingMeridian ? (; columns = s.columns) : (; pinned = ())
    into(k, side) = HeatFluxBC(AtFace((x, t) -> -side * meridian_mms_heat_flux(s, x, t)[k]))
    return PyrolysisProblem(
        mesh = box_mesh(
            radii,
            heights;
            transform = x -> meridian_mms_distortion(s, x),
            coordinates = Cylindrical(),
            options...,
        ),
        material = s.material,
        bc_set = BoundaryConditionSet(
            thermal = (right = into(1, 1), top = into(2, 1), bottom = into(2, -1)),
        ),
        T_initial = x -> meridian_mms_T(s, x, 0.0),
        ξ_initial = [x -> meridian_mms_ξ(s, x, 0.0)[j] for j = 1:2],
        tspan = (0.0, _VMMS07_TIME),
        output_times = [_VMMS07_TIME],
    )
end

_vmms07_motion(s::InertMeridian) =
    (; correction = PrescribedCorrection((x, t) -> meridian_mms_velocity(s, x, t)))
_vmms07_motion(::ReactingMeridian) = (; closure = :column)

_vmms07_solve(s::MeridianMMS, problem; kwargs...) = suite_solve(
    problem;
    use_ale = true,
    sources = VolumetricSources(
        (x, t) -> meridian_mms_mass_source(s, x, t),
        (x, t) -> meridian_mms_energy_source(s, x, t),
    ),
    _vmms07_motion(s)...,
    kwargs...,
)

# The errors at the last output time against the manufactured fields, and
# under the column closure the largest distance of a node from its trajectory.
function _vmms07_norms(s::MeridianMMS, sol)
    k = lastindex(sol.t)
    T = field_error(sol, k, (x, t) -> meridian_mms_T(s, x, t))
    ξ = map(j -> concentration_error(sol, k, j, (x, t) -> meridian_mms_ξ(s, x, t)[j]), 1:2)
    s isa InertMeridian && return (;
        T_L2 = T.L2,
        T_Linf = T.Linf,
        ξ1_L2 = ξ[1].L2,
        ξ1_Linf = ξ[1].Linf,
        ξ2_L2 = ξ[2].L2,
        ξ2_Linf = ξ[2].Linf,
    )
    exact = meridian_mms_nodes(s, sol.problem.mesh.positions, sol.t[k])
    return (;
        T_L2 = T.L2,
        T_Linf = T.Linf,
        solid_L2 = ξ[1].L2,
        solid_Linf = ξ[1].Linf,
        gas_L2 = ξ[2].L2,
        gas_Linf = ξ[2].Linf,
        node = node_error(sol, k, exact),
    )
end

_vmms07_bounded(name, e, tol, comment) =
    QoIResult(name = name, value = e, exact = 0.0, error = e, tol = tol, comment = comment)

# The names of the norms on the page, and their units.
const _VMMS07_NAMES = (
    T_L2 = ("L² cell-temperature error at 5 s", "K"),
    T_Linf = ("L∞ cell-temperature error at 5 s", "K"),
    ξ1_L2 = ("L² relative error of the first solid's concentration", ""),
    ξ1_Linf = ("L∞ relative error of the first solid's concentration", ""),
    ξ2_L2 = ("L² relative error of the second solid's concentration", ""),
    ξ2_Linf = ("L∞ relative error of the second solid's concentration", ""),
    solid_L2 = ("L² relative error of the solid's concentration", ""),
    solid_Linf = ("L∞ relative error of the solid's concentration", ""),
    gas_L2 = ("L² relative error of the gas's concentration", ""),
    gas_Linf = ("L∞ relative error of the gas's concentration", ""),
    node = ("largest distance of a node from its exact trajectory", "m"),
)

# The errors at 8 cells a side, in the temperature form and in the enthalpy
# form; each tolerance is three times the larger.
const _VMMS07_OBSERVED = Dict(
    "b" => (
        T_L2 = (0.3763, 0.3763),
        T_Linf = (1.234, 1.234),
        ξ1_L2 = (0.0003805, 0.0003805),
        ξ1_Linf = (0.0009676, 0.0009676),
        ξ2_L2 = (0.0003885, 0.0003885),
        ξ2_Linf = (0.001081, 0.001081),
    ),
    "c" => (
        T_L2 = (0.05231, 0.05231),
        T_Linf = (0.2705, 0.2705),
        ξ1_L2 = (0.000156, 0.000156),
        ξ1_Linf = (0.0004179, 0.0004179),
        ξ2_L2 = (0.000111, 0.000111),
        ξ2_Linf = (0.000315, 0.000315),
    ),
    "d" => (
        T_L2 = (1.664, 1.664),
        T_Linf = (3.431, 3.431),
        ξ1_L2 = (0.006334, 0.006334),
        ξ1_Linf = (0.01256, 0.01256),
        ξ2_L2 = (0.01004, 0.01004),
        ξ2_Linf = (0.02543, 0.02543),
    ),
    "e" => (
        T_L2 = (0.1828, 0.1828),
        T_Linf = (0.5348, 0.5348),
        solid_L2 = (0.0005125, 0.0005125),
        solid_Linf = (0.002422, 0.002422),
        gas_L2 = (0.01505, 0.01505),
        gas_Linf = (0.04523, 0.04523),
        node = (3.644e-5, 3.644e-5),
    ),
    "f" => (
        T_L2 = (0.1098, 0.1098),
        T_Linf = (0.3408, 0.3408),
        solid_L2 = (0.0005107, 0.0005107),
        solid_Linf = (0.00112, 0.00112),
        gas_L2 = (0.01011, 0.01011),
        gas_Linf = (0.04007, 0.04007),
        node = (1.329e-5, 1.329e-5),
    ),
)

function _vmms07_norm_qois(label, norms)
    observed = _VMMS07_OBSERVED[label]
    return map(collect(keys(norms))) do key
        name, unit = _VMMS07_NAMES[key]
        seen = "observed $(observed[key][1]) and $(observed[key][2]) $(unit)"
        key === :node && return _vmms07_bounded(
            name,
            norms[key],
            Inf,
            "$(rstrip(seen)) (n = 8); reported, not asserted",
        )
        return _vmms07_bounded(
            name,
            norms[key],
            3 * maximum(observed[key]),
            "3× the larger; $(rstrip(seen)) (n = 8, temperature and enthalpy forms)",
        )
    end
end

# The temperature's error at the last output time in the cells beside the
# axis, and beside the outer radius, against their heights.
function _vmms07_edge_curves(label, s, sol)
    snap = snapshot(sol, lastindex(sol.t))
    n = isqrt(length(snap.T))
    along(i, name) = CurveSeries(
        label = name,
        x = [snap.cell_centers[i+(j-1)*n][2] for j = 1:n],
        y = [
            snap.T[i+(j-1)*n] - meridian_mms_T(s, snap.cell_centers[i+(j-1)*n], sol.t[end]) for j = 1:n
        ],
    )
    return [
        ReportCurve(
            name = :edge_error,
            title = "V-MMS-07$(label): temperature error along the axis and the outer " *
                    "radius at 5 s, $(n) cells a side",
            xlabel = "z (m)",
            ylabel = "T − T_exact (K)",
            series = [
                along(1, "cells beside the axis"),
                along(n, "cells beside the outer radius"),
            ],
        ),
    ]
end

const _VMMS07_TAGS = [:mms, :ale, :two_dimensional, :axisymmetric, :order_verification]
const _VMMS07_REFERENCES = [
    "Roache, Verification and Validation in Computational Science (MMS methodology)",
    "exact/meridian_mms.jl (the fields, their sources and the motions, self-tested)",
]

# Member a: the uniform state.
function _vmms07_uniform_case()
    s = meridian_mms(:uniform)
    norms(sol) = _vmms07_norms(s, sol)
    bound_ξ, bound_T = 1e-5, 1e-10
    function qois(sol)
        m = norms(sol)
        return [
            _vmms07_bounded(
                _VMMS07_NAMES.ξ1_L2[1],
                m.ξ1_L2,
                bound_ξ,
                "a hundred times the relative tolerance; observed 3.4e-10 and 3.4e-10 (n = 8, temperature and enthalpy forms)",
            ),
            _vmms07_bounded(
                _VMMS07_NAMES.ξ2_L2[1],
                m.ξ2_L2,
                bound_ξ,
                "a hundred times the relative tolerance; observed 3.4e-10 and 3.4e-10 (n = 8, temperature and enthalpy forms)",
            ),
            _vmms07_bounded(
                _VMMS07_NAMES.T_L2[1],
                m.T_L2,
                bound_T,
                "observed 3.0e-14 and 1.2e-13 K (n = 8, temperature and enthalpy forms)",
            ),
        ]
    end
    return VerificationCase(
        id = "V-MMS-07a",
        title = "manufactured solutions on a moving meridian section: a uniform state stays uniform",
        tags = [_VMMS07_TAGS; :gcl; :free_stream],
        references = _VMMS07_REFERENCES,
        build = n -> _vmms07_problem(s, n),
        solve_kwargs = _VMMS07_TOLERANCES,
        solve_fn = (problem; kwargs...) -> _vmms07_solve(s, problem; kwargs...),
        qois = qois,
        ci = CIConfig(
            n_cells = 8,
            # 1.8 s at the CI rung; 85 s with the full tier's rungs, each compiling
            budget_s = 90.0,
            convergence = ConvergenceSpec(
                # The temperature's error scaled so that its bound is the
                # concentrations'.
                n_cells = [16, 32, 64],
                error_fn = sol -> begin
                    m = norms(sol)
                    max(m.ξ1_L2, m.ξ2_L2, m.T_L2 * bound_ξ / bound_T)
                end,
                exact = bound_ξ,
                solve_kwargs = _VMMS07_TOLERANCES,
            ),
        ),
        report = (
            n_cells_ladder = [8, 16, 32, 64],
            resolution = "cells a side",
            qoi_curves = (:uniform_error,),
            error_norms = sol -> begin
                m = norms(sol)
                (; m.ξ1_L2, m.ξ1_Linf, m.ξ2_L2, m.ξ2_Linf, m.T_L2, m.T_Linf)
            end,
            resolution_curves = (ns, qois) -> begin
                errors(j, name) = CurveSeries(
                    label = name,
                    x = Float64.(ns),
                    y = [q[j].error for q in qois],
                )
                [
                    ReportCurve(
                        name = :uniform_error,
                        title = "V-MMS-07a: error of a uniform state at 5 s against the mesh",
                        xlabel = "cells a side",
                        ylabel = "L² relative error of a concentration",
                        xscale = :log10,
                        yscale = :log10,
                        series = [
                            errors(1, "first solid"),
                            errors(2, "second solid"),
                            CurveSeries(
                                label = "bound",
                                x = Float64.(ns),
                                y = fill(bound_ξ, length(ns)),
                            ),
                        ],
                    ),
                ]
            end,
        ),
    )
end

# Members b to f: the order in space.
function _vmms07_order_case(label, name, title, order, rungs)
    s = meridian_mms(name)
    norms(sol) = _vmms07_norms(s, sol)
    return VerificationCase(
        id = "V-MMS-07$(label)",
        title = "manufactured solutions on a moving meridian section: $(title)",
        tags = s isa ReactingMeridian ? [_VMMS07_TAGS; :kinetics; :column_closure] :
               _VMMS07_TAGS,
        references = _VMMS07_REFERENCES,
        build = n -> _vmms07_problem(s, n),
        solve_kwargs = _VMMS07_TOLERANCES,
        solve_fn = (problem; kwargs...) -> _vmms07_solve(s, problem; kwargs...),
        qois = sol -> _vmms07_norm_qois(label, norms(sol)),
        ci = CIConfig(
            n_cells = 8,
            # under 3 s at the CI rung; 13 to 45 s with the full tier's rungs, those
            # that change the Jacobian's chunk width compiling
            budget_s = 90.0,
            convergence = ConvergenceSpec(
                n_cells = rungs,
                error_fn = sol -> norms(sol).T_L2,
                expected_order = order,
                min_order = order - 0.1,
                max_order = order + 0.1,
                min_mean_order = order - 0.1,
                solve_kwargs = _VMMS07_TOLERANCES,
            ),
        ),
        report = (
            n_cells_ladder = [8, 16, 32, 64],
            resolution = "cells a side",
            qoi_curves = (:edge_error,),
            error_norms = norms,
            curves = sol -> _vmms07_edge_curves(label, s, sol),
        ),
    )
end

# Member g: the order in time. The case's solve is the reference, at 1/64 s;
# the sweep solves the same problem at the longer steps.
function _vmms07_time_case()
    s = meridian_mms(:stretch)
    steps = [1.0, 1 / 2, 1 / 4, 1 / 8, 1 / 16]
    reference_step = 1 / 64
    build(n) = _vmms07_problem(s, n)
    solve_fn(problem::PyrolysisProblem; dt = reference_step, kwargs...) =
        _vmms07_solve(s, problem; dt, adaptive = false, kwargs...)
    # A problem with its step, as the sweep of the report builds it.
    solve_fn(posed::NamedTuple; kwargs...) = solve_fn(posed.problem; posed.dt, kwargs...)

    # The largest differences over the cells at 5 s from the reference: the
    # temperature's [K], the concentrations' relative.
    function differences(sol, reference)
        a, b = snapshot(sol, lastindex(sol.t)), snapshot(reference, lastindex(reference.t))
        ξ(j) = maximum(abs(a.ξ[j, i] / b.ξ[j, i] - 1) for i in axes(b.ξ, 2))
        return (; T = maximum(abs, a.T .- b.T), ξ1 = ξ(1), ξ2 = ξ(2))
    end
    function sweep(reference)
        return map(steps) do dt
            sol = solve_fn(reference.problem; dt, _VMMS07_TOLERANCES...)
            sol.retcode == :Success || error("V-MMS-07g: the solve at dt = $(dt) s failed")
            differences(sol, reference)
        end
    end
    function qois(reference)
        e = sweep(reference)
        orders = NamedTuple{(:T, :ξ1, :ξ2)}(
            map(key -> observed_orders([d[key] for d in e], steps), (:T, :ξ1, :ξ2)),
        )
        pair(i) = "1/$(Int(1 / steps[i])) → 1/$(Int(1 / steps[i+1])) s"
        # Observed on the last two pairs in the temperature form and in the
        # enthalpy form.
        observed = (
            T = ("4.985 and 5.062", "4.993 and 5.050"),
            ξ1 = ("5.032 and 5.032", "5.034 and 5.034"),
            ξ2 = ("5.029 and 5.029", "5.003 and 4.999"),
        )
        what = (
            T = "temperature",
            ξ1 = "first solid's concentration",
            ξ2 = "second solid's concentration",
        )
        out = QoIResult[]
        for key in (:T, :ξ1, :ξ2), (j, i) in enumerate(lastindex(steps) .- (2, 1))
            asserted = key === :T
            push!(
                out,
                QoIResult(
                    name = "order in time of the $(what[key]), $(pair(i))",
                    value = orders[key][i],
                    exact = 5.0,
                    error = abs(orders[key][i] - 5.0),
                    tol = asserted ? 0.5 : Inf,
                    comment = "observed $(observed[key][j]) (temperature and enthalpy forms)" *
                              (asserted ? "" : "; reported, not asserted"),
                ),
            )
        end
        push!(
            out,
            _vmms07_bounded(
                "largest cell-temperature difference, 1/16 s against 1/64 s",
                e[end].T,
                Inf,
                "observed 1.02e-10 and 9.4e-11 K; reported, not asserted",
            ),
        )
        return out
    end

    # The reference of the report's parameter sweep, solved once.
    held = Ref{Any}(nothing)
    function reference()
        held[] === nothing && (held[] = solve_fn(build(8); _VMMS07_TOLERANCES...))
        return held[]
    end
    return VerificationCase(
        id = "V-MMS-07g",
        title = "manufactured solutions on a moving meridian section: the order in time",
        tags = [_VMMS07_TAGS; :temporal_order],
        references = _VMMS07_REFERENCES,
        build = build,
        solve_kwargs = _VMMS07_TOLERANCES,
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(n_cells = 8, budget_s = 10.0),  # the reference and the sweep 3 s
        report = (
            resolution = "cells a side",
            qoi_curves = (:step_sweep, :step_sweep_concentrations),
            curves = r -> begin
                e = sweep(r)
                line(key, name) = CurveSeries(
                    label = name,
                    x = steps,
                    y = [d[key] for d in e],
                    exact = dt -> e[end][key] * (dt / steps[end])^5,
                )
                figure(name, title, ylabel, series) = ReportCurve(;
                    name,
                    title,
                    xlabel = "Δt (s)",
                    ylabel,
                    xscale = :log10,
                    yscale = :log10,
                    series,
                )
                [
                    figure(
                        :step_sweep,
                        "V-MMS-07g: largest temperature difference from 1/64 s " *
                        "(line: O(Δt⁵) through 1/16 s)",
                        "|ΔT| (K)",
                        [line(:T, "temperature")],
                    ),
                    figure(
                        :step_sweep_concentrations,
                        "V-MMS-07g: largest relative concentration differences from " *
                        "1/64 s (lines: O(Δt⁵) through 1/16 s)",
                        "|Δξ|/ξ",
                        [line(:ξ1, "first solid"), line(:ξ2, "second solid")],
                    ),
                ]
            end,
            param_sweep = (
                name = :dt,
                values = steps,
                build = (n, dt) -> (; problem = build(n), dt),
                measure = (sol, dt) -> differences(sol, reference()),
            ),
        ),
    )
end

# Member h: the uniform reacting state under the column closure.
function _vmms07_reacting_uniform_case()
    ξ_wood, ξ_gas, T_start = 500.0, 0.5, 650.0
    wood() = Material(
        name = :VMMS07h,
        components = (
            SolidComponent(
                :wood,
                ρ = ξ_wood,
                ρ_intrinsic = 1500.0,
                c = 1500.0,
                k = 0.15,
                λ = 0.0,
            ),
            SolidComponent(
                :char,
                ρ = 150.0,
                ρ_intrinsic = 1800.0,
                c = 1100.0,
                k = 0.08,
                λ = 0.0,
            ),
            GaseousComponent(:gas, M = 0.06, c = 1800.0, k = 0.03),
        ),
        reactions = (
            Reaction(
                :pyrolysis,
                1 => (2, 3);
                A = 1e10,
                E = 1.5e5,
                h = -3e5,
                yields = (0.15, 0.85),
            ),
        ),
    )
    # The section with its columns along the axis `columns`.
    function section(columns, n)
        nodes = range(0.0, 0.01; length = n + 1)
        sealed = AdiabaticBC()
        return PyrolysisProblem(
            mesh = box_mesh(nodes, nodes; coordinates = Cylindrical(), columns),
            material = wood(),
            bc_set = BoundaryConditionSet(
                thermal = (right = sealed, top = sealed, bottom = sealed),
            ),
            T_initial = x -> T_start,
            ξ_initial = [x -> ξ_wood, x -> 0.0, x -> ξ_gas],
            tspan = (0.0, 60.0),
        )
    end
    build(n) = section(2, n)
    function solve_fn(axial; kwargs...)
        n = isqrt(length(axial.mesh.topology.cells))
        # `saveat = Float64[]` keeps every accepted step.
        run(problem) = suite_solve(
            problem;
            use_ale = true,
            closure = :column,
            saveat = Float64[],
            kwargs...,
        )
        a = run(axial)
        r = run(section(1, n))
        return (;
            retcode = a.retcode == :Success ? r.retcode : a.retcode,
            axial = a,
            radial = r,
        )
    end

    # The spreads over the cells at the start and at every accepted step, and
    # the volume left at the end.
    function spreads(sol)
        length(sol.t) == sol.statistics.accepted + 1 ||
            error("V-MMS-07h: the solve's outputs are not its accepted steps")
        extent(v) = maximum(v) - minimum(v)
        V0 = _error_cells(sol, snapshot(sol, 1))[2]
        rows = map(eachindex(sol.t)) do k
            snap = snapshot(sol, k)
            ratio = _error_cells(sol, snap)[2] ./ V0
            gas = view(snap.ξ, 3, :)
            (;
                T = extent(snap.T),
                wood = extent(view(snap.ξ, 1, :)) / ξ_wood,
                char = extent(view(snap.ξ, 2, :)) / ξ_wood,
                gas = extent(gas) / maximum(gas),
                volume = extent(ratio),
                left = sum(ratio) / length(ratio),
            )
        end
        column(key) = [row[key] for row in rows]
        return (;
            T = column(:T),
            wood = column(:wood),
            char = column(:char),
            gas = column(:gas),
            volume = column(:volume),
            left = rows[end].left,
        )
    end

    runs = ((:axial, "columns along the height"), (:radial, "columns along the radius"))
    # Observed in the temperature form and in the enthalpy form.
    observed = (
        axial = (
            T = "9.5e-12 and 1.1e-11 K",
            wood = "7.6e-14 and 8.3e-14",
            char = "2.5e-14 and 2.5e-14",
            gas = "1.2e-13 and 1.2e-13",
            volume = "3.2e-14 and 3.4e-14",
        ),
        radial = (
            T = "1.5e-11 and 8.3e-12 K",
            wood = "1.1e-13 and 5.7e-14",
            char = "3.4e-14 and 2.3e-14",
            gas = "1.6e-13 and 1.0e-13",
            volume = "3.8e-14 and 3.3e-14",
        ),
    )
    function qois(r)
        out = QoIResult[]
        for (key, name) in runs
            d = spreads(r[key])
            for (field, what, tol) in (
                (:T, "temperature", 1e-10),
                (:wood, "wood", 1e-12),
                (:char, "char", 1e-12),
                (:gas, "gas", 1e-12),
            )
                push!(
                    out,
                    _vmms07_bounded(
                        "largest spread of the $(what) over the cells, $(name)",
                        maximum(d[field]),
                        tol,
                        "every accepted step; observed $(observed[key][field])",
                    ),
                )
            end
            push!(
                out,
                _vmms07_bounded(
                    "largest spread of V/V₀ over the cells, $(name)",
                    maximum(d.volume),
                    Inf,
                    "observed $(observed[key].volume); reported, not asserted",
                ),
            )
            push!(
                out,
                QoIResult(
                    name = "volume left at 60 s, $(name)",
                    value = d.left,
                    exact = 0.5,
                    error = abs(d.left - 0.5),
                    tol = Inf,
                    comment = "V/V₀, half where the wood is spent; reported, not asserted",
                ),
            )
        end
        return out
    end

    return VerificationCase(
        id = "V-MMS-07h",
        title = "manufactured solutions on a moving meridian section: a uniform reacting state stays uniform",
        tags = [:mms, :ale, :two_dimensional, :axisymmetric, :kinetics, :column_closure],
        references = ["the uniform state itself: every cell the same at every step"],
        build = build,
        solve_kwargs = _VMMS07_TOLERANCES,
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(n_cells = 6, budget_s = 10.0),  # both sections and their QoIs 3 s
        report = (
            resolution = "cells a side",
            qoi_curves = (:spread_history_axial, :spread_history_radial),
            curves = r -> [
                begin
                    sol = r[key]
                    d = spreads(sol)
                    # a spread of zero has no place on the logarithmic axis
                    line(field, label) = begin
                        shown = findall(>(0), d[field])
                        CurveSeries(; label, x = sol.t[shown], y = d[field][shown])
                    end
                    ReportCurve(
                        name = Symbol(:spread_history_, key),
                        title = "V-MMS-07h: spread over the cells, $(name)",
                        xlabel = "t (s)",
                        ylabel = "spread (K, or relative)",
                        yscale = :log10,
                        series = [
                            line(:T, "temperature (K)"),
                            line(:wood, "wood"),
                            line(:char, "char"),
                            line(:gas, "gas"),
                        ],
                    )
                end for (key, name) in runs
            ],
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _vmms07_uniform_case)
for (label, name, title, order, rungs) in (
    (
        "b",
        :axial,
        "fields of the radius, the mesh moving along the height",
        2.0,
        [16, 32, 64],
    ),
    (
        "c",
        :radial,
        "fields of the height, the mesh moving along the radius",
        2.0,
        [16, 32, 64],
    ),
    ("d", :general, "fields and motion along both axes", 1.0, [32, 64]),
    (
        "e",
        :axial_columns,
        "a reacting solid whose columns run along the height",
        2.0,
        [16, 32, 64],
    ),
    (
        "f",
        :radial_columns,
        "a reacting solid whose columns run along the radius",
        2.0,
        [16, 32, 64],
    ),
)
    push!(
        VERIFICATION_CASE_BUILDERS,
        () -> _vmms07_order_case(label, name, title, order, rungs),
    )
end
push!(VERIFICATION_CASE_BUILDERS, _vmms07_time_case)
push!(VERIFICATION_CASE_BUILDERS, _vmms07_reacting_uniform_case)
