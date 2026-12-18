# =============================================================================
# V-GT-12 — A species front carried obliquely by Darcy flow
# =============================================================================
#
# Two ideal gases, A and B, of equal molar mass (M = 0.029 kg/mol) and equal
# properties, flow by Darcy's law alone (the lumped transfer law with no gas
# transfer coefficient, so nothing mixes them but the discretization) through
# the pores (porosity 0.5, κ = 1e-12 m², μ = 2e-5 Pa·s) of an inert solid at
# 300 K filling the square [0, L]², L = 0.01 m, 1 m deep. Every side opens to
# a reservoir at the solid's temperature, in direct contact (no film), whose
# pressure is held at each face's centre at
#
#     p = √u,   u = u₀ − G (x + z),   u₀ = (1.01 p₀)²,   G = (u₀ − p₀²)/(2L),
#
# p₀ = 1e5 Pa: u = p² is linear, so the steady flow is uniform, along the
# diagonal x = z, its mass flux K G/√2 per unit area on each axis, with
# K = κM/(2μRT). A enters through the left side, B through the bottom; the
# right side and the top let out what reaches them. In the exact steady field
# the front between the two gases is the sharp diagonal z = x: A fills the
# triangle above it and leaves through the top alone, B fills the one below
# and leaves through the right side.
#
# The answer is the steady state of the discretization, found by Newton's
# iteration on the gas mass rows (`discrete_steady_gas`), on n × n uniform
# cells of a fixed mesh. The two-point Darcy flux holds a linear u exactly,
# so the gases are carried by a uniform flow: on 16 cells a side every cell
# pressure is √u at its centroid to 6e-11 Pa. On the finer meshes the
# pressures depart from √u by up to 0.13 Pa (1.3e-4 of the rise) where one
# gas's partial pressure falls below its share of the pressure tolerance
# (1 Pa among the two gases), on which budget its mass is guarded. The gases'
# composition at a face is the upwind cell's, so the scheme mixes A into B
# across the stream over a layer some √(h L) wide, h = L/n. Compared:
#
#   - the share of the A leaving the square that leaves through the right
#     side, 0 for the sharp front; with a layer of width √(h L) it falls as
#     h^(1/2), and its order is held in (0.4, 0.6) on 16 → 32, 32 → 64 and
#     64 → 128;
#   - the L¹ error of A's mole fraction, p_A/P, against the cell averages of
#     the sharp front (1 above the diagonal, 0 below it, 1/2 in the cells it
#     bisects), volume-weighted; its order approaches 1/2 from below, at 0.33
#     on 16 → 32, and is held in (0.4, 0.6) on 64 → 128.
#
# On every mesh each gas's outflow through the four sides balances its inflow
# to 1e-9.

# The square's side [m], the relative rise of the pressure at the corner
# (0, 0) above p₀, and the gases' composition at each side.
const _VGT12_L = 0.01
const _VGT12_RISE = 1e-2
const _VGT12_INFLOW = (left = (A = 1.0, B = 0.0), bottom = (A = 0.0, B = 1.0))

# u = p² of the uniform flow at the point x [Pa²].
function _vgt12_u(x)
    (; p_0) = _vgt10_medium()
    u_0 = ((1 + _VGT12_RISE) * p_0)^2
    return u_0 - (u_0 - p_0^2) * (x[1] + x[2]) / (2 * _VGT12_L)
end

# The cell average of A's mole fraction in the sharp front, on n × n cells of
# side h: 1 above the diagonal, 0 below it, 1/2 in the cells it bisects.
_vgt12_front(c, h) = c[2] - c[1] > h / 2 ? 1.0 : c[1] - c[2] > h / 2 ? 0.0 : 0.5

function _vgt12_problem(n)
    (; T, p_0, M, μ, φ, κ_0) = _vgt10_medium()
    held = AtFace((x, t) -> sqrt(_vgt12_u(x)))
    reservoir(X) =
        AmbientGasBC(GasReservoir(; P = held, T, mole_fractions = X); film = nothing)
    outlet = (A = 0.5, B = 0.5)
    ξ_gas(x) = φ * sqrt(_vgt12_u(x)) * M / (Pyrolysis.Materials.R_GAS * T) / 2
    nodes = collect(range(0.0, _VGT12_L; length = n + 1))
    return PyrolysisProblem(
        mesh = box_mesh(nodes, nodes; fixed = true),
        material = Material(
            name = :oblique_front,
            gas_viscosity = μ,
            components = (
                SolidComponent(
                    :matrix;
                    ρ = 400.0,
                    φ,
                    c = 1200.0,
                    k = 0.2,
                    κ = κ_0,
                    λ = 0.0,
                ),
                GaseousComponent(:A; M, c = 1000.0, k = 0.03),
                GaseousComponent(:B; M, c = 1000.0, k = 0.03),
            ),
        ),
        bc_set = BoundaryConditionSet(
            thermal = (
                left = AdiabaticBC(),
                right = AdiabaticBC(),
                bottom = AdiabaticBC(),
                top = AdiabaticBC(),
            ),
            mass = (
                left = reservoir(_VGT12_INFLOW.left),
                bottom = reservoir(_VGT12_INFLOW.bottom),
                right = reservoir(outlet),
                top = reservoir(outlet),
            ),
        ),
        T_initial = x -> T,
        ξ_initial = [x -> 400.0, ξ_gas, ξ_gas],
        tspan = (0.0, 1.0),
    )
end

function _verification_case_vgt12()
    function solve_fn(problem; kwargs...)
        prepared = setup(problem; energy_state = VERIFICATION_ENERGY_STATE, kwargs...)
        return (; retcode = :Success, problem, steady = discrete_steady_gas(prepared))
    end

    # The mass rate of gas k [kg/s] through each side, outward positive.
    rate(r, tag, k) = r.steady.outflow[tag].fluxes[k] * r.steady.outflow[tag].area

    function norms(r)
        x = cell_centers(r.problem.mesh)
        V = cell_volumes(r.problem.mesh)
        h = _VGT12_L / isqrt(length(x))
        X_A = r.steady.p[1, :] ./ r.steady.P
        right, top = rate(r, :right, 1), rate(r, :top, 1)
        return (
            wrong_side_share = right / (right + top),
            L1_xA = sum(abs(X_A[i] - _vgt12_front(x[i], h)) * V[i] for i in eachindex(x)) /
                    sum(V),
        )
    end

    function qois(r)
        out = QoIResult[]
        for (k, gas) in enumerate((:A, :B))
            rates = [rate(r, tag, k) for tag in keys(r.steady.outflow)]
            inflow = -sum(min.(rates, 0.0))
            imbalance = abs(sum(rates)) / inflow
            push!(
                out,
                QoIResult(
                    name = "gas $(gas)'s balance through the open tags, relative to its inflow",
                    value = imbalance,
                    exact = 0.0,
                    error = imbalance,
                    tol = 1e-9,
                    comment = "criterion; the outflow through the four sides less the inflow",
                ),
            )
        end
        return out
    end

    # A's mole fraction along three rows of cells, the lowest, the middle one
    # and the highest, against the sharp front.
    function curves(r)
        x = cell_centers(r.problem.mesh)
        X_A = r.steady.p[1, :] ./ r.steady.P
        height(c) = round(c[2]; sigdigits = 10)
        heights = sort(unique(height(c) for c in x))
        series = map((1, length(heights) ÷ 2, length(heights))) do k
            z = heights[k]
            row = [i for i in eachindex(x) if height(x[i]) == z]
            CurveSeries(
                label = "z = $(round(1000z; sigdigits = 3)) mm",
                x = [x[i][1] for i in row],
                y = X_A[row],
                exact = s -> s < z ? 1.0 : s > z ? 0.0 : 0.5,
            )
        end
        return [
            ReportCurve(
                name = :mole_fraction,
                title = "V-GT-12: mole fraction of A along three rows of cells",
                xlabel = "x (m)",
                ylabel = "X_A",
                series = collect(series),
            ),
        ]
    end

    return VerificationCase(
        id = "V-GT-12",
        title = "a species front carried obliquely by Darcy flow",
        tags = [:gas_transport, :darcy, :two_dimensional, :species, :steady],
        references = [
            "the sharp front of a uniform flow along the diagonal (closed form): A above z = x, B below",
        ],
        build = _vgt12_problem,
        solve_fn = solve_fn,
        qois = qois,
        ci = CIConfig(
            n_cells = 16,
            # warm CI rung and QoIs 0.02 s; with the spot check 0.3 s (both
            # energy forms)
            budget_s = 1.0,
            convergence = ConvergenceSpec(
                n_cells = [16, 32],
                error_fn = r -> norms(r).wrong_side_share,
                expected_order = 0.5,
                min_order = 0.4,
                max_order = 0.6,
                min_mean_order = 0.4,
            ),
        ),
        report = (
            n_cells_ladder = [16, 32, 64, 128],
            resolution = "cells a side",
            error_norms = norms,
            expected_order = 0.5,
            curves = curves,
            note = "The share falls by 29 % of itself at each refinement (4.1, 2.9 " *
                   "and 2.1 points of A's outflow from 16 to 128 cells a side), as an " *
                   "order of one half makes it, so its change between a mesh and its " *
                   "refinement stays above 2 % of the outflow down to 128 cells and above " *
                   "2 % of itself at every size. The L¹ error's order rises toward one " *
                   "half from below (0.33, 0.39, 0.42). The pressures depart from the " *
                   "uniform flow's by up to 0.13 Pa where a gas is guarded on its share of " *
                   "the pressure tolerance, which moves the share by 3e-5 of itself.",
        ),
    )
end

push!(VERIFICATION_CASE_BUILDERS, _verification_case_vgt12)
